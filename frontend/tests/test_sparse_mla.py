"""Check that Sparse MLA expansion consumes the supplied logical token IDs."""

from dataclasses import replace
from pathlib import Path
import unittest

from compile import compile_program, lower_flow
from compile.expand_native import NativeExpander
from compile.static import EMPTY, Resolver, bound_resolver
from compile.streaming import _strides
from parser import ast as A

FRONTEND = Path(__file__).resolve().parents[1]

def expand(program, parameters):
    lib = FRONTEND / "lib"
    flow = compile_program(
        FRONTEND / "asm/glm5" / program, parameters,
        list(lib.glob("*.algoir")), list(lib.glob("*.flowir")),
    )
    arch = lower_flow(flow)
    root = bound_resolver(arch.static, Resolver(EMPTY, {})).materialize_constants()
    tensors = {}
    for tensor in arch.tensors:
        shape = tuple(root.value(d) for d in tensor.shape)
        tensors[tensor.id] = A.KernelTensor(
            tensor.id, tensor.id, shape, _strides(shape), tensor.dtype,
            tensor.tier, tensor.external, tensor.read_only, None,
        )
    instructions = {}
    for region in arch.regions:
        args = {arg.id: root.value(arg.expression) for arg in region.static.arguments}
        resolver = Resolver(
            replace(region.static, parameters=(), constraints=()),
            {**root.values, **args},
        ).materialize_constants()
        instructions[region.symbol] = []
        NativeExpander(region, resolver, tensors).expand_to(
            lambda _: None, instructions[region.symbol].append,
        )
    return arch, instructions


def attention_parameters(entry_bytes, selections):
    return {
        "QUERIES": 2, "CONTEXT": 256, "HQ": 64, "KV_RANK": 512,
        "ROPE": 64, "QK_SCALE_DIM": 256, "ENTRY_BYTES": entry_bytes,
        "TOPK": 64, "IDS": selections, "S": 2, "TILE": 32,
        "STAGES": 2, "NUM_SMS": 8,
    }


class SparseMlaTests(unittest.TestCase):
    def test_selected_rows_and_entry_bytes(self):
        selections = [*range(1, 128, 2), *range(0, 128, 2)]
        for entry_bytes in (1152, 656, 576):
            with self.subTest(entry_bytes=entry_bytes):
                arch, instructions = expand("sparse_attention.progir",
                                            attention_parameters(entry_bytes, selections))
                self.assertEqual(arch.regions[1].after, (arch.regions[0].symbol,))
                operations = instructions["sparse_attention"]
                kv_loads = [op for op in operations if op.tensor == "KV"]
                index_loads = {op.id for op in operations if op.tensor == "Indices"}
                self.assertEqual([op.tile[0] for op in kv_loads], selections)
                for op in kv_loads:
                    self.assertEqual(op.tile[1:], (0, 1, entry_bytes // 4))
                    self.assertTrue(set(op.after_complete) & index_loads)


    def test_current_window_reads_staged_rows(self):
        selections = [*range(63), 127, *range(62), 127, 128]
        parameters = {**attention_parameters(656, selections), "STAGE_START": 127}
        _, instructions = expand("sparse_attention.progir", parameters)
        ops = instructions["sparse_attention"]
        old = [op.tile[0] for op in ops if op.tensor == "KV"]
        new = [op.tile[0] for op in ops if op.tensor == "NewKV"]
        self.assertEqual(old, [*range(63), *range(62)])
        self.assertEqual(new, [0, 0, 1])

    def test_indexer_respects_causal_ranges_and_replay_order(self):
        selections = [*range(5, 133, 2), *range(7, 135, 2)]
        parameters = {
            **attention_parameters(656, selections),
            "INDEX_HEADS": 32, "INDEX_DIM": 128, "INDEX_BYTES": 132,
            "SCORE_TILE": 64, "SCAN_TILE": 64,
            "STARTS": [5, 7], "ENDS": [133, 150],
            "SCANS": [2, 6], "REFINE": [195, 0],
        }
        arch, instructions = expand("dsa_attention.progir", parameters)
        self.assertEqual([r.after for r in arch.regions], [
            (), ("index_score",), ("index_topk",), ("sparse_attention",),
        ])
        key_reads = [op.tile for op in instructions["index_score"] if op.tensor == "Keys"]
        self.assertEqual(key_reads, [
            (5, 0, 64, 33), (69, 0, 64, 33),
            (7, 0, 64, 33), (71, 0, 64, 33), (135, 0, 15, 33),
        ])
        score_reads = [op.tile for op in instructions["index_topk"] if op.tensor == "Scores"]
        self.assertEqual(score_reads,
                         [(0, 5, 1, 64), (0, 69, 1, 64)] * 2 +
                         [(1, 7, 1, 64), (1, 71, 1, 64), (1, 135, 1, 15)] * 6)


if __name__ == "__main__":
    unittest.main()
