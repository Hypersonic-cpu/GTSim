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


class SparseMlaTests(unittest.TestCase):
    def test_selected_rows_and_entry_bytes(self):
        selections = [*range(1, 128, 2), *range(0, 128, 2)]
        lib = FRONTEND / "lib"
        for entry_bytes in (1152, 656, 576):
            with self.subTest(entry_bytes=entry_bytes):
                parameters = {
                    "QUERIES": 2, "CONTEXT": 256, "HQ": 64, "KV_RANK": 512,
                    "ROPE": 64, "QK_SCALE_DIM": 256, "ENTRY_BYTES": entry_bytes,
                    "TOPK": 64, "IDS": selections, "S": 2, "TILE": 32,
                    "STAGES": 2, "NUM_SMS": 8,
                }
                flow = compile_program(
                    FRONTEND / "asm/glm5/sparse_attention.progir", parameters,
                    list(lib.glob("*.algoir")), list(lib.glob("*.flowir")),
                )
                arch = lower_flow(flow)
                self.assertEqual(arch.regions[1].after, (arch.regions[0].symbol,))
                root = bound_resolver(arch.static, Resolver(EMPTY, {})).materialize_constants()
                tensors = {}
                for tensor in arch.tensors:
                    shape = tuple(root.value(d) for d in tensor.shape)
                    tensors[tensor.id] = A.KernelTensor(
                        tensor.id, tensor.id, shape, _strides(shape), tensor.dtype,
                        tensor.tier, tensor.external, tensor.read_only, None,
                    )
                region = arch.regions[0]
                args = {arg.id: root.value(arg.expression) for arg in region.static.arguments}
                resolver = Resolver(
                    replace(region.static, parameters=(), constraints=()),
                    {**root.values, **args},
                ).materialize_constants()
                operations = []
                NativeExpander(region, resolver, tensors).expand_to(
                    lambda _: None, operations.append,
                )
                kv_loads = [op for op in operations if op.tensor == "KV"]
                index_loads = {op.id for op in operations if op.tensor == "Indices"}
                self.assertEqual([op.tile[0] for op in kv_loads], selections)
                for op in kv_loads:
                    self.assertEqual(op.tile[1:], (0, 1, entry_bytes // 4))
                    self.assertTrue(set(op.after_complete) & index_loads)


if __name__ == "__main__":
    unittest.main()
