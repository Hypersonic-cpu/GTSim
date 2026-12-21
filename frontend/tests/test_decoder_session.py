from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compile import compile_program, lower_flow
from native_helpers import expand_arch
from parser import ast as A
from workload.layers import decoder_layers
from workload.selection import SyntheticSelection

try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipIf(numpy is None, "NumPy is required for decoder inputs")
class DecoderSessionTests(unittest.TestCase):
    def test_batched_decode_shares_expert_weights_and_preserves_kv_slices(self):
        from workload.glm5 import assemble_decode
        from workload.glm5_trace import load_model

        repo = Path(__file__).resolve().parents[2]
        model = load_model(repo / "configs/software/glm5/decoder_probe_model.json")
        attention = {
            "implementation": "dsa_mla.split_kv",
            "parameters": {"splits": 2},
        }
        layers = decoder_layers(
            [
                {"id": "l0", "attention": attention},
                {
                    "id": "l1",
                    "attention": {
                        **attention,
                        "inputs": {"indices": "l0.attention.indices"},
                    },
                    "ffn": {"implementation": "moe_swiglu.grouped_gemm"},
                },
            ],
            model,
        )
        program, output, records, contexts = assemble_decode(
            model,
            layers,
            "bf16",
            "bf16",
            132,
            history=128,
            requests=2,
            steps=2,
            providers={
                "attention": SyntheticSelection(42),
                "router": SyntheticSelection(2),
            },
            radix_scans=2,
            refinement=0,
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "session.progir"
            source.write_text(program.render(output))
            flow = compile_program(
                source, program.bindings(), (repo / "frontend/lib").rglob("*.flowir")
            )
        arch = lower_flow(flow)
        relevant = (
            "kv_append",
            "index_k_append",
            "index_score",
            "sparse_mla",
            "experts_gate_up",
        )
        selected = replace(
            arch,
            regions=tuple(
                region for region in arch.regions if region.symbol.endswith(relevant)
            ),
        )
        tensors, _, operations = expand_arch(selected)
        tensor_ids = {tensor.name: tensor.id for tensor in tensors}
        selection = {
            (step, request): ids
            for kind, request, step, _, _, ids in records
            if kind == "attention"
        }

        def tiles(launch, tensor, opcode):
            return [
                op.tile
                for op in operations
                if op.name.startswith(launch + "_")
                and op.tensor == tensor_ids[tensor]
                and op.opcode == opcode.value
            ]

        for step in range(2):
            for layer in range(2):
                prefix = f"s{step}_l{layer}_"
                append = f"l{layer}_kv_append"
                self.assertEqual(
                    [
                        tile[0]
                        for tile in tiles(
                            prefix + "kv_append", append, A.NativeOpcode.TMA_STORE
                        )
                    ],
                    [step, 2 + step],
                )
                for tensor, is_append in (
                    (f"l{layer}_kv_history", False),
                    (append, True),
                ):
                    observed = tiles(
                        prefix + "sparse_mla", tensor, A.NativeOpcode.TMA_LOAD
                    )
                    expected = [
                        request * (2 if is_append else 128)
                        + token
                        - (128 if is_append else 0)
                        for request in range(2)
                        for token in selection[step, request]
                        if (token >= 128) == is_append
                    ]
                    self.assertCountEqual([tile[0] for tile in observed], expected)
            self.assertEqual(
                [
                    (tile[0], tile[2])
                    for tile in tiles(
                        f"s{step}_l0_index_score",
                        "l0_index_k_append",
                        A.NativeOpcode.TMA_LOAD,
                    )
                ],
                [(0, step + 1), (2, step + 1)],
            )

        self.assertNotIn("l1_index_k_append", tensor_ids)
        self.assertEqual(contexts["s1_l1_sparse_mla"], (1, 3))
        gate = tiles(
            "s0_l1_experts_gate_up", "l1_w_experts_gate_up", A.NativeOpcode.TMA_LOAD
        )
        expert_rows = range(28 * model["hidden_size"], 29 * model["hidden_size"])
        selected_gate = [tile for tile in gate if tile[0] in expert_rows]
        self.assertEqual(sum(tile[2] * tile[3] for tile in selected_gate),
                         model["hidden_size"] * model["moe_intermediate_size"] * 2)
