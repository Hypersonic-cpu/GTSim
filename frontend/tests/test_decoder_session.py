from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compile import compile_program, lower_flow
from native_helpers import expand_arch
from parser import ast as A
from workload.layers import decoder_layers

try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipIf(numpy is None, "NumPy is required for decoder inputs")
class DecoderSessionTests(unittest.TestCase):
    def test_append_offsets_and_prior_step_reads_are_request_local(self):
        from workload.glm5 import assemble_decode
        from workload.glm5_trace import load_model

        repo = Path(__file__).resolve().parents[2]
        model = load_model(repo / "configs/software/glm5/decoder_probe_model.json")
        layers = decoder_layers([
            {"id": "l0", "attention": {
                "implementation": "dsa_mla.split_kv", "parameters": {"splits": 2},
            }},
            {"id": "l1", "attention": {
                "implementation": "dsa_mla.split_kv", "parameters": {"splits": 2},
                "inputs": {"indices": "l0.attention.indices"},
            }},
        ], model)
        program, output, _, contexts = assemble_decode(
            model, layers, "bf16", "bf16", 132, history=128, requests=2, steps=2,
            attention_seed=42, router_seed=43, radix_scans=2, refinement=0,
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "session.progir"
            source.write_text(program.render(output))
            flow = compile_program(source, program.bindings(),
                                   (repo / "frontend/lib").rglob("*.flowir"))
        arch = lower_flow(flow)
        relevant = ("kv_append", "index_k_append", "index_score", "sparse_mla")
        selected = replace(arch, regions=tuple(region for region in arch.regions
                                             if region.symbol.endswith(relevant)))
        tensors, _, operations = expand_arch(selected)
        by_name = {tensor.name: tensor for tensor in tensors}
        for request in range(2):
            main = by_name[f"r{request}_l0_kv_append"]
            index = by_name[f"r{request}_l0_index_k_append"]
            self.assertEqual(main.shape[0], 2)
            self.assertEqual(index.shape[0], 2)
            self.assertFalse(main.read_only)
            for step in range(2):
                prefix = f"s{step}_r{request}_l0_"
                for tensor in (main, index):
                    writes = [op for op in operations if op.name.startswith(prefix)
                              and op.opcode == A.NativeOpcode.TMA_STORE.value
                              and op.tensor == tensor.id]
                    self.assertEqual([op.tile[0] for op in writes], [step])
            self.assertTrue(any(op.name.startswith(f"s1_r{request}_l0_index_score_")
                                and op.tensor == index.id and op.tile[0] == 0
                                and op.tile[2] == 2 for op in operations))
        self.assertTrue(any(op.name.startswith("s1_r1_l1_sparse_mla_")
                            and op.tensor == by_name["r1_l1_kv_append"].id
                            and op.tile[0] == 0 for op in operations))
        self.assertNotIn("r1_l1_index_k_append", by_name)
        self.assertEqual(contexts["s1_r1_l1_sparse_mla"], (1, 7))
