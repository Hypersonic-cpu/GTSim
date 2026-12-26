import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from compile import compile_program, lower_flow
from compile import cta_expansion
from compile.cta_expansion import expand_ctas
from compile.expand_native import NativeExpander
from compile.static import EMPTY, Resolver, bound_resolver
from compile.streaming import _strides
from parser import ast as A


PROGRAM = """prog.program @cta_test {
  prog.tensor @A : tensor<17x512xbf16> storage<HBM> external readonly
  prog.tensor @B : tensor<512x128xbf16> storage<HBM> external readonly
  prog.tensor @C : tensor<17x128xbf16> storage<HBM>
  prog.stream @compute ordered {
    %out, !done = prog.launch @gemm implementation<@small_m_gemm_flow>
        inputs[@A, @B] outputs[@C] attrs{NUM_SMS=4, M=17, K=512, N=128}
  }
  prog.return @C after[!done]
}
"""


class CTAExpansionTests(unittest.TestCase):
    def setUp(self):
        self.load_program(PROGRAM)

    def load_program(self, program, params=None):
        library = Path(__file__).resolve().parents[1] / "lib"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "gemm.progir"
            source.write_text(program)
            arch = lower_flow(
                compile_program(source, params or {}, list(library.rglob("*.flowir")))
            )
        root = bound_resolver(arch.static, Resolver(EMPTY, {})).materialize_constants()
        self.region = arch.regions[0]
        arguments = {
            arg.id: root.value(arg.expression) for arg in self.region.static.arguments
        }
        self.context = replace(self.region.static, parameters=(), constraints=())
        self.values = {**root.values, **arguments}
        self.tensors = {}
        for i, tensor in enumerate(arch.tensors):
            shape = tuple(root.value(d) for d in tensor.shape)
            self.tensors[tensor.id] = A.KernelTensor(
                i,
                tensor.id,
                shape,
                _strides(shape),
                tensor.dtype,
                A.MemorySpace.HBM,
                tensor.external,
                tensor.read_only,
                None,
            )

    def expand(self, reuse, workers, tensors=None):
        expander = NativeExpander(
            self.region, Resolver(self.context, self.values), tensors or self.tensors
        )
        ctas, nodes = [], []
        count = expand_ctas(expander, ctas.append, nodes.append, reuse, workers)
        self.assertEqual(count, len(nodes))
        return ctas, nodes

    def test_template_and_worker_preserve_tail_cta(self):
        expected = self.expand(False, 1)
        self.assertEqual(len(expected[0]), 4)
        with patch.object(
            cta_expansion, "_emit_templates", wraps=cta_expansion._emit_templates
        ) as reuse:
            self.assertEqual(self.expand(True, 1), expected)
            reuse.assert_called_once()
        with patch.object(
            cta_expansion, "_emit_parallel", wraps=cta_expansion._emit_parallel
        ) as workers:
            self.assertEqual(self.expand(False, 2), expected)
            workers.assert_called_once()

    def test_persistent_waves_keep_cross_wave_edges_and_partial_tail(self):
        self.load_program("""prog.program @waves {
  prog.tensor @A : tensor<129x96xbf16> storage<HBM> external readonly
  prog.tensor @B : tensor<96x320xbf16> storage<HBM> external readonly
  prog.tensor @C : tensor<129x320xbf16> storage<HBM>
  prog.stream @compute ordered {
    %out, !done = prog.launch @gemm implementation<@gemm_persistent_flow>
        inputs[@A, @B] outputs[@C]
        attrs{NUM_SMS=4, M=129, K=96, N=320, BM=64, BN=64, BK=32,
              SPLIT_K=1, INPUT_DTYPE="bf16", TASK_ORDER=[]}
  }
  prog.return @C after[!done]
}
""")
        expected = self.expand(False, 1)
        self.assertEqual(len(expected[0]), 4)
        with patch.object(
            cta_expansion, "_emit_waves", wraps=cta_expansion._emit_waves
        ) as replay:
            self.assertEqual(self.expand(True, 4), expected)
            replay.assert_called_once()
        self.assertEqual(self.expand(False, 2), expected)
        with patch.object(
            cta_expansion, "CTATemplate", side_effect=cta_expansion.TemplateLimit
        ):
            self.assertEqual(self.expand(True, 1), expected)

    def test_grouped_waves_rebind_shapes_and_enforce_bounds(self):
        self.load_program(
            """prog.program @groups {
  static.param %routes : index_list
  static.param %rows : index_list
  prog.tensor @A : tensor<5x128xbf16> storage<HBM> external readonly
  prog.tensor @B : tensor<512x256xbf16> storage<HBM> external readonly
  prog.tensor @C : tensor<5x256xbf16> storage<HBM>
  prog.stream @compute ordered {
    %out, !done = prog.launch @groups implementation<@grouped_gemm_flow>
        inputs[@A, @B] outputs[@C]
        attrs{NUM_SMS=3, M=5, K=128, N=256, E=4, IDS=%routes,
              A_MAP=%rows, C_MAP=%rows, A_ROWS=5}
  }
  prog.return @C after[!done]
}
""",
            {"routes": [0, 1, 1, 2, 3], "rows": list(range(5))},
        )
        expected = self.expand(False, 1)
        with patch.object(cta_expansion, "_serial_waves", side_effect=AssertionError):
            self.assertEqual(self.expand(True, 1), expected)
        tensors = dict(self.tensors)
        tensors["B"] = replace(tensors["B"], shape=(512, 128))
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            self.expand(True, 1, tensors)

    def test_workers_fall_back_when_cta_shapes_differ(self):
        self.load_program(PROGRAM.replace("128", "64"))
        expected = self.expand(False, 1)
        with patch.object(
            cta_expansion, "_emit_parallel", wraps=cta_expansion._emit_parallel
        ) as workers:
            self.assertEqual(self.expand(True, 2), expected)
            workers.assert_called_once()

    def test_template_validates_shifted_memory_bounds(self):
        tensors = dict(self.tensors)
        tensors["B"] = replace(tensors["B"], shape=(512, 64))
        for reuse, workers in ((False, 1), (True, 1), (False, 2)):
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                self.expand(reuse, workers, tensors)


if __name__ == "__main__":
    unittest.main()
