from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from native_helpers import expand_arch
from parser import ast as A
from compile import compile_program, lower_flow
from workload.program import Program


ROOT = Path(__file__).resolve().parents[2]


class GroupedPersistentTests(unittest.TestCase):
    def test_group_and_wave_coverage(self):
        ids = [0, 0, 2, 2, 2]
        with TemporaryDirectory() as tmp:
            program = Program("grouped")
            program.tensor("A", 5, 192, external=True)
            program.tensor("B", 3 * 192, 256, external=True)
            program.tensor("C", 5, 256)
            program.parameter("IDS", "index_list", ids)
            program.parameter("MAP", "index_list", list(range(5)))
            program.launch("gemm", "grouped_gemm", ["A", "B"], ["C"],
                           M=5, N=256, K=192, E=3, NUM_SMS=1,
                           IDS="%IDS", A_MAP="%MAP", C_MAP="%MAP", A_ROWS=5,
                           BM=64, BN=128, BK=64)
            source = Path(tmp) / "gemm.progir"
            source.write_text(program.render("C"))
            flow = compile_program(source, program.bindings(),
                                   [ROOT / "frontend/lib/ffn/moe/grouped_gemm.flowir"])
            tensors, ctas, ops = expand_arch(lower_flow(flow))
        self.assertEqual(len(ctas), 1)
        outputs = [op.tile for op in ops if op.opcode == A.NativeOpcode.TMA_STORE.value]
        self.assertCountEqual(outputs, [(row, col, count, 64)
                                       for row, count in ((0, 2), (2, 3))
                                       for col in (0, 64, 128, 192)])
        by_id = {op.id: op for op in ops}
        loads = [op for op in ops if op.opcode == A.NativeOpcode.TMA_LOAD.value]
        for op in loads:
            for dep in op.after_complete:
                self.assertIn(dep, by_id)
        b_id = next(t.id for t in tensors if t.name == "B")
        b_loads = [op for op in loads if op.tensor == b_id]
        self.assertEqual({op.tile[0] // 192 for op in b_loads}, {0, 2})


if __name__ == "__main__":
    unittest.main()
