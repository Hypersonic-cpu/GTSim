"""Independent checks of schedule instantiation, branching and composition."""

import json
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from compile import compile_program, lower_flow
from native_helpers import expand_arch
from compile.static import Resolver, EMPTY, specialize_source, bound_resolver
from parser import ast as A, parse_file, parse, serialize, from_module
from parser.json_codec import dumps

REFERENCE = SRC.parent / "asm/gemm/reference"


def build(program=None, sms=1):
    return compile_program(
        program or REFERENCE / "two_gemms.progir",
        {"NUM_SMS": sms},
        [SRC.parent / "lib/linear/gemm_persistent.flowir"],
    )


class ProgramToFlowTests(unittest.TestCase):
    def test_duplicate_library_symbols_report_both_paths(self):
        kernel = SRC.parent / "lib/linear/gemm_persistent.flowir"
        with TemporaryDirectory() as temp:
            duplicate = Path(temp) / "duplicate.flowir"
            duplicate.write_text(kernel.read_text())
            with self.assertRaisesRegex(ValueError, "duplicate FlowIR symbol") as error:
                compile_program(
                    REFERENCE / "two_gemms.progir", {"NUM_SMS": 1}, [kernel, duplicate]
                )
            self.assertIn(str(kernel), str(error.exception))
            self.assertIn(str(duplicate), str(error.exception))

    def test_two_gemms_reuse_one_schedule_and_share_actual_intermediate(self):
        flow = build()
        self.assertIs(type(flow), A.FlowIR)
        self.assertEqual(flow.stream, "compute")
        self.assertEqual(flow.outputs, ("Y",))
        first, second = flow.regions
        self.assertEqual(first.after, ())
        self.assertEqual(second.after, ("first",))
        self.assertEqual((first.origin, second.origin), ("gemm_persistent",) * 2)
        self.assertEqual(tuple(len(r.ops) for r in flow.regions), (6, 6))
        self.assertEqual(first.domain.pipeline.loop.stop, "%k_count")
        self.assertEqual(second.domain.pipeline.loop.stop, "%k_count")
        self.assertEqual(
            dict((v.id, v.expression) for v in first.static.arguments)["K"], "192"
        )
        self.assertEqual(
            dict((v.id, v.expression) for v in second.static.arguments)["K"], "256"
        )
        self.assertEqual(first.ops[-1].region.tensor, "H")
        self.assertEqual(second.ops[1].region.tensor, "H")
        self.assertEqual(first.inputs, ("X", "W0"))
        self.assertEqual(second.inputs, ("H", "W1"))
        self.assertEqual(
            (first.outputs, second.outputs), (("H",), ("Y",))
        )
        self.assertEqual(
            [t.shape for t in flow.tensors],
            [(256, 192), (192, 256), (256, 256), (256, 512), (256, 512)],
        )
        self.assertEqual(parse(serialize(flow)), flow)
        self.assertEqual(parse(dumps(flow)), flow)
        self.assertIn("%K", serialize(flow))
        self.assertNotIn("prog.launch", serialize(flow))

    def test_parameter_branch_selects_different_buffer_dependencies(self):
        first, second = build().regions
        self.assertEqual(
            len([r for r in first.dependency_rules if r.id == "buffer_reuse"]), 5
        )
        self.assertEqual(
            len([r for r in second.dependency_rules if r.id == "buffer_reuse"]), 5
        )
        # Independent oracle for the selected cross-wave ping-pong edges.
        expected = ({0: 2, 1: 1}, {0: 2, 1: 3})
        for region, oracle in zip((first, second), expected):
            for k in (0, 1):
                root = bound_resolver(build().static, Resolver(EMPTY, {}))
                bound = bound_resolver(region.static, root)
                resolver = Resolver(region.static, {**bound.values, "k": k, "wave": 1})
                edges = [
                    dict(rule.producer_bindings)
                    for rule in region.dependency_rules
                    if rule.id == "buffer_reuse" and resolver.value(rule.static_if)
                ]
                self.assertEqual(
                    [resolver.value(edge["k"]) for edge in edges],
                    [oracle[k]] if k in oracle else [],
                )

    def test_program_static_if_elif_else_uses_the_same_macro_resolver(self):
        original = (REFERENCE / "two_gemms.progir").read_text()
        first = original.index("    %H, !first_done")
        second = original.index("    %Y, !second_done")
        launch = original[first:second]
        variant = (
            original[:first]
            + "    static.if <%NUM_SMS == 1> {\n"
            + launch
            + "    }\n    static.elif <%NUM_SMS == 2> {\n"
            + launch.replace("N=256", "N=512")
            + "    }\n    static.else {\n"
            + launch.replace("N=256", "N=768")
            + "    }\n"
            + original[second:]
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "branch.progir"
            path.write_text(variant)
            for sms, expected in ((1, "256"), (2, "512"), (3, "768")):
                module, _ = specialize_source(path, {"NUM_SMS": sms})
                program = from_module(module)
                self.assertEqual(dict(program.launches[0].attributes)["N"], expected)
            self.assertEqual(len(build(path).regions), 4)
            self.assertEqual(len(lower_flow(build(path)).regions), 4)

    def test_qwen_flow_text_preserves_launch_guards_and_operation_order(self):
        frontend = SRC.parent
        qwen = frontend / "asm/qwen3"
        flow = compile_program(
            qwen / "one_block.progir",
            json.loads((frontend.parent / "configs/software/qwen3/b1.json").read_text()),
            (frontend / "lib").rglob("*.flowir"),
        )
        self.assertTrue(any(region.static_ifs for region in flow.regions))
        self.assertEqual(parse(serialize(flow)), flow)

    def test_persistent_split_k_covers_tail_tiles_and_reduces_all_partials(self):
        flow = compile_program(
            REFERENCE / "example.progir",
            dict(M=129, N=256, K=384, BM=64, BN=128, NUM_SMS=5, SPLIT_K=2),
            (SRC.parent / "lib/linear").glob("gemm_*.flowir"),
        )
        arch = lower_flow(flow)
        root = bound_resolver(arch.static, Resolver(EMPTY, {}))
        active = tuple(
            region for region in arch.regions
            if bound_resolver(region.static, root).value("%__program_guard")
        )
        self.assertEqual([region.symbol for region in active], ["gemm_partial", "gemm_reduce"])
        tensors, _, ops = expand_arch(replace(arch, regions=active))
        tensor_ids = {t.name: t.id for t in tensors}
        partials = [
            op for op in ops
            if op.tensor == tensor_ids["Partial"] and op.opcode == A.NativeOpcode.TMA_STORE.value
        ]
        self.assertEqual({op.cta for op in partials}, set(range(5)))
        self.assertEqual(len(partials), 24)
        self.assertEqual(
            {op.tile for op in partials},
            {
                (split * 129 + row, col, min(64, 129 - row), 64)
                for split in range(2) for row in (0, 64, 128) for col in (0, 64, 128, 192)
            },
        )
        self.assertTrue(all(op.dtype == A.DataType.FP32 for op in partials))

        reads = {
            op.id: op for op in ops
            if op.tensor == tensor_ids["Partial"] and op.opcode == A.NativeOpcode.TMA_LOAD.value
        }
        reductions = [op for op in ops if op.opcode == A.NativeOpcode.REDUCE_SUM.value]
        self.assertEqual(len(reductions), 129 * 4)
        for op in reductions:
            tiles = sorted(reads[dep].tile for dep in op.after_complete)
            (row, col, _, _), (other_row, other_col, _, _) = tiles
            self.assertEqual((other_row, other_col), (row + 129, col))

    def test_persistent_gemm_masks_the_final_column_chunk(self):
        flow = compile_program(
            REFERENCE / "example.progir",
            dict(M=1, N=224, K=128, BM=64, BN=128, NUM_SMS=4, SPLIT_K=2),
            (SRC.parent / "lib/linear").glob("gemm_*.flowir"),
        )
        arch = lower_flow(flow)
        root = bound_resolver(arch.static, Resolver(EMPTY, {}))
        active = tuple(r for r in arch.regions if bound_resolver(r.static, root).value("%__program_guard"))
        tensors, _, ops = expand_arch(replace(arch, regions=active))
        moved = {}
        for op in ops:
            if op.opcode in (A.NativeOpcode.TMA_LOAD.value, A.NativeOpcode.TMA_STORE.value):
                _, column, _, width = op.tile
                moved.setdefault(tensors[op.tensor].name, set()).add((column, width))
        self.assertEqual(moved["B"], {(0, 64), (64, 64), (128, 64), (192, 32)})
        self.assertEqual(moved["C"], {(col, 32) for col in range(0, 224, 32)})

    def test_generic_expression_folding_and_constraints(self):
        declarations = A.StaticDeclarations(
            (A.StaticParameter("K", A.DataType.INDEX, "64", "*"),),
            (A.StaticBinding("count", "ceildiv(%K,64)"),),
            (A.StaticPredicate("odd", "%count mod 2 == 1"),),
            ("%K divisible_by 64",),
            (),
        )
        self.assertIs(Resolver(declarations, {"K": 192}).value("%odd"), True)
        self.assertIs(Resolver(declarations, {"K": 256}).value("%odd"), False)
        self.assertIs(Resolver(EMPTY, {}).value("false and missing_function()"), False)
        with self.assertRaises(ValueError):
            Resolver(declarations, {"K": 193})
        with self.assertRaises(ValueError):
            Resolver(EMPTY, {}).value('__import__("os")')

    def test_shape_mismatch_is_rejected_at_final_resolution(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "wrong.progir"
            path.write_text(
                (REFERENCE / "two_gemms.progir")
                .read_text()
                .replace("tensor<256x192xfp16>", "tensor<256x128xfp16>")
            )
            with self.assertRaisesRegex(ValueError, "out of bounds|tensor binding mismatch"):
                expand_arch(lower_flow(build(path)))

    def test_target_parameter_changes_cta_allocation_without_changing_shapes(self):
        one, two = build(sms=1), build(sms=2)
        self.assertEqual(one.tensors, two.tensors)
        self.assertEqual(
            [r.domain.loops[0].stop for r in one.regions], ["%cta_count"] * 2
        )
        self.assertEqual(
            [r.domain.loops[0].stop for r in two.regions], ["%cta_count"] * 2
        )
        self.assertEqual(len(expand_arch(lower_flow(one))[1]), 2)
        self.assertEqual(len(expand_arch(lower_flow(two))[1]), 4)


if __name__ == "__main__":
    unittest.main()
