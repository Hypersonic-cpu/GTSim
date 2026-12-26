"""Launch isolated GLM layer-6 GEMM probes across FullHBM and 4F1M HBF padding variants."""

import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "frontend/src")

from workload.gemm import GemmSchedule, emit_gemm
from workload.program import Program

SMS = 132
ARCHITECTURE = Path("simout/glm5-l6-4f1m-tilelens/h100-sxm.yaml")
MEMORY_FULLHBM = Path("simout/glm5-l6-fullhbm/memory_full_hbm.yaml")
MEMORY_4F1M = Path("simout/glm5-l6-4f1m-tilelens/4f1m-tilelens.yaml")
B8_PARAMETERS = Path("simout/glm5-l6-4f1m-tilelens/b8/parameters.json")
MEMORY_LIMIT_BYTES = 40 * 1024 * 1024 * 1024

ROUTE_IDS = None
SORT_MAP = None

ATTENTION_OUTPUT = {
    "kind": "gemm",
    "m": 8, "n": 6144, "k": 16384,
    "schedule": GemmSchedule(64, 64, 128, 1),
    "activation": "s0_l6_value_heads",
    "weight": "l6_w_attention_output",
    "output": "s0_l6_attention_output",
}
EXPERTS_GATE_UP = {
    "kind": "grouped",
    "m": 64, "n": 4096, "k": 6144, "experts": 256,
    "activation": "s0_l6_sorted_inputs",
    "weight": "l6_w_experts_gate_up",
    "output": "s0_l6_experts_gate_up",
}
EXPERTS_DOWN = {
    "kind": "grouped",
    "m": 64, "n": 6144, "k": 2048, "experts": 256,
    "activation": "s0_l6_experts_swiglu",
    "weight": "l6_w_experts_down",
    "output": "s0_l6_experts_down",
}
CASES = {
    "attention_output-m8n6144k16384": ATTENTION_OUTPUT,
    "experts_gate_up-e256m64n4096k6144": EXPERTS_GATE_UP,
    "experts_down-e256m64n6144k2048": EXPERTS_DOWN,
}
VARIANTS = [
    ("fullhbm", None),
    ("hbf_pad0", 0),
    ("hbf_pad1", 1),
    ("hbf_pad2", 2),
]


def build_program(case):
    program = Program("gemm_probe")
    weight_rows = case["k"] * case.get("experts", 1)
    program.tensor(case["activation"], case["m"], case["k"], external=True)
    program.tensor(case["weight"], weight_rows, case["n"], external=True, role="weights")
    program.tensor(case["output"], case["m"], case["n"])
    if case["kind"] == "gemm":
        emit_gemm(
            program, case["output"], case["activation"], case["weight"],
            case["output"], case["m"], case["n"], case["k"], SMS, case["schedule"],
        )
    else:
        ids = program.parameter("s0_L6_ROUTE_IDS", "index_list", ROUTE_IDS)
        amap = program.parameter("s0_L6_SORT_MAP", "index_list", SORT_MAP)
        program.launch(
            case["output"], "grouped_gemm",
            [case["activation"], case["weight"]], [case["output"]],
            NUM_SMS=SMS, M=case["m"], K=case["k"], N=case["n"], E=case["experts"],
            IDS=ids, A_MAP=amap, C_MAP=amap, A_ROWS=case["m"],
        )
    return program.render(case["output"])


def prepare(out_root, case_name, case, variant, padding):
    folder = out_root / case_name / variant
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gemm.progir").write_text(build_program(case))
    command = [
        ".venv/bin/python", "frontend/tools/run_qwen_simulations.py",
        "--source", str(folder / "gemm.progir"),
        "--runner", "build/gtsim_program",
        "--architecture", str(ARCHITECTURE),
        "--memory", str(MEMORY_FULLHBM if padding is None else MEMORY_4F1M),
        "--out", str(folder),
    ]
    if case["kind"] == "grouped":
        (folder / "parameters.json").write_text(json.dumps({
            "s0_L6_ROUTE_IDS": ROUTE_IDS,
            "s0_L6_SORT_MAP": SORT_MAP,
        }))
        command.extend(["--params", str(folder / "parameters.json")])
    if padding is not None:
        (folder / "placements.json").write_text(json.dumps({case["weight"]: "HBF"}))
        (folder / "layouts.json").write_text(json.dumps({
            case["weight"]: {
                "tile_k": 64, "tile_n": 32,
                "matrix_k": case["k"],
                "column_padding_tiles": padding,
            }
        }))
        command.extend([
            "--tensor-placements", str(folder / "placements.json"),
            "--tensor-layouts", str(folder / "layouts.json"),
        ])
    return folder, command


def limit_memory():
    limit = MEMORY_LIMIT_BYTES
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main():
    global ROUTE_IDS, SORT_MAP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("simout/glm5-single-gemm"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    parameters = json.loads(B8_PARAMETERS.read_text())
    ROUTE_IDS = parameters["s0_L6_ROUTE_IDS"]
    SORT_MAP = parameters["s0_L6_SORT_MAP"]

    environment = {
        **os.environ,
        "PYTHONPATH": "frontend/src",
        "GTSIM_CORE_THREADS": "8",
        "GTSIM_CTA_WORKERS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }
    launched = []
    for case_name, case in CASES.items():
        for variant, padding in VARIANTS:
            folder, command = prepare(args.out, case_name, case, variant, padding)
            log = (folder / "driver.log").open("w")
            if args.dry_run:
                print(folder, " ".join(command))
                continue
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT,
                env=environment, preexec_fn=limit_memory, cwd=".",
                start_new_session=True,
            )
            (folder / "driver.pid").write_text(f"{process.pid}\n")
            launched.append((folder, process.pid))
    for folder, pid in launched:
        print(f"{folder} pid={pid}")


if __name__ == "__main__":
    main()
