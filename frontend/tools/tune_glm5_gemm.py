"""Sweep isolated GLM-5.2 persistent GEMMs on the simple Full-HBM model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import yaml

from compile.opt.partition import memory_topology
from run_qwen_simulations import sha
from workload.gemm import GemmSchedule, emit_gemm, profile_key
from workload.glm5 import assemble_decode, checkpoint_layers
from workload.glm5_trace import MODEL_PATH, load_model
from workload.program import Program
from workload.selection import SyntheticSelection


ARCHITECTURE = Path("configs/v0.1.0/h100-sxm.yaml")
MEMORY = Path("configs/v0.1.0/memory_full_hbm-0F5M.yaml")
BASELINE = GemmSchedule(128, 256, 64)


def inventory(model, rows, sms):
    shapes = {}
    last = min(model["first_k_dense_replace"], model["num_hidden_layers"] - 1)
    layers = checkpoint_layers(model, range(last + 1))
    for m in rows:
        program, *_ = assemble_decode(
            model,
            layers,
            "bf16",
            "fp8",
            sms,
            history=model["index_topk"],
            requests=m,
            steps=1,
            providers={
                "attention": SyntheticSelection(seed=42),
                "router": SyntheticSelection(seed=43),
            },
            radix_scans=2,
            refinement=0,
        )
        for launch, (_, _, *shape) in program.gemm_shapes.items():
            label = re.sub(r"^s0_l\d+_", "", launch)
            shapes.setdefault(tuple(shape), set()).add(label)
    return {shape: sorted(shapes[shape]) for shape in sorted(shapes)}


def candidates(shape, sms):
    m, n, k = shape
    schedules = [BASELINE]
    for bn in (64, 128, 256):
        if bn > max(64, n):
            continue
        schedules.extend((GemmSchedule(64, bn, 64), GemmSchedule(64, bn, 128)))
        tiles = ((m + 63) // 64) * ((n + bn - 1) // bn)
        splits = [
            s for s in (2, 4, 8, 16, 32, 64) if k % (64 * s) == 0 and k // s >= 128
        ]
        if tiles < sms and splits:
            near = min(splits, key=lambda s: abs(tiles * s - sms))
            schedules.append(GemmSchedule(64, bn, 64, near))
    if m > 64:
        schedules.extend((GemmSchedule(128, 64, 64), GemmSchedule(128, 128, 64)))
    elif n <= 128:
        schedules.append(GemmSchedule(64, 64, 32))
        schedules.append(GemmSchedule(64, 64, 32, 8))
    return [s for s in dict.fromkeys(schedules) if s.supports(n, k)]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def trial(args, shape, schedule, sms):
    m, n, k = shape
    folder = (
        args.out
        / f"m{m}-n{n}-k{k}"
        / (f"bm{schedule.bm}-bn{schedule.bn}-bk{schedule.bk}-s{schedule.split_k}")
    )
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "trial.json"
    if record.exists():
        return json.loads(record.read_text())
    program = Program("gemm_tuning")
    program.tensor("A", m, k, external=True)
    program.tensor("B", k, n, external=True)
    program.tensor("C", m, n)
    emit_gemm(program, "gemm", "A", "B", "C", m, n, k, sms, schedule)
    source = folder / "gemm.progir"
    source.write_text(program.render("C"))
    env = {
        **os.environ,
        "GTSIM_CORE_THREADS": str(args.threads),
        "GTSIM_CTA_WORKERS": str(args.frontend_workers),
        "PYTHONPATH": os.pathsep.join(
            filter(None, ("frontend/src", os.environ.get("PYTHONPATH")))
        ),
        "OPENBLAS_NUM_THREADS": "1",
    }
    started = perf_counter()
    with (folder / "driver.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "frontend/tools/run_qwen_simulations.py",
                "--source",
                str(source),
                "--runner",
                str(args.runner),
                "--architecture",
                str(args.architecture),
                "--memory",
                str(args.memory),
                "--out",
                str(folder),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )
    result = json.loads((folder / "result.json").read_text())["timing"]
    kernels = result["per_kernel"]
    expected = ("gemm", "gemm_reduce") if schedule.split_k > 1 else ("gemm",)
    if tuple(kernel["id"] for kernel in kernels) != expected or any(
        kernel["state"] != "COMPLETED" for kernel in kernels
    ):
        raise ValueError(f"incomplete GEMM operation in {folder}")
    row = {
        "schedule": asdict(schedule),
        "cycles": result["total_cycles"],
        "gemm_cycles": kernels[0]["device_cycles"],
        "host_seconds": round(perf_counter() - started, 3),
    }
    write_json(record, row)
    print(json.dumps({"m": m, "n": n, "k": k, **row}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--architecture", type=Path, default=ARCHITECTURE)
    parser.add_argument("--memory", type=Path, default=MEMORY)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--shape", type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--frontend-workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if (
        min(*(args.shape or args.rows), args.jobs, args.threads, args.frontend_workers)
        < 1
    ):
        parser.error("row and worker counts must be positive")
    if memory_topology(args.memory) != "FullHBM":
        parser.error("autotuning requires FullHBM")
    sms = yaml.safe_load(args.architecture.read_text())["sm_count"]
    model = load_model(args.model)
    shapes = inventory(
        model, [args.shape[0]] if args.shape else sorted(set(args.rows)), sms
    )
    if args.shape:
        shape = tuple(args.shape)
        if shape not in shapes:
            parser.error(f"{shape} is outside the model's standalone GEMM inventory")
        shapes = {shape: shapes[shape]}
    space = {shape: candidates(shape, sms) for shape in shapes}
    if any(not options for options in space.values()):
        parser.error("at least one GLM shape has no legal persistent GEMM")
    if args.list:
        for shape, names in shapes.items():
            print(*shape, ", ".join(names), f"({len(space[shape])} candidates)")
        return
    if not args.runner or not args.runner.is_file() or not args.out:
        parser.error("tuning requires --runner and --out")
    args.out.mkdir(parents=True, exist_ok=True)
    profile = profile_key(args.architecture, args.memory)
    manifest = {
        "profile": profile,
        "model_sha256": sha(args.model),
        "runner_sha256": sha(args.runner),
        "sources": {
            str(p): sha(p)
            for p in sorted(
                (
                    *Path("frontend/src").rglob("*.py"),
                    *Path("frontend/lib/linear").glob("gemm*.flowir"),
                    Path("frontend/tools/run_qwen_simulations.py"),
                    Path(__file__).resolve().relative_to(Path.cwd()),
                )
            )
        },
        "threads": args.threads,
        "frontend_workers": args.frontend_workers,
        "shapes": [
            {
                "shape": list(shape),
                "operators": names,
                "candidates": [asdict(s) for s in space[shape]],
            }
            for shape, names in shapes.items()
        ],
    }
    manifest_path = args.out / "search.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("search inputs changed; use a new output directory")
    write_json(manifest_path, manifest)
    trials = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for shape in sorted(shapes, key=lambda s: s[1] * s[2], reverse=True):
            trials[shape] = [
                executor.submit(trial, args, shape, s, sms) for s in space[shape]
            ]
        results = {
            shape: [future.result() for future in futures]
            for shape, futures in trials.items()
        }

    entries = []
    write_json(
        args.out / "trials.json",
        [{"m": m, "n": n, "k": k, "trials": results[m, n, k]} for m, n, k in shapes],
    )
    for (m, n, k), names in shapes.items():
        measured = results[m, n, k]
        best = min(
            measured, key=lambda row: (row["cycles"], row["schedule"]["split_k"])
        )
        entries.append(
            {
                "dtype": "bf16",
                "sms": sms,
                "m": m,
                "n": n,
                "k": k,
                "operators": names,
                "schedule": best["schedule"],
                "cycles": best["cycles"],
                "reference_cycles": next(
                    (
                        r["cycles"]
                        for r in measured
                        if r["schedule"] == asdict(BASELINE)
                    ),
                    None,
                ),
            }
        )
    write_json(
        args.out / "gemm_tuning.json",
        {"version": 1, "profile": profile, "entries": entries},
    )


if __name__ == "__main__":
    main()
