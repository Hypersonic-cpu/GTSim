import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys

from workload.program import Program


def run(args, case):
    batch, kind, bm, bn, bk = case
    k, n = (2048, 1536) if kind == "gate_up" else (768, 2048)
    generator = Random(17)
    ids = sorted(
        expert for _ in range(batch) for expert in generator.sample(range(128), 8)
    )
    rows = len(ids)
    folder = args.out / f"b{batch}-{kind}-{bm}-{bn}-{bk}"
    folder.mkdir(parents=True, exist_ok=True)
    program = Program("qwen_grouped")
    program.tensor("A", rows, k, external=True)
    program.tensor("B", 128 * k, n, external=True)
    program.tensor("C", rows, n)
    program.parameter("IDS", "index_list", ids)
    program.parameter("MAP", "index_list", list(range(rows)))
    program.launch(
        "grouped",
        "grouped_gemm",
        ["A", "B"],
        ["C"],
        M=rows,
        N=n,
        K=k,
        E=128,
        NUM_SMS=132,
        IDS="%IDS",
        A_MAP="%MAP",
        C_MAP="%MAP",
        A_ROWS=rows,
        BM=bm,
        BN=bn,
        BK=bk,
    )
    source = folder / "gemm.progir"
    source.write_text(program.render("C"))
    params = folder / "params.json"
    params.write_text(json.dumps(program.bindings()))
    env = {
        **os.environ,
        "GTSIM_CORE_THREADS": str(args.threads),
        "GTSIM_CTA_WORKERS": str(args.frontend_workers),
    }
    command = [
        sys.executable,
        "frontend/tools/run_qwen_simulations.py",
        "--source",
        str(source),
        "--params",
        str(params),
        "--runner",
        str(args.runner),
        "--architecture",
        "configs/v0.1.0-untested/h200-sxm.yaml",
        "--memory",
        "configs/v0.1.0-untested/h200-tile-lens-full-hbm.yaml",
        "--out",
        str(folder),
    ]
    with (folder / "driver.log").open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    timing = json.loads((folder / "result.json").read_text())["timing"]
    (kernel,) = timing["per_kernel"]
    cycles = kernel["device_cycles"]
    hbm = kernel["memory"]["HBM"]["read_bytes"]
    l2 = sum(
        kernel[key]
        for key in ("l2_read_hit_bytes", "l2_read_merged_bytes", "l2_read_miss_bytes")
    )
    record = dict(
        batch=batch,
        kind=kind,
        m=rows,
        n=n,
        k=k,
        active_experts=len(set(ids)),
        bm=bm,
        bn=bn,
        bk=bk,
        cycles=cycles,
        hbm_read_bytes=hbm,
        l2_read_bytes=l2,
        hbm_read_GBps=hbm * 2 / cycles,
        l2_request_GBps=l2 * 2 / cycles,
        hbm_peak_fraction=hbm * 2 / cycles / 4915.2,
        l2_budget_fraction=l2 / cycles / (33 * 128),
    )
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frontend-workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = [
        (bm, bn, bk)
        for bm, bn, bk in product((64, 128), (64, 128, 256), (64, 128))
        if 4 * bk * (bm + bn) + 2 * bm * bn <= 227 * 1024
    ]
    cases = [
        (batch, kind, *tile)
        for batch in args.batches
        for kind in ("gate_up", "down")
        for tile in candidates
    ]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(lambda case: run(args, case), cases))
    winners = [
        min(
            (r for r in records if r["batch"] == batch and r["kind"] == kind),
            key=lambda r: r["cycles"],
        )
        for batch in args.batches
        for kind in ("gate_up", "down")
    ]
    (args.out / "summary.json").write_text(
        json.dumps({"candidates": records, "winners": winners}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
