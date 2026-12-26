import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from random import Random
import subprocess
import sys

import yaml

from workload.decoder_block import DecoderBlock
from workload.gemm import GemmSchedule, emit_gemm
from workload.program import Program


PROFILES = Path("configs/v0.1.0-untested")
ARCHITECTURE = PROFILES / "h200-sxm.yaml"
FULL_HBM = PROFILES / "h200-tile-lens-full-hbm.yaml"
HYBRID = PROFILES / "h200-tile-lens-hybrid.yaml"
GLM_TABLE = Path("configs/software/glm5/gemm_tuning_h100_full_hbm.json")


def workload(model, batch, operator):
    program = Program(model)
    if model == "glm":
        table = json.loads(GLM_TABLE.read_text())["entries"]
        (entry,) = (
            row for row in table if row["m"] == batch and operator in row["operators"]
        )
        k, n = entry["k"], entry["n"]
        program.tensor("A", batch, k, external=True)
        program.tensor("B", k, n, external=True)
        program.tensor("C", batch, n)
        emit_gemm(
            program,
            "gemm",
            "A",
            "B",
            "C",
            batch,
            n,
            k,
            132,
            GemmSchedule(**entry["schedule"]),
        )
        return program, "C", "B", k, n, ()
    if model == "llama":
        k, n, split_k = {
            None: (8192, 28672, 1),
            "gate-up": (8192, 28672, 1),
            "down": (28672, 8192, 4),
            "qkv": (8192, 10240, 4),
            "o": (8192, 8192, 4),
        }[operator]
        bn = (
            128
            if operator in {"down", "qkv", "o"}
            or (operator == "gate-up" and batch < 64)
            else 64
        )
        program.tensor("A", batch, k, "fp16", external=True)
        program.tensor("B", k, n, "fp16", external=True)
        program.tensor("C", batch, n, "fp16")
        emit_gemm(
            program,
            "gemm",
            "A",
            "B",
            "C",
            batch,
            n,
            k,
            132,
            GemmSchedule(64, bn, 64, split_k),
            dtype="fp16",
        )
        return program, "C", "B", k, n, ()
    k, n = (768, 2048) if operator == "down" else (2048, 1536)
    experts, topk = 128, 8
    random = Random(17)
    ids = sorted(
        expert for _ in range(batch) for expert in random.sample(range(experts), topk)
    )
    rows = len(ids)
    program.tensor("A", rows, k, "fp16" if operator else "bf16", external=True)
    expert_ids = program.parameter("IDS", "index_list", ids)
    mapping = program.parameter("MAP", "index_list", list(range(rows)))
    if operator:
        program.tensor("B", experts * k, n, "fp16", external=True)
        program.tensor("C", rows, n, "fp16")
        program.launch(
            "gemm",
            "grouped_gemm",
            ["A", "B"],
            ["C"],
            NUM_SMS=132,
            M=rows,
            K=k,
            N=n,
            E=experts,
            IDS=expert_ids,
            A_MAP=mapping,
            C_MAP=mapping,
            A_ROWS=rows,
            BM=64,
            BN=256,
            BK=128,
            INPUT_DTYPE='"fp16"',
            OUTPUT_DTYPE='"fp16"',
        )
        return program, "C", "B", k, n, ()
    block = DecoderBlock(
        program, {"hidden_size": k, "rms_norm_eps": 1e-5}, 0, batch, 132
    )
    output = block.grouped(
        "gemm", "A", rows, k, n, experts, expert_ids, mapping, mapping, rows
    )
    return program, output, "l0_w_gemm", k, n, ()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def provision_prefetch_queues(profile):
    hbf = profile["hbf"]
    controller = hbf["controller"]
    online = hbf["flashlab_online_read"]
    page_bytes = controller["page_bytes"]
    bus = min(hbf["read_bw_GBps"], profile["d2dlink"]["gpu_to_hbm"]["bandwidth_GBps"])
    pages = math.ceil(bus * controller["sense_latency_us"] * 1000 / page_bytes)
    per_stack = math.ceil(2 * pages / controller["stacks"])
    online["mshrs_per_stack"] = 1 << (per_stack - 1).bit_length()
    online["pending_pages_per_channel"] = math.ceil(
        online["mshrs_per_stack"] / controller["host_channels_per_stack"]
    )
    online["queue_bytes_per_stack"] = online["mshrs_per_stack"] * page_bytes


def run(args, trial):
    model, batch, operator, layout, prefetch, *controls = trial
    control = controls[0] if controls else None
    prefix = model if operator is None else f"{model}-{operator}"
    folder = args.out / (
        f"{prefix}-b{batch}-{layout}-prefetch{int(prefetch)}"
        if control in {None, "oracle"}
        else control
    )
    folder.mkdir(parents=True, exist_ok=True)
    program, output, weight, k, n, geometry = workload(model, batch, operator)
    source = folder / "gemm.progir"
    source.write_text(program.render(output))
    params = folder / "params.json"
    write_json(params, program.bindings())
    argv = [
        sys.executable,
        "frontend/tools/run_qwen_simulations.py",
        "--runner",
        str(args.runner),
        "--source",
        str(source),
        "--architecture",
        str(ARCHITECTURE),
        "--out",
        str(folder),
        "--params",
        str(params),
        *geometry,
    ]
    memory = FULL_HBM
    if layout != "hbm":
        placements = folder / "placement.json"
        write_json(placements, {weight: "HBF"})
        argv.extend(("--tensor-placements", str(placements)))
        if layout != "row":
            dims = (64, 32) if layout == "tile" else (min(2048, k & -k), 1)
            sidecar = folder / "layout.json"
            weight_layout = dict(tile_k=dims[0], tile_n=dims[1], matrix_k=k)
            if layout == "tile" and (
                padding := getattr(args, "column_padding_tiles", 0)
            ):
                weight_layout["column_padding_tiles"] = padding
            write_json(sidecar, {weight: weight_layout})
            argv.extend(("--tensor-layouts", str(sidecar)))
        profile = dict(args.hybrid_config)
        profile["hbf"] = dict(profile["hbf"])
        profile["hbf"]["stride_prefetch"] = prefetch
        profile["hbf"]["oracle_prefetch"] = control == "oracle"
        if control in {"E1", "E2", "E3"}:
            profile["hbf"]["backend"] = "streaming"
            profile["hbf"]["streaming_internal_GBps_per_stack"] = 2048
            profile["hbf"]["flashlab_online_read"] = {"enabled": False}
        if control in {"E1", "E2", "E6"}:
            profile["hbf"]["oracle_prefetch"] = True
        if control == "E1":
            profile["hbf"]["retain_prefetched_pages"] = True
        if args.channel_interleave:
            profile["hbf"]["address_mapping_policy"] = "channel_interleaved"
        memory = folder / "memory.yaml"
        memory.write_text(yaml.safe_dump(profile, sort_keys=False))
    argv.extend(("--memory", str(memory)))
    env = {
        **os.environ,
        "GTSIM_CORE_THREADS": str(args.threads),
        "GTSIM_CTA_WORKERS": str(args.frontend_workers),
    }
    with (folder / "driver.log").open("w") as log:
        subprocess.run(argv, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    timing = json.loads((folder / "result.json").read_text())["timing"]
    kernel = timing["per_kernel"][0]
    cycles = timing["total_cycles"]
    weight_bytes = k * n * 2
    if model == "qwen":
        weight_bytes *= len(set(program.bindings()["IDS"]))
    hbf = kernel.get("memory", {}).get("HBF", {})
    senses = hbf.get("counters", {}).get("nand_senses")
    result = dict(
        model=model,
        batch=batch,
        operator=operator,
        n=n,
        k=k,
        layout=layout,
        prefetch=prefetch,
        cycles=cycles,
        weight_bytes=weight_bytes,
        useful_weight_GBps=weight_bytes * 2 / cycles,
        hbf_bytes=hbf.get("read_bytes", 0),
        nand_senses=senses,
        l2_hbf_pages=kernel["hbf_l2_page_requests"],
        l2_prefetch_pages=kernel["hbf_l2_prefetch_pages"],
        l2_fill_bytes=kernel["hbf_l2_fill_bytes"],
    )
    if control is not None:
        result.update(
            experiment=control,
            amplification=hbf.get("read_bytes", 0) / weight_bytes,
            hbf_bus_utilization=hbf.get("read_bytes", 0) * 2 / (cycles * 4915.2),
            page_activity=kernel.get("hbf_page_activity", {}),
        )
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models",
        choices=("llama", "qwen", "glm"),
        nargs="+",
        default=("llama", "qwen"),
    )
    parser.add_argument(
        "--glm-operators",
        nargs="+",
        default=("index_k_projection", "kv_a", "q_a", "attention_output"),
    )
    parser.add_argument("--batches", type=int, nargs="+")
    parser.add_argument(
        "--layouts",
        choices=("hbm", "row", "column", "tile"),
        nargs="+",
        default=("hbm", "row", "column", "tile"),
    )
    parser.add_argument("--hybrid-profile", type=Path, default=HYBRID)
    parser.add_argument("--channel-interleave", action="store_true")
    parser.add_argument("--column-padding-tiles", type=int, default=0)
    parser.add_argument("--bdp-queues", action="store_true")
    parser.add_argument("--llama-b64-matrix", action="store_true")
    parser.add_argument("--paper-gemm-matrix", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frontend-workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.jobs, args.threads, args.frontend_workers, *(args.batches or ())) < 1:
        parser.error("all counts must be positive")
    if args.column_padding_tiles < 0:
        parser.error("column padding must be nonnegative")
    args.hybrid_config = yaml.safe_load(args.hybrid_profile.read_text())
    if args.bdp_queues:
        provision_prefetch_queues(args.hybrid_config)
    cases = [
        (model, batch, operator, layout, prefetch)
        for model in args.models
        for batch in (
            args.batches or ((16, 32, 64) if model == "glm" else (16, 64, 256))
        )
        for operator in (args.glm_operators if model == "glm" else (None,))
        for layout in args.layouts
        for prefetch in ((False,) if layout == "hbm" else (False, True))
    ]
    if args.paper_gemm_matrix:
        cases = [
            (model, batch, operator, layout, False, control)
            for model, operators in (
                ("qwen", ("gate-up", "down")),
                ("llama", ("gate-up", "down", "qkv", "o")),
            )
            for operator in operators
            for batch in (args.batches or (4, 16, 64))
            for layout, control in (("hbm", None), ("tile", "oracle"))
        ]
    if args.llama_b64_matrix:
        cases = [
            ("llama", 64, None, layout, stride, control)
            for control, layout, stride in (
                ("E0", "hbm", False),
                ("E1", "tile", False),
                ("E2", "tile", False),
                ("E3", "tile", True),
                ("E5", "tile", True),
                ("E6", "tile", False),
            )
        ]
    with ThreadPoolExecutor(args.jobs) as workers:
        results = list(workers.map(lambda trial: run(args, trial), cases))
    baseline = {
        (r["model"], r["batch"], r["operator"]): r["cycles"]
        for r in results
        if r["layout"] == "hbm"
    }
    for result in results:
        control = baseline.get((result["model"], result["batch"], result["operator"]))
        if control:
            result["relative_to_hbm"] = result["cycles"] / control
    write_json(args.out / "summary.json", results)


if __name__ == "__main__":
    main()
