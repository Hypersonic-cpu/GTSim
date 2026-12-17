"""Generate and run the GLM-5.2 E1 decode matrix from a radix trace archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import yaml

from run_experiment import SELECTION_FIELDS
from run_qwen_simulations import sha

FLASHLAB = Path("configs/memconf/comparison/flashlab.yaml")
FULL_HBM = Path("configs/v0.1.0/memory_full_hbm-0F5M.yaml")
SOFTWARE = "configs/software/glm5/e1_decode.yaml"
CAPACITY = 128 << 30
CACHE_PER_STACK = 24 << 20
ORACLES = ("indexer_read", "top_k", "main_kv_read")
MEASURED = ("index_keys", "new_keys", "kv_row", "new_row")
STEPS = 8


def write_input(path, value, *, resume):
    content = (
        json.dumps(value, indent=2, sort_keys=True) + "\n"
        if path.suffix == ".json"
        else yaml.safe_dump(value, sort_keys=False)
    )
    if resume and path.exists():
        if path.read_text() != content:
            raise ValueError(
                f"{path} has different inputs; use a fresh output directory"
            )
        return
    path.write_text(content)


def trace_inputs(
    archive, out, *, batches, steps, seed, reduced_overlap, resume, window_steps=None
):
    window_steps = window_steps or steps
    with np.load(archive, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        context = metadata["context_length"]
        ids, starts, ends = data["ids"], data["starts"], data["ends"]
        overflow = data["overflow"]
        scans = np.where(overflow, 6, 2)
        refinement = np.where(overflow, 0, data["reads"][:, 1:5].sum(axis=1))
        if (
            metadata["layer_index"] != 6
            or ids.shape[1] != 2048
            or len(ids) < max(batches) * window_steps
            or not np.all((starts[:, None] <= ids) & (ids < ends[:, None]))
            or np.any(ends > context)
        ):
            raise ValueError("invalid E1 layer 6 Top-K trace")

    sorted_ids = np.sort(ids, axis=1)
    if np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]):
        raise ValueError("duplicate token IDs in E1 trace")

    first_rows = list(range(0, len(ids) - window_steps + 1, window_steps))
    random.Random(seed).shuffle(first_rows)
    write_input(
        out / "trace_metadata.json",
        {
            "source": metadata,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "window_starts": first_rows[: max(batches)],
            "source_query_start": int(ends[0]) - 1,
            "seed": seed,
            "reduced_overlap": reduced_overlap,
        },
        resume=resume,
    )
    for batch in batches:
        trace_rows = np.arange(steps)[:, None] + np.array(first_rows[:batch])[None, :]
        write_input(
            out / f"selector-cost-b{batch}.json",
            {
                "scans": scans[trace_rows].tolist(),
                "refinement": refinement[trace_rows].tolist(),
            },
            resume=resume,
        )
        records = []
        for request, first in enumerate(first_rows[:batch]):
            rng = random.Random(seed + request)
            previous = set()
            for step in range(steps):
                current = set(ids[first + step].tolist())
                if reduced_overlap and previous:
                    overlap = sorted(current & previous)
                    current.difference_update(rng.sample(overlap, len(overlap) // 2))
                    while len(current) < ids.shape[1]:
                        candidate = rng.randrange(context)
                        if candidate not in previous:
                            current.add(candidate)
                records.append(["attention", request, step, 6, 0, sorted(current)])
                previous = current
        write_input(
            out / f"selection-b{batch}.json",
            {
                "version": 1,
                "fields": SELECTION_FIELDS,
                "records": records,
            },
            resume=resume,
        )
    return context


def memory_profile(variant, package, cache_bytes):
    profile = yaml.safe_load(FLASHLAB.read_text())
    layout = profile["address_layout"]
    capacity = CAPACITY if package == "legacy" else layout["hbm_capacity_bytes"]
    profile["hbm"]["capacity_bytes_per_stack"] = capacity
    layout.update(hbm_capacity_bytes=capacity, hbf_base=capacity)
    if variant == "B0":
        hbm = yaml.safe_load(FULL_HBM.read_text())
        if package == "4f1m":
            hbm["hbm"].update(
                model_channels=True,
                stacks=5,
                channels_per_stack=16,
                capacity_bytes_per_stack=capacity,
            )
            capacity *= 5
            layout.update(hbm_capacity_bytes=capacity, hbf_base=capacity)
        else:
            hbm["hbm"].update(profile["hbm"])
            hbm["d2dlink"] = {"gpu_to_hbm": profile["d2dlink"]["gpu_to_hbm"]}
        hbm["address_layout"] = dict(layout, hbf_capacity_bytes=0)
        return hbm
    online = profile["hbf"]["flashlab_online_read"]
    if variant in {"B2", "B3", "B4"}:
        online["scheduler"] = "ready_plane"
        if package == "legacy":
            profile["hbf"]["controller"]["planes_per_address_group"] = 96
    if variant in {"B3", "B4"}:
        online.update(
            cache_admission="history_second_reference",
            kv_cache_bytes_per_stack=cache_bytes,
        )
    if variant == "B4":
        online["layer_lookahead_prefetch"] = True
    return profile


def verify_resume(config, output, command, runner_sha):
    expected = yaml.safe_load(config.read_text())
    resolved = json.loads((output / "resolved_config.json").read_text())
    provenance = json.loads((output / "provenance.json").read_text())
    inputs = expected["inputs"]
    hashes = resolved["workload"]["input_sha256"]
    if (
        resolved["command"] != command[1:]
        or any(
            resolved[key] != expected[key]
            for key in ("execution", "hardware", "inputs")
        )
        or resolved["software_sha256"] != sha(Path(expected["software"]))
        or hashes["attention_selection"]
        != sha(Path(inputs["attention_selection"]["path"]))
        or hashes["selector_cost"] != sha(Path(inputs["selector_cost"]))
        or provenance["runner_sha256"] != runner_sha
        or provenance["architecture_sha256"]
        != sha(Path(expected["hardware"]["architecture"]))
        or provenance["memory_sha256"] != sha(Path(expected["hardware"]["memory"]))
        or any(
            sha(Path(path)) != digest
            for path, digest in provenance["source_sha256"].items()
        )
    ):
        raise ValueError(
            f"{output} was completed with different inputs or code; use a fresh output directory"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--package", choices=("legacy", "4f1m"), default="legacy")
    parser.add_argument(
        "--cache-mib-per-stack", type=int, default=CACHE_PER_STACK >> 20
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["B0", "B1", "B2", "B3", "B4"],
        default=["B0", "B1", "B2", "B3", "B4"],
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--attention-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-cycles", type=int, default=2_000_000_000)
    parser.add_argument("--oracles", action="store_true")
    parser.add_argument("--reduced-overlap", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 1 if args.attention_only else STEPS
    if args.attention_only and args.steps != 1:
        parser.error("--attention-only requires exactly one step")
    if args.oracles and "B4" not in args.variants:
        parser.error("--oracles requires B4")
    if min(args.batches) < 1 or min(args.steps, args.jobs, args.max_cycles) < 1:
        parser.error("batch sizes and steps must be positive")
    if args.cache_mib_per_stack < 1 and set(args.variants) & {"B3", "B4"}:
        parser.error("B3 and B4 require a positive cache budget")
    args.out.mkdir(parents=True, exist_ok=True)
    context = trace_inputs(
        args.trace,
        args.out,
        batches=args.batches,
        steps=args.steps,
        seed=args.seed,
        reduced_overlap=args.reduced_overlap,
        window_steps=STEPS if args.attention_only else None,
        resume=args.resume,
    )
    jobs = []
    for variant in args.variants:
        memory = args.out / f"memory-{variant}.yaml"
        write_input(
            memory,
            memory_profile(variant, args.package, args.cache_mib_per_stack << 20),
            resume=args.resume,
        )
        placement = {}
        if variant != "B0":
            placement = {
                "main_kv_history": "HBF",
                "index_key_history": {
                    "tier": "HBF",
                    "request_alignment_bytes": 96 * 4096,
                },
            }
            if args.package == "4f1m":
                placement["weights"] = "HBF"
        for batch in args.batches:
            name = f"{variant}-b{batch}"
            config = args.out / f"{name}.yaml"
            write_input(
                config,
                {
                    "version": 1,
                    "software": (
                        "configs/software/glm5/e1_attention.yaml"
                        if args.attention_only
                        else SOFTWARE
                    ),
                    "hardware": {
                        "architecture": "configs/v0.1.0/h100-sxm.yaml",
                        "memory": str(memory),
                    },
                    "placement": placement,
                    "execution": {
                        "phase": "decode",
                        "batch_size": batch,
                        "initial_context_length": context,
                        "steps": args.steps,
                    },
                    "measure_selector": False,
                    "inputs": {
                        "attention_selection": {
                            "provider": "trace",
                            "path": str(args.out / f"selection-b{batch}.json"),
                        },
                        "selector_cost": str(args.out / f"selector-cost-b{batch}.json"),
                        "expert_routing": {
                            "provider": "synthetic",
                            "distribution": "uniform",
                            "seed": args.seed + 1,
                        },
                    },
                },
                resume=args.resume,
            )
            jobs.append((config, name, None))
            if (
                args.oracles
                and variant == "B4"
                and (args.package == "4f1m" or batch in {1, 32})
            ):
                jobs.extend((config, f"{name}-{oracle}", oracle) for oracle in ORACLES)

    runner_sha = sha(args.runner) if args.resume and not args.prepare_only else None

    def run_case(job):
        config, name, oracle = job
        output = args.out / name
        status = output / "run_status.json"
        command = [
            sys.executable,
            "frontend/tools/run_experiment.py",
            str(config),
            "--runner",
            str(args.runner),
            "--out",
            str(output),
            "--progress",
            "--max-cycles",
            str(args.max_cycles),
        ]
        for label in MEASURED:
            command.extend(["--measure-operation", label])
        if oracle:
            command.extend(["--oracle", oracle])
        if args.resume and status.is_file():
            state = json.loads(status.read_text())["status"]
            if state == "completed" and (output / "result.json").is_file():
                verify_resume(config, output, command, runner_sha)
                print(f"{name} already completed with matching inputs", flush=True)
                return name, 0
        with (args.out / f"{name}.log").open("w") as log:
            status_code = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        print(f"{name} finished ({status_code})", flush=True)
        return name, status_code

    if not args.prepare_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            failures = [name for name, code in executor.map(run_case, jobs) if code]
        if failures:
            parser.exit(1, f"Failed cases: {', '.join(failures)}\n")


if __name__ == "__main__":
    main()
