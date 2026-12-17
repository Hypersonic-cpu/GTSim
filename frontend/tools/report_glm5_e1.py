"""Report completed runs from the GLM-5.2 E1 decode matrix."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

import yaml

from workload.report import coordinates

COMPONENTS = (
    "Projection and attention setup",
    "Indexer read",
    "Indexer compute and stalls",
    "Top-K",
    "Main KV read",
    "Sparse attention compute and stalls",
    "FFN / MoE",
    "Launch and drain",
    "NAND program stall",
)


def overlap(selection):
    previous = {}
    tokens, pages = [], []
    for stream, request, _, layer, query, ids in selection["records"]:
        if stream != "attention":
            continue
        key = request, layer, query
        token_ids = set(ids)
        page_ids = {
            page
            for token in ids
            for page in range(token * 656 // 4096, ((token + 1) * 656 - 1) // 4096 + 1)
        }
        if key in previous:
            old_tokens, old_pages = previous[key]
            tokens.append(len(old_tokens & token_ids) / len(token_ids))
            pages.append(len(old_pages & page_ids) / len(page_ids))
        previous[key] = token_ids, page_ids
    return {
        "selected_token_overlap": statistics.mean(tokens) if tokens else None,
        "selected_page_overlap": statistics.mean(pages) if pages else None,
    }


def summarize_case(path, warmup):
    config = json.loads((path / "resolved_config.json").read_text())
    timing = json.loads((path / "result.json").read_text())["timing"]
    selection = json.loads((path / "selection.json").read_text())
    memory = yaml.safe_load(Path(config["hardware"]["memory"]).read_text())
    flash = memory.get("hbf", {})
    controller = flash.get("controller", {})
    stack_count = (
        controller["stacks"]
        if flash.get("flashlab_online_read", {}).get("enabled")
        else 0
    )
    planes_per_stack = (
        controller["dies_per_stack"] * controller["planes_per_die"]
        if stack_count
        else 0
    )
    busy_by_stack = {}
    clock = 1980  # The E1 matrix fixes configs/v0.1.0/h100-sxm.yaml.
    batch = config["execution"]["batch_size"]
    by_step = defaultdict(Counter)
    counters = Counter()
    ffn = set()
    cursor = 0
    for kernel in timing["per_kernel"]:
        step, _, layer, operator = coordinates(kernel["id"])
        components = by_step[step]
        device = kernel["device_cycles"]
        if operator == "post_norm":
            ffn.add((step, layer))
        if (step, layer) in ffn:
            components["FFN / MoE"] += device
        elif operator == "index_topk":
            components["Top-K"] += device
        elif operator in {"index_score", "sparse_mla"}:
            index = operator == "index_score"
            measured = ("index_keys", "new_keys") if index else ("kv_row", "new_row")
            read = sum(
                kernel["operations"][key]["critical_path_cycles"] for key in measured
            )
            if not 0 <= read <= device:
                raise ValueError(f"invalid critical path attribution in {kernel['id']}")
            components["Indexer read" if index else "Main KV read"] += read
            components[
                "Indexer compute and stalls"
                if index
                else "Sparse attention compute and stalls"
            ] += device - read
        else:
            components["Projection and attention setup"] += device
        components["Launch and drain"] += kernel["complete_cycle"] - cursor - device
        cursor = kernel["complete_cycle"]
        hbf = kernel["memory"].get("HBF", {})
        if hbf.get("write_bytes", 0):
            raise ValueError(f"read-only E1 case wrote to HBF in {kernel['id']}")
        if step >= warmup:
            counters.update(hbf.get("counters", {}))
            if stack_count and (plane_times := hbf.get("unit_busy_ticks")):
                kind = {"index_score": "index_keys", "sparse_mla": "main_kv"}.get(
                    operator, "other"
                )
                busy = busy_by_stack.setdefault(kind, [0] * stack_count)
                for plane, ticks in plane_times.items():
                    busy[int(plane) // planes_per_stack] += ticks
        components["NAND program stall"] = 0

    if cursor != timing["total_cycles"]:
        raise ValueError(f"unattributed program time in {path}")
    if sorted(by_step) != list(range(config["execution"]["steps"])):
        raise ValueError(f"unexpected completed decode steps in {path}")
    steps = [
        {"step": step, "cycles": sum(values.values()), "breakdown_cycles": dict(values)}
        for step, values in sorted(by_step.items())
    ]
    measured_steps = steps[warmup:]
    if not measured_steps:
        raise ValueError(f"no measured steps in {path} after warmup")
    mean_cycles = statistics.mean(step["cycles"] for step in measured_steps)
    return {
        "case": path.name,
        "batch": batch,
        "selection_sha256": config["workload"]["selection_sha256"],
        "selector_cost_sha256": config["workload"]["input_sha256"].get("selector_cost"),
        "mean_step_us": mean_cycles / clock,
        "tokens_per_second": batch * clock * 1e6 / mean_cycles,
        "mean_breakdown_us": {
            name: statistics.mean(
                step["breakdown_cycles"].get(name, 0) for step in measured_steps
            )
            / clock
            for name in COMPONENTS
        },
        "steps": steps,
        "hbf_counters": dict(counters),
        "hbf_plane_busy_ps_by_stack": busy_by_stack,
        "reserved_bytes": timing["reserved_bytes"],
        **overlap(selection),
    }


def plot(rows, path):
    import matplotlib.pyplot as plt

    baseline = [row for row in rows if row["case"].count("-") == 1]
    batches = sorted({row["batch"] for row in baseline})
    if not batches:
        raise ValueError("no B0–B4 results to plot")
    fig, axes = plt.subplots(
        1, len(batches), figsize=(4.1 * len(batches), 5), squeeze=False
    )
    for axis, batch in zip(axes[0], batches):
        panel = [row for row in baseline if row["batch"] == batch]
        labels = [row["case"].split("-")[0] for row in panel]
        bottoms = [0.0] * len(panel)
        for component in COMPONENTS:
            values = [row["mean_breakdown_us"][component] / 1000 for row in panel]
            axis.bar(labels, values, bottom=bottoms, label=component)
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
        axis.set_title(f"Batch {batch}")
        axis.set_ylabel("Mean decode step (ms)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.savefig(path, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    rows = []
    incomplete = []
    for status in sorted(args.run_root.glob("*/run_status.json")):
        state = json.loads(status.read_text())["status"]
        if state == "completed":
            rows.append(summarize_case(status.parent, args.warmup))
        else:
            incomplete.append(f"{status.parent.name} ({state})")
    if not rows:
        parser.error("no completed cases")
    for batch in {row["batch"] for row in rows}:
        group = [row for row in rows if row["batch"] == batch]
        hashes = {
            (row["selection_sha256"], row["selector_cost_sha256"]) for row in group
        }
        if len(hashes) != 1:
            raise ValueError(f"trace inputs differ across policies at batch {batch}")
        demand = next((row for row in group if row["case"] == f"B1-b{batch}"), None)
        if demand:
            for row in group:
                row["speedup_over_demand_only"] = (
                    demand["mean_step_us"] / row["mean_step_us"]
                )
    for row in rows:
        if row["case"].count("-") == 2:
            parent = row["case"].rsplit("-", 1)[0]
            baseline = next((item for item in rows if item["case"] == parent), None)
            if baseline:
                row["oracle_latency_reduction"] = (
                    1 - row["mean_step_us"] / baseline["mean_step_us"]
                )
    (args.run_root / "breakdown.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.figure:
        plot(rows, args.figure)
    if incomplete:
        print("Incomplete cases:", ", ".join(incomplete))
    print("| Case | Mean step (ms) | Tokens/s | Oracle latency reduction |")
    print("| --- | ---: | ---: | ---: |")
    for row in sorted(rows, key=lambda item: (item["batch"], item["case"])):
        reduction = row.get("oracle_latency_reduction")
        delta = "" if reduction is None else f"{reduction:.2%}"
        print(
            f"| {row['case']} | {row['mean_step_us'] / 1000:.3f} | "
            f"{row['tokens_per_second']:,.1f} | {delta} |"
        )


if __name__ == "__main__":
    main()
