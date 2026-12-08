"""Summarize Experiment 004 results and render measured memory timelines."""

from collections import Counter, defaultdict
import csv
from dataclasses import replace
import json
from statistics import median

from parser import ast as A, parse_file


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def result(output, case):
    with (output / "cases" / case.id / "result.json").open() as stream:
        return json.load(stream)


def graph(case):
    d = case.dataflow
    lines = ["```mermaid", "flowchart LR",
             f'  Q["Q (HBM)"] --> QK["QK, {d.heads} Q heads per CTA group"]',
             f'  K["K ({d.k_tier})"] --> QK',
             f'  V["V ({d.v_tier})"] --> AV["AV, V issue {d.v_after}"]']
    if d.scores == "HBM":
        lines += ['  QK --> Scores["Scaled FP32 scores (HBM)"] --> SM["Stable softmax"]']
    else:
        lines += ['  QK --> SM["Online softmax (registers)"]']
    lines += ['  SM --> AV', '  AV --> State["Per-partition m, l, o"]']
    if d.splits > 1:
        lines += [f'  State --> LSE["{d.splits} weighted partials and LSE (HBM)"]',
                  '  LSE --> Merge["Stable merge and normalization"] --> O["Output (HBM)"]']
    else:
        lines += ['  State --> Norm["Normalization"] --> O["Output (HBM)"]']
    if d.hbf_ahead:
        lines += [f'  HBF["NAND → HBF SRAM, Ahead={d.hbf_ahead}"] -.-> ' + name
                  for name, tier in (("K", d.k_tier), ("V", d.v_tier)) if tier == "HBF"]
    return [*lines, "```", ""]


def write_native_graph(path, ir_path):
    """Render the actual lowered producer, phase and buffer-reuse edges."""
    program = parse_file(ir_path)
    lines = ["# Lowered attention dependencies", "",
             "The diagrams show the emitted instruction patterns. A loop-carried edge "
             "can connect different iterations of the same pattern.", ""]
    for region in program.regions:
        launch = ", ".join(region.after) if region.after else "program start"
        lines.extend([f"## {region.symbol}", "", f"Launch after {launch}.", "",
                      "```mermaid", "flowchart LR"])
        names = {op.id: f"p{i}" for i, op in enumerate(region.ops)}
        tensors = {t.id: f"t{i}" for i, t in enumerate(region.tensors)}
        for tensor in region.tensors:
            label = f"{tensor.id} ({tensor.tier.value})" if tensor.tier else tensor.id
            lines.append(f'  {tensors[tensor.id]}["{label}"]')
        for op in region.ops:
            kind = ", ".join(sorted({step.opcode.value for step in op.steps}))
            lines.append(f'  {names[op.id]}["{op.id}: {kind}"]')
            deps = dict.fromkeys((*op.dependencies, *(d for s in op.steps for d in s.dependencies)))
            for dep in deps:
                lines.append(f'  {names[dep.source]} -->|"{dep.phase.value}: {dep.label}"| {names[op.id]}')
            for step in op.steps:
                if step.region is None or step.region.tensor not in tensors:
                    continue
                tensor = tensors[step.region.tensor]
                if step.opcode == A.NativeOpcode.TMA_LOAD:
                    lines.append(f'  {tensor} -->|TMA load| {names[op.id]}')
                elif step.opcode == A.NativeOpcode.TMA_STORE:
                    lines.append(f'  {names[op.id]} -->|TMA store| {tensor}')
        lines.extend(["```", "", "Loop bindings and guards", "",
                      *table(("Rule", "Sources", "Bindings", "Guard"),
                             ((r.id, ", ".join(r.sources),
                               ", ".join(f"{k} = {v}" for k, v in r.producer_bindings),
                               r.static_if) for r in region.dependency_rules))])
    path.write_text("\n".join(lines))


def timeline(folder, case, data):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    timing = data["timing"]
    prefetch = [region for kernel in timing["per_kernel"] for region in kernel["prefetch_regions"]]
    ratios = [1, 2, 1] if prefetch else [1, 2]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(11, 2 + sum(ratios)),
                            sharex=True, gridspec_kw={"height_ratios": ratios})
    resources, bandwidth = axes[:2]
    cycle_to_us = 1 / 1980
    seen = set()
    for y, kernel in enumerate(timing["per_kernel"]):
        start = kernel["start_cycle"] * cycle_to_us
        stop = kernel["device_complete_cycle"] * cycle_to_us
        resources.barh(y, stop - start, left=start, color="#cfdae0", label="Kernel" if y == 0 else None)
        bands = (("key", "K load", "#18856b", -.27), ("qk", "QK", "#1464a0", -.09),
                 ("value", "V load", "#7d56a0", .09), ("pv", "PV", "#d65f29", .27))
        for op, label, color, offset in bands:
            span = kernel.get("operations", {}).get(op, {})
            if span.get("instructions", 0):
                begin = span["start_cycle"] * cycle_to_us
                end = span["end_cycle"] * cycle_to_us
                resources.barh(y + offset, end - begin, left=begin, height=.15, color=color,
                               label=label if op not in seen else None)
                seen.add(op)
    resources.set_yticks(range(len(timing["per_kernel"])), [k["id"] for k in timing["per_kernel"]])
    resources.legend(loc="upper left", ncols=5)
    for tier, bins in timing.get("memory_bandwidth", {}).items():
        signals = {key for bucket in bins for key in bucket["bytes"]}
        for key in sorted(signals):
            points = []
            previous_end = 0
            for bucket in bins:
                start, end = bucket["start_ps"], bucket["end_ps"]
                if start > previous_end:
                    points.append((previous_end / 1e6, 0))
                points.append((start / 1e6, bucket["bytes"].get(key, 0) * 1000 / (end - start)))
                previous_end = end
            points.append((previous_end / 1e6, 0))
            if any(y for _, y in points):
                x, y = zip(*points)
                bandwidth.step(x, y, where="post", label=f"{tier} {key.replace('_', ' ')}")
    bandwidth.set(ylabel="Measured GB/s")
    if bandwidth.lines:
        bandwidth.legend(loc="upper right", ncols=2)
    if prefetch:
        events = defaultdict(int)
        for region in prefetch:
            ready, release = region["ready_cycle"], region["last_consumer_complete_cycle"]
            if 0 <= ready < release:
                events[ready] += region["bytes"]
                events[release] -= region["bytes"]
        active = 0
        x, y = [0.0], [0.0]
        for cycle, delta in sorted(events.items()):
            active += delta
            x.append(cycle * cycle_to_us)
            y.append(active / 2**20)
        x.append(timing["total_cycles"] * cycle_to_us)
        y.append(y[-1])
        axes[2].step(x, y, where="post", color="#7d56a0")
        axes[2].set(ylabel="Ready KV (MiB)", title="Fully ready until the last measured consumer")
    axes[-1].set(xlabel="Device time (µs)")
    fig.suptitle(f"{case.context:,} cached KV tokens · {case.profile}")
    fig.tight_layout()
    fig.savefig(folder / f"{case.id}.png", dpi=145)
    plt.close(fig)


def metrics(case, data):
    timing = data["timing"]
    metadata = data["compile_metadata"]
    sms = metadata["model"]["NUM_SMS"]
    for k in timing["per_kernel"]:
        hbm = k["memory"].get("HBM", {})
        hbf = k["memory"].get("HBF", {})
        counts = hbf.get("counters", {})
        resources = metadata["resources"][k["id"]]
        loads = metadata["native_tensor_accesses"][k["id"]]
        prefetch = k["prefetch_regions"]
        leads = [r["first_use_cycle"] - r["ready_cycle"]
                 for r in prefetch if r["ready_at_first_use"]]
        cycles = max(k["device_cycles"], 1)
        path = k["dependency_path_cycles"]
        yield dict(
            case=case.id, context=case.context, profile=case.profile,
            kernel=k["id"], cycles=k["device_cycles"],
            hbm_read_bytes=hbm.get("read_bytes", 0), hbm_write_bytes=hbm.get("write_bytes", 0),
            hbf_read_bytes=hbf.get("read_bytes", 0), hbf_write_bytes=hbf.get("write_bytes", 0),
            hbm_read_gbps=hbm.get("read_bytes", 0) * 1.98 / cycles,
            hbf_read_gbps=hbf.get("read_bytes", 0) * 1.98 / cycles,
            hbf_sense_commands=counts.get("sense_commands", 0),
            hbf_sensed_bytes=counts.get("sensed_bytes", 0),
            hbf_sram_peak_bytes=hbf.get("gauges", {}).get("sram_peak_reserved_bytes", 0),
            hbf_prefetch_fill_bytes=counts.get("prefetch_bytes", 0),
            hbf_resident_read_bytes=counts.get("resident_read_bytes", 0),
            hbf_sum_read_response_cycles=hbf.get("read_latency_cycles", 0),
            hbm_sum_read_response_cycles=hbm.get("read_latency_cycles", 0),
            hbf_prefetch_regions=len(prefetch), hbf_late_regions=len(prefetch) - len(leads),
            hbf_useful_lead_median_cycles=median(leads) if leads else None,
            hbf_capacity_stall_events=timing["prefetch_capacity_stalls"],
            k_tma_load_ops=loads.get("K", {}).get("load_ops", 0),
            v_tma_load_ops=loads.get("V", {}).get("load_ops", 0),
            k_tma_load_bytes=loads.get("K", {}).get("load_bytes", 0),
            v_tma_load_bytes=loads.get("V", {}).get("load_bytes", 0),
            scores_tma_load_bytes=loads.get("Scores", {}).get("load_bytes", 0),
            scores_tma_store_bytes=loads.get("Scores", {}).get("store_bytes", 0),
            ctas=k["cta_count"], active_sms=k["active_sms"],
            sm_active_fraction=k["active_sm_cycles"] / (sms * cycles),
            cta_smem_bytes=resources["shared_bytes"], cta_register_bytes=resources["register_bytes"],
            tensor_pipeline_inflight_fraction=k["pipeline_inflight_fraction"].get("Tensor", 0),
            tma_pipeline_inflight_fraction=k["pipeline_inflight_fraction"].get("TMA", 0),
            dependency_wait_cycles=k["dependency_path_wait_cycles"],
            critical_path_load_cycles=path.get("LD", 0),
            critical_path_tensor_cycles=path.get("Tensor", 0),
            qk_path_cycles=k["operations"].get("qk", {}).get("critical_path_cycles", 0),
            av_path_cycles=k["operations"].get("pv", {}).get("critical_path_cycles", 0),
        )


def read_overlap(data):
    bins = data["timing"].get("memory_bandwidth", {})
    active = {}
    for tier in ("HBM", "HBF"):
        active[tier] = {row["start_ps"] for row in bins.get(tier, ())
                        if any(row["bytes"].get(key, 0) for key in ("demand_read", "resident_read"))}
    both = active["HBM"] & active["HBF"]
    return len(both)


def write_report(output, results, groups):
    successful = {c: r for c, r in results.items() if r["status"] == "SUCCESS"}
    statuses = Counter(r["status"] for r in results.values())

    def winner(cases):
        return min((c for c in cases if c in successful),
                   key=lambda c: (successful[c]["cycles"], c.id), default=None)

    def cycle(case):
        return f"{successful[case]['cycles']:,}" if case else "—"

    def choose(group, context, profile):
        return winner(c for c in group if c.context == context and c.profile == profile)

    def summary(case):
        if case is None:
            return ("—",) * 7
        meta = case.dataflow
        return (case.context, case.profile, f"{meta.k_tier}/{meta.v_tier}", meta.scores,
                f"{meta.heads}/{meta.splits}/{meta.tile}",
                f"{meta.k_slots}/{meta.v_slots} · {meta.v_after} · {meta.hbf_ahead}",
                cycle(case))

    contexts = sorted({case.context for case in results})
    devices = ("full-hbm", "4f1m")
    complete = bool(groups.get("capacity-and-bandwidth")) and all(
        c in results for c in groups["capacity-and-bandwidth"] if c.context in contexts)
    lines = [
        "# Experiment 004 · Qwen3-235B-A22B decode attention",
        "",
        "Only QK, softmax, AV and output reduction are timed. Context is the cached length. "
        "The currently visible token is included. K/V placements start with a read-only snapshot.",
        "",
        ", ".join(f"{count} {status.lower()}" for status, count in sorted(statuses.items())) + ".",
        "",
        "## Search ablations",
        "",
        *table(("Context", "Profile", "Baseline", "Tiling only", "Scheduling only",
                "Full DSE" if complete else "Best measured so far", "Improvement"),
               ((ctx, prof, cycle(base), cycle(tiling), cycle(scheduling), cycle(best),
                 f"{1 - successful[best]['cycles']/successful[base]['cycles']:.1%}")
                for ctx in contexts for prof in devices
                for base in [choose(groups.get("baseline", ()), ctx, prof)]
                for tiling in [choose(groups.get("tiling-only", ()), ctx, prof)]
                for scheduling in [choose(groups.get("scheduling-only", ()), ctx, prof)]
                for best in [choose(successful, ctx, prof)] if best and base)),
        "Tiling-only holds the baseline partition, sharing, fusion, placement and load dependencies fixed. "
        "Scheduling-only holds those values and the tile size fixed.",
        "",
        "## Best measured parameters",
        "",
    ]
    keys = {(c.context, c.profile, c.dataflow.k_tier, c.dataflow.v_tier) for c in successful}
    best_by_route = {key: winner(c for c in successful
                                if (c.context, c.profile, c.dataflow.k_tier, c.dataflow.v_tier) == key)
                     for key in sorted(keys)}
    lines += table(("Context", "Profile", "K/V", "Scores", "Heads/Splits/Tile",
                    "K/V slots · trigger · HBF lookahead", "Cycles"),
                   (summary(case) for case in best_by_route.values()))
    lines += ["## Fusion boundary", ""]
    lines += table(("Context", "Profile", "Online scores", "HBM scores",
                    "HBM scores cycles / online cycles"),
                   ((ctx, profile, cycle(online), cycle(materialized),
                     f"{successful[materialized]['cycles']/successful[online]['cycles']:.3f}×")
                    for ctx in contexts for profile in devices
                    for online in [choose((c for c in successful if c.dataflow.scores == "register"),
                                          ctx, profile)]
                    for materialized in [choose((c for c in successful if c.dataflow.scores == "HBM"),
                                                ctx, profile)]
                    if online and materialized))
    lines += ["## Matched structural changes", ""]
    structural_controls = (
        ("Group 8 → 16 query heads", {"heads": 8}, {"heads": 16}),
        ("Split-KV 1 → 32", {"splits": 1}, {"splits": 32}),
        ("Registers → HBM scores", {"scores": "register"}, {"scores": "HBM"}),
    )
    lines += table(("Context", "Profile", "Transformation", "Before cycles", "After cycles",
                    "Cycle change"),
                   ((base.context, base.profile, label, cycle(first), cycle(second),
                     f"{successful[second]['cycles']/successful[first]['cycles']-1:+.1%}")
                    for base in sorted(groups.get("baseline", ()), key=lambda c: (c.context, c.profile))
                    if base.context in contexts
                    for label, before, after in structural_controls
                    for first in [replace(base, dataflow=replace(base.dataflow, **before))]
                    for second in [replace(base, dataflow=replace(base.dataflow, **after))]
                    if first in successful and second in successful))
    lines += ["## Capacity and bandwidth sensitivity", ""]
    lines += table(("Context", "Matching hardware variant", "K/V", "Base cycles", "Variant cycles",
                    "Variation"),
                   ((case.context, case.profile, f"{k}/{v}", cycle(base), cycle(case),
                     f"{successful[case]['cycles']/successful[base]['cycles']-1:+.1%}")
                    for (ctx, profile, k, v), case in best_by_route.items()
                    if profile not in devices
                    for base in [next((b for b in successful if b.context == ctx and b.profile == "4f1m"
                                       and b.dataflow == case.dataflow), None)]
                    if base))
    with (output / "kernel_metrics.csv").open("w", newline="") as stream:
        writer = None
        for case in successful:
            for row in metrics(case, result(output, case)):
                if writer is None:
                    writer = csv.DictWriter(stream, tuple(row))
                    writer.writeheader()
                writer.writerow(row)
    lines += ["## Representative measured dataflows", ""]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    graphs = output / "dataflow-graphs"
    graphs.mkdir(exist_ok=True)
    representatives = {choose(successful, ctx, prof) for ctx in contexts for prof in devices}
    for residency in ("HBM", "register"):
        representatives.add(winner(c for c in successful if c.dataflow.scores == residency))
    representatives.add(winner(c for c in successful if c.dataflow.hbf_ahead))
    for context in contexts:
        representatives.add(winner(c for c in successful if c.context == context
                                   and c.profile == "4f1m"
                                   and c.dataflow.k_tier != c.dataflow.v_tier))
    for case in sorted(representatives - {None}, key=lambda c: (c.context, c.profile, c.id)):
        data = result(output, case)
        timing = data["timing"]
        lines += [f"### {case.id} · {cycle(case)} cycles", ""]
        lines += graph(case)
        write_native_graph(graphs / f"{case.id}.md", output / "cases" / case.id / "attention.nvir")
        timeline(figures, case, data)
        lines += [f"![Measured memory and kernel timeline](figures/{case.id}.png)", ""]
        lines += table(("Kernel", "Cycles", "HBM read bytes", "HBF read bytes", "LD path cycles",
                        "QK path cycles", "AV path cycles", "CTA SMEM", "CTA registers"),
                       ((k["id"], k["device_cycles"],
                         k["memory"].get("HBM", {}).get("read_bytes", 0),
                         k["memory"].get("HBF", {}).get("read_bytes", 0),
                         k["dependency_path_cycles"].get("LD", 0),
                         k.get("operations", {}).get("qk", {}).get("critical_path_cycles", 0),
                         k.get("operations", {}).get("pv", {}).get("critical_path_cycles", 0),
                         data["compile_metadata"]["resources"][k["id"]]["shared_bytes"],
                         data["compile_metadata"]["resources"][k["id"]]["register_bytes"])
                        for k in timing["per_kernel"]))
        accesses = data["compile_metadata"]["native_tensor_accesses"]
        kv_load = sum(tensors.get(name, {}).get("load_bytes", 0)
                      for tensors in accesses.values() for name in ("K", "V"))
        score_transfer = sum(tensors.get("Scores", {}).get(direction, 0)
                             for tensors in accesses.values()
                             for direction in ("load_bytes", "store_bytes"))
        parts = [f"K/V TMA moved {kv_load / 2**20:.2f} MiB."]
        if score_transfer:
            parts.append(f"Materialized scores added {score_transfer / 2**20:.2f} MiB of TMA traffic.")
        if case.dataflow.k_tier != case.dataflow.v_tier:
            parts.append(f"HBM and HBF both completed reads in {read_overlap(data):,} one-microsecond bins.")
        if case.dataflow.hbf_ahead:
            spans = [region for kernel in timing["per_kernel"] for region in kernel["prefetch_regions"]]
            ready = sum(r["ready_at_first_use"] for r in spans)
            parts.append(f"{ready:,}/{len(spans):,} HBF regions were fully ready at first use.")
        lines += [" ".join(parts), "",
                  f"[Lowered producer and reuse edges](dataflow-graphs/{case.id}.md) · "
                  f"[Kernel metrics and bandwidth bins](cases/{case.id}/result.json)", ""]
    lines += [
        "Bars for QK and AV span the first instruction start to the last completion in that kernel. "
        "The traced dependency path uses the latest explicit predecessor. Tensor in-flight fractions "
        "include execution waits and do not measure physical issue-busy cycles.",
        "",
        "The runner uses one resident execution graph at a time. Static K/V placements use preloaded "
        "snapshots. Runtime migration, HBF writes, and cross-CTA SMEM/register transfers are unsupported.",
        "",
        "[All candidate statuses](case_results.csv) · [Per-kernel metrics](kernel_metrics.csv) "
        "· [Sweep manifest](candidate_manifest.json)",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
