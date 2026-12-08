#!/usr/bin/env python3
"""Reconcile the Experiment 004 sweep manifest with native simulation evidence."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from common.sweep_scheduler import fingerprint


DEFAULT = Path("validation/results/004-attn-fusion-BWshaping")
PHASES = ("baseline", "structural", "tiling-only", "mapping", "scheduling-only",
          "temporal", "guided", "capacity-and-bandwidth")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_result(entry, folder, inputs):
    identity = {key: entry[key] for key in ("context", "profile", "dataflow")}
    signature = fingerprint(dict(case=identity, inputs=inputs, preflight=False))
    result = read(folder / "result.json")
    status = read(folder / "case_status.json")
    provenance = read(folder / "provenance.json")
    match = status["fingerprint"] == provenance["candidate_fingerprint"] == signature
    require(status["status"] == "SUCCESS" and match, "result and manifest fingerprints differ")
    require(all((folder / name).stat().st_size for name in ("attention.flowir", "attention.nvir")),
            "missing lowered workload")
    meta = result["compile_metadata"]
    timing = result["timing"]
    candidate = entry["dataflow"]
    model = meta["model"]
    require(meta["candidate"] == candidate and meta["visible_kv_tokens"] == entry["context"] + 1,
            "simulation used different attention parameters")
    require(model["CONTEXTS"] == [entry["context"]] * model["B"], "cached lengths differ")
    require(meta["placement"]["K"] == candidate["k_tier"] and
            meta["placement"]["V"] == candidate["v_tier"], "requested KV placement differs")
    for name, tier in meta["placement"].items():
        require(name in timing["tensor_addresses"].get(tier, {}), f"{name} routed to a different tier")
    kernels = timing["per_kernel"]
    expected = ["online"] if candidate["scores"] == "register" else ["qk", "av"]
    split = candidate["splits"]
    if split > 1:
        expected.append("merge")
    require([k["id"] for k in kernels] == expected, "wrong kernel boundaries")
    require(timing["total_cycles"] == kernels[-1]["device_complete_cycle"] > 0,
            "wrong last-output timing boundary")

    accessed = meta["native_tensor_accesses"]
    group = model["HQ"] // model["HKV"]
    groups_per_kv = (group + candidate["heads"] - 1) // candidate["heads"]
    tokens = sum(context + 1 for context in model["CONTEXTS"])
    kv_bytes = tokens * model["HKV"] * model["D"] * 2 * groups_per_kv
    for name in ("K", "V"):
        measured = sum(tensors.get(name, {}).get("load_bytes", 0) for tensors in accessed.values())
        require(measured == kv_bytes, f"{name} has unexpected native byte coverage")

    if candidate["scores"] == "HBM":
        score_bytes = tokens * model["HQ"] * 4
        require(accessed["qk"]["Scores"]["store_bytes"] ==
                accessed["av"]["Scores"]["load_bytes"] == score_bytes,
                "materialized score traffic differs from visible extent")
    else:
        require(all("Scores" not in tensors for tensors in accessed.values()),
                "fused case emitted global score traffic")

    query_rows = model["HQ"] * model["B"]
    expected_ctas = model["B"] * model["HKV"] * groups_per_kv * split
    previous_end = 0
    active_prefetch = 0
    hbf_bytes = 0
    for k in kernels:
        name = k["id"]
        require(k["cta_count"] == (query_rows if name == "merge" else expected_ctas),
                f"{name} CTA count does not match partition")
        require(previous_end <= k["start_cycle"] < k["device_complete_cycle"],
                f"{name} has invalid device interval")
        previous_end = k["device_complete_cycle"]
        resources = meta["resources"][name]
        require(resources["shared_bytes"] <= meta["smem_limit"] and
                resources["register_bytes"] <= 256 * 1024, f"{name} exceeds resource limits")
        regions = k["prefetch_regions"]
        active_prefetch += len(regions)
        for region in regions:
            if region["ready_at_first_use"]:
                require(0 <= region["enqueue_cycle"] <= region["ready_cycle"] <=
                        region["first_use_cycle"], "prefetch readiness is temporally impossible")
        hbf_bytes += k["memory"].get("HBF", {}).get("read_bytes", 0)
    require(bool(active_prefetch) == bool(candidate["hbf_ahead"]), "HBF prefetch did not match request")
    require(bool(hbf_bytes) == any(candidate[k] == "HBF" for k in ("k_tier", "v_tier")),
            "HBF traffic does not match static placement")
    return timing["total_cycles"]


def audit(output, contexts, partial):
    manifest = read(output / "candidate_manifest.json")
    phases = manifest["phases"]
    entries = {}
    for phase in phases.values():
        for entry in phase["candidates"]:
            if entry["context"] in contexts:
                entries[entry["id"]] = entry
    statuses = Counter()
    measured = {}
    rejected = {}
    problems = []
    for case, entry in sorted(entries.items()):
        folder = output / "cases" / case
        status_path = folder / "case_status.json"
        if not status_path.is_file():
            preflight_folder = output / "preflight" / case
            summary_path = preflight_folder / "compile_summary.json"
            summary = read(summary_path) if summary_path.exists() else {}
            if summary.get("status") in ("UNSUPPORTED", "INFEASIBLE"):
                reason = summary.get("reason")
                if not reason:
                    problems.append(f"{case}: missing compile rejection reason")
                statuses[summary["status"]] += 1
                rejected[case] = summary["status"], reason
            else:
                statuses["PENDING"] += 1
            continue
        status = read(status_path)["status"]
        statuses[status] += 1
        if status == "SUCCESS":
            try:
                measured[case] = verify_result(entry, folder, manifest["inputs"])
            except (ValueError, KeyError, OSError) as error:
                problems.append(f"{case}: {error}")
        else:
            problems.append(f"{case}: simulation status {status}")
    missing_phases = [phase for phase in PHASES if phase not in phases]
    if not partial and not missing_phases and not statuses["PENDING"]:
        try:
            verify_deliverables(output, contexts, phases, measured, rejected)
        except (ValueError, KeyError, OSError) as error:
            problems.append(str(error))
    print(json.dumps(dict(contexts=contexts, statuses=statuses, missing_phases=missing_phases,
                          problems=problems), indent=2))
    return not problems and (partial or (not missing_phases and not statuses["PENDING"]))


def verify_deliverables(output, contexts, phases, measured, rejected):
    rows = [r for r in read(output / "case_results.json") if r["context"] in contexts]
    with (output / "case_results.csv").open() as stream:
        tabular = {r["id"]: r for r in csv.DictReader(stream) if int(r["context"]) in contexts}
    require(len(rows) == len(tabular) == len(measured) + len(rejected),
            "published candidate counts differ from native and preflight results")
    for row in rows:
        case = row["id"]
        require(row["status"] == tabular[case]["status"], f"{case} has different published statuses")
        if case in measured:
            require(row["status"] == "SUCCESS" and row["cycles"] == measured[case] == int(tabular[case]["cycles"]),
                    f"{case} publishes different native cycle counts")
        else:
            require((row["status"], row["reason"]) == rejected[case],
                    f"{case} publishes a different compile rejection")

    with (output / "kernel_metrics.csv").open() as stream:
        metrics = Counter(row["case"] for row in csv.DictReader(stream) if int(row["context"]) in contexts)
    for row in rows:
        if row["id"] in measured:
            expected = (1 if row["dataflow"]["scores"] == "register" else 2) + (row["dataflow"]["splits"] > 1)
            require(metrics[row["id"]] == expected, f"{row['id']} lacks per-kernel metrics")

    guides = read(output / "guided_decisions.json")
    guided_cases = {entry["id"] for entry in phases["guided"]["candidates"] if entry["context"] in contexts}
    explained = {g["candidate"] for g in guides if g["seed"] in measured and g["reason"]}
    require(guided_cases <= explained, "metrics-guided candidates lack measured seed evidence")
    for context in contexts:
        candidates = [r for r in rows if r["context"] == context and r["id"] in measured]
        hybrid = [r["dataflow"] for r in candidates if r["profile"] == "4f1m"]
        require({(d["k_tier"], d["v_tier"]) for d in hybrid} ==
                {("HBM", "HBM"), ("HBF", "HBM"), ("HBM", "HBF"), ("HBF", "HBF")},
                f"{context}: missing a measured KV placement")
        require(any(d["hbf_ahead"] for d in hybrid), f"{context}: no measured HBF prefetch")
        profiles = {r["profile"] for r in candidates}
        require({"full-hbm", "4f1m", "4f1m-sram8m", "4f1m-half-hbf-bw",
                 "4f1m-smem128k"} <= profiles, f"{context}: missing a hardware profile")

    report = (output / "report.md").read_text()
    charts = re.findall(r"\]\((figures/[^)]+\.png)\)", report)
    graphs = re.findall(r"\]\((dataflow-graphs/[^)]+\.md)\)", report)
    require(len(charts) >= 4 and len(charts) == len(graphs),
            "report lacks timeline and dependency graph pairs")
    for path in charts:
        with (output / path).open("rb") as stream:
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"invalid timeline file {path}")
    for path in graphs:
        diagram = (output / path).read_text()
        require("flowchart LR" in diagram and "Loop bindings and guards" in diagram,
                f"missing lowered dataflow in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--contexts", type=int, nargs="+", default=(10_000, 100_000))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.output, args.contexts, args.partial) else 1)


if __name__ == "__main__":
    main()
