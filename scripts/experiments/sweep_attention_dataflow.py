#!/usr/bin/env python3
"""Run the resource-bounded Experiment 004 attention dataflow search."""

import argparse
import asyncio
from collections import Counter
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import signal
import sys

from common import sweep_scheduler as queue


ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
sys.path[:0] = [str(FRONTEND / folder) for folder in ("src", "tools")]
from run_attention_dataflow import ARCH, MODEL, Dataflow
from report_attention_dataflow import write_report


OUTPUT = ROOT / "validation/results/004-attn-fusion-BWshaping"
DRIVER = Path("frontend/tools/run_attention_dataflow.py")
CONTEXTS = (10_000, 100_000)
DEVICES = ("full-hbm", "4f1m")
PLACEMENTS = (("HBM", "HBM"), ("HBF", "HBM"), ("HBM", "HBF"), ("HBF", "HBF"))
BASELINE = Dataflow()


@dataclass(frozen=True)
class Profile:
    memory: Path
    arch: Path
    smem: int = 227 * 1024


@dataclass(frozen=True)
class Case:
    context: int
    profile: str
    dataflow: Dataflow = BASELINE

    def entry(self):
        return dict(context=self.context, profile=self.profile, dataflow=asdict(self.dataflow))

    @property
    def id(self):
        return f"{self.context}-{self.profile}-{queue.fingerprint(self.entry())[:12]}"


def yaml_override(source, fields):
    lines = []
    stack = []
    seen = set()
    for line in source.splitlines():
        match = re.match(r"^( *)([\w_]+):\s*(.*)$", line)
        if not match:
            lines.append(line)
            continue
        indent, key, value = match.groups()
        while stack and stack[-1][0] >= len(indent):
            stack.pop()
        path = ".".join([name for _, name in stack] + [key])
        if not value or value.startswith("#"):
            stack.append((len(indent), key))
            for item, setting in fields.items():
                if item.rpartition(".")[0] == path and not re.search(
                    rf"(?m)^{' ' * (len(indent) + 2)}{re.escape(item.rpartition('.')[2])}:",
                    source,
                ):
                    lines.append(line)
                    line = f"{indent}  {item.rpartition('.')[2]}: {setting}"
                    seen.add(item)
        elif path in fields:
            line = f"{indent}{key}: {fields[path]}"
            seen.add(path)
        lines.append(line)
    if set(fields) - seen:
        raise ValueError(f"unmatched YAML profile fields: {set(fields) - seen}")
    return "\n".join(lines) + "\n"


def profiles(output):
    folder = output / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    original = "configs/memconf/"
    hbm = (ROOT / (original + "0F5M_channels.yaml")).read_text()
    hybrid = (ROOT / (original + "4F1M_die0k_base4m_no_megaplane.yaml")).read_text()
    statistics = {"hbm.statistics_interval_ps": 1_000_000}
    hbf_statistics = dict(statistics, **{"hbf.controller.statistics_interval_ps": 1_000_000})
    capacity = (128 * 1024, 127 * 1024)
    small_smem = folder / "smem-128k.yaml"
    small_smem.write_text((ROOT / ARCH).read_text() +
                          f"\nshared_memory_per_sm_bytes: {capacity[0]}\n"
                          f"shared_memory_per_cta_bytes: {capacity[1]}\n")
    configs = {
        "full-hbm": (hbm, statistics, ROOT / ARCH, 227 * 1024),
        "4f1m": (hybrid, hbf_statistics, ROOT / ARCH, 227 * 1024),
        "4f1m-sram8m": (hybrid, dict(hbf_statistics, **{
            "hbf.controller.base_die_sram_bytes_per_stack": 8 * 1024**2}),
            ROOT / ARCH, 227 * 1024),
        "4f1m-half-hbf-bw": (hybrid, dict(hbf_statistics, **{
            "hbf.read_bw_GBps": 1536, "hbf.controller.read_target_GBps_per_stack": 384}),
            ROOT / ARCH, 227 * 1024),
        "4f1m-smem128k": (hybrid, hbf_statistics, small_smem, capacity[1]),
    }
    result = {}
    for name, (text, fields, arch, smem) in configs.items():
        memory = folder / (name + ".yaml")
        memory.write_text(yaml_override(text, fields))
        result[name] = Profile(memory, arch, smem)
    return result


def input_signature(runner, model, hardware):
    paths = [runner, model, ROOT / DRIVER, *FRONTEND.joinpath("src").rglob("*.py")]
    paths += list(FRONTEND.joinpath("lib").rglob("*.flowir"))
    paths += [FRONTEND / "asm/qwen3/experiments/attention_dataflow.progir",
              ROOT / "frontend/tools/run_qwen_simulations.py",
              *[p.memory for p in hardware.values()], *[p.arch for p in hardware.values()]]
    result = {}
    for path in sorted(set(paths)):
        with path.open("rb") as stream:
            result[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def job_for(case, output, runner, model, profile, inputs, *, preflight=False):
    key = queue.fingerprint(dict(case=case.entry(), inputs=inputs, preflight=preflight))
    command = (sys.executable, str(DRIVER), "--runner", str(runner), "--model", str(model),
               "--memory", str(profile.memory), "--architecture", str(profile.arch),
               "--smem-limit", str(profile.smem), "--context", str(case.context),
               "--candidate", json.dumps(asdict(case.dataflow)),
               "--fingerprint", key)
    folder = output / ("preflight" if preflight else "cases") / case.id
    command += ("--out", str(folder), "--preflight" if preflight else "--save-ir")
    return queue.Job(case.id, key, command, folder)


def valid_result(job):
    saved = queue.read_json(job.output / "result.json")
    return (saved.get("timing", {}).get("total_cycles", 0) > 0 and
            queue.read_json(job.output / "provenance.json").get("candidate_fingerprint") == job.fingerprint)


def structural(contexts):
    for context, profile, r, splits, scores in product(contexts, DEVICES, (8, 16), (1, 32),
                                                       ("register", "HBM")):
        yield Case(context, profile, replace(BASELINE, heads=r, splits=splits, scores=scores))
    for context, (k, v), scores in product(contexts, PLACEMENTS[1:], ("register", "HBM")):
        yield Case(context, "4f1m", replace(BASELINE, k_tier=k, v_tier=v, scores=scores))


def finalists(records, fields):
    best = {}
    for case, row in records.items():
        if row["status"] != "SUCCESS":
            continue
        key = tuple(getattr(case, f) if hasattr(case, f) else getattr(case.dataflow, f)
                    for f in fields)
        rank = row["cycles"], case.id
        if key not in best or rank < best[key][0]:
            best[key] = rank, case
    return {case for _, case in best.values()}


def variants(cases, **parameters):
    for case, choices in product(cases, product(*parameters.values())):
        yield replace(case, dataflow=replace(case.dataflow, **dict(zip(parameters, choices))))

def guided_cases(output, roots):
    """Expand local neighbors using the measured load path and CTA coverage."""
    choices = set()
    decisions = []
    for case in sorted(roots, key=lambda c: c.id):
        data = queue.read_json(output / "cases" / case.id / "result.json")
        meta = data["compile_metadata"]
        kernels = data["timing"]["per_kernel"]
        candidate = case.dataflow
        path = {op: sum(k["operations"].get(op, {}).get("critical_path_cycles", 0)
                        for k in kernels) for op in ("key", "value")}
        sms = max(k["active_sms"] for k in kernels if k["id"] != "merge")
        access = meta["native_tensor_accesses"]
        kv_bytes = sum(tensors.get(name, {}).get("load_bytes", 0)
                       for tensors in access.values() for name in ("K", "V"))
        model = meta["model"]
        minimum = sum(c + 1 for c in model["CONTEXTS"]) * model["HKV"] * model["D"] * 4
        coverage = sms / model["NUM_SMS"]
        neighbors = {}
        if path["value"] > path["key"]:
            neighbors["V dominates the critical-path loads"] = [
                replace(candidate, v_slots=3, v_after="independent"),
                replace(candidate, k_slots=1, v_slots=3, v_after="producer_issue"),
            ]
        if kv_bytes > minimum * 1.25 and candidate.heads < model["HQ"] // model["HKV"]:
            neighbors["TMA rereads KV for multiple CTA groups"] = [
                replace(candidate, heads=model["HQ"] // model["HKV"]),
                replace(candidate, heads=model["HQ"] // model["HKV"], splits=64),
            ]
        if coverage < .8:
            neighbors["Fewer than 80 percent of SMs were active"] = [
                replace(candidate, splits=min(candidate.splits * 2, case.context + 1)),
                replace(candidate, heads=max(1, candidate.heads // 2), splits=max(8, candidate.splits)),
            ]
        if candidate.hbf_ahead:
            regions = [r for k in kernels for r in k["prefetch_regions"]]
            late_fraction = sum(not r["ready_at_first_use"] for r in regions) / max(1, len(regions))
            if late_fraction > .25:
                neighbors["More than 25 percent of HBF regions were late"] = [
                    replace(candidate, hbf_ahead=4), replace(candidate, hbf_ahead=16),
                ]
        for explanation, alternatives in neighbors.items():
            for alternative in alternatives:
                trial = replace(case, dataflow=alternative)
                choices.add(trial)
                decisions.append(dict(seed=case.id, candidate=trial.id, reason=explanation,
                                      load_path_cycles=path, active_sm_fraction=coverage,
                                      logical_kv_amplification=kv_bytes / minimum))
    queue.write_json(output / "guided_decisions.json", decisions)
    return choices


async def run(args, output, runner, model):
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = str(FRONTEND / "src")
    profiles_by_name = profiles(output)
    inputs = input_signature(runner, model, profiles_by_name)
    scheduler = queue.SweepScheduler(output, ROOT, cpu_budget=args.cpu_budget, status_seconds=3600)
    manifest = dict(inputs=inputs, contexts=args.contexts, phases={})
    results = {}
    groups = {}
    baselines = {Case(context, profile) for context, profile in product(args.contexts, DEVICES)}

    async def phase(label, cases):
        cases = set(cases)
        groups[label] = cases
        new = sorted(cases - results.keys(), key=lambda c: (c.context, c.profile, c.id))
        manifest["phases"][label] = dict(candidates=[
            dict(id=c.id, **c.entry()) for c in sorted(cases, key=lambda case: case.id)
        ])
        queue.write_json(output / "candidate_manifest.json", manifest)
        if not new:
            return
        checks = [job_for(c, output, runner, model,
                          profiles_by_name[c.profile], inputs, preflight=True) for c in new]
        print(f"{label}: {len(new)} new candidates", flush=True)
        checked = await scheduler.run(label + " preflight", checks, ramp=False,
                                      validate_resume=lambda j: queue.read_json(
                                          j.output / "compile_summary.json").get("status") == "SUCCESS")
        jobs = []
        for case, check in zip(new, checks, strict=True):
            record = checked[check.id]
            summary = queue.read_json(check.output / "compile_summary.json")
            if record["status"] == "SUCCESS":
                jobs.append(job_for(case, output, runner, model,
                                    profiles_by_name[case.profile], inputs))
            else:
                results[case] = dict(id=case.id, phase=label, **case.entry(),
                                     status=summary.get("status", record["status"]),
                                     reason=summary.get("reason", record["error"]), cycles=None)
        measured = await scheduler.run(label, jobs, validate_resume=valid_result)
        for case in new:
            if case.id not in measured:
                continue
            record = measured[case.id]
            saved = queue.read_json(output / "cases" / case.id / "result.json")
            results[case] = dict(id=case.id, phase=label, **case.entry(), status=record["status"],
                                 reason=record["error"], elapsed_seconds=record["elapsed_seconds"],
                                 peak_ram_bytes=record["resources"].get("peak_ram_bytes"),
                                 cycles=saved["timing"]["total_cycles"] if record["status"] == "SUCCESS" else None)
        queue.write_json(output / "case_results.json", list(results.values()))
        with (output / "case_results.csv").open("w") as stream:
            columns = tuple(dict.fromkeys(k for row in results.values() for k in row))
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(results.values())

    try:
        task = asyncio.current_task()
        for signum in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
        await phase("baseline", baselines)
        if any(results[c]["status"] != "SUCCESS" for c in baselines):
            raise RuntimeError("a required decode baseline failed")
        if args.baseline_only:
            return
        await phase("structural", structural(args.contexts))
        await phase("tiling-only", variants(baselines, tile=(64, 128)))
        roots = finalists(results, ("context", "profile", "scores")) | finalists(
            results, ("context", "profile", "k_tier", "v_tier"))
        mapping = set(variants(roots, tile=(64, 128), splits=(8, 16, 32, 64)))
        mapping |= set(variants(roots, cta_order=("split",)))
        await phase("mapping", mapping)
        schedule_space = dict(k_slots=(1, 2), v_slots=(1, 2),
                              v_after=("independent", "producer_issue", "probability"))
        await phase("scheduling-only", variants(baselines, **schedule_space))
        temporal_roots = finalists(results, ("context", "profile", "scores")) | finalists(
            results, ("context", "profile", "k_tier", "v_tier"))
        temporal = set(variants(temporal_roots, **schedule_space))
        prefetch_roots = {c for c in temporal_roots if "HBF" in (c.dataflow.k_tier, c.dataflow.v_tier)}
        prefetch_roots |= {Case(context, "4f1m", replace(BASELINE, k_tier=k, v_tier=v))
                           for context, (k, v) in product(args.contexts, PLACEMENTS[1:])}
        temporal |= set(variants(prefetch_roots, hbf_ahead=(2, 8)))
        await phase("temporal", temporal)
        guided_roots = finalists(results, ("context", "profile", "k_tier", "v_tier"))
        await phase("guided", guided_cases(output, guided_roots))
        winners = finalists(results, ("context", "profile", "k_tier", "v_tier"))
        hybrid = {c for c in winners if c.profile == "4f1m"}
        sensitivity = {replace(c, profile=profile) for c, profile in product(
            hybrid, ("4f1m-half-hbf-bw", "4f1m-smem128k", "4f1m-sram8m"))}
        sensitivity |= set(variants({replace(c, profile="4f1m-smem128k") for c in hybrid},
                                    tile=(64,), k_slots=(1, 2), v_slots=(1,)))
        sensitivity |= {replace(c, profile="4f1m-sram8m") for c in temporal
                        if c.dataflow.hbf_ahead and c in results and results[c]["status"] == "SUCCESS"}
        await phase("capacity-and-bandwidth", sensitivity)
        write_report(output, results, groups)
        counts = Counter(r["status"] for r in results.values())
        scheduler.event("SWEEP_COMPLETE", statuses=counts,
                        peak_ram_utilization=scheduler.peak_utilization)
    finally:
        scheduler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--runner", type=Path, default=ROOT / "build/gtsim_program")
    parser.add_argument("--model", type=Path, default=ROOT / MODEL)
    parser.add_argument("--contexts", type=int, nargs="+", default=CONTEXTS)
    parser.add_argument("--cpu-budget", type=int, default=queue.CPU_BUDGET)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if min(args.contexts) < 127:
        parser.error("the sweep requires at least 128 visible KV tokens")
    if args.report_only:
        output = args.output.resolve()

        def case_from(row):
            return Case(row["context"], row["profile"], Dataflow(**row["dataflow"]))

        saved = queue.read_json(output / "candidate_manifest.json")
        records = json.loads((output / "case_results.json").read_text())
        write_report(output, {case_from(row): row for row in records
                              if row["context"] in args.contexts},
                     {name: {case_from(row) for row in phase["candidates"]}
                      for name, phase in saved["phases"].items()})
        return
    queue.use_pidfd_child_watcher()
    asyncio.run(run(args, args.output.resolve(), args.runner.resolve(), args.model.resolve()))


if __name__ == "__main__":
    main()
