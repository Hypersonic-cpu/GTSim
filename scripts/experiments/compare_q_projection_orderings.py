#!/usr/bin/env python3
"""Complete matched ordering comparisons for the fastest distinct compute tilings."""

import argparse
import asyncio
import csv
from dataclasses import replace
import os
from pathlib import Path
import signal

from sweep_q_projection import (
    Candidate, FRONTEND, ORDERINGS, QSchedule, ROOT, input_manifest, queue,
    result_present, run_phase, same_simulation_inputs,
)
from report_q_projection import metrics, table


async def run(output, runner, groups, include_from=None):
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = str(FRONTEND / "src")
    manifest = queue.read_json(output / "candidate_manifest.json")
    memory = Path(manifest["hbf_memory_override"]) if manifest.get("hbf_memory_override") else None
    inputs = manifest["provenance"]
    if not same_simulation_inputs(input_manifest(runner, memory), inputs):
        raise RuntimeError("current inputs differ from the recorded sweep")
    with (output / "case_results.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["hardware"] == "4f1m" and r["status"] == "SUCCESS"]
    row_by_id = {r["case"]: r for r in rows}
    selected = {}
    schedule_keys = ("bn", "bk", "split_k", "pf_bn", "pf_bk", "ahead")
    for row in sorted(rows, key=lambda r: (int(r["total_cycles"]), r["case"])):
        geometry = tuple(row[k] for k in ("bn", "bk", "split_k"))
        selected.setdefault(geometry, row)
        if len(selected) == groups:
            break
    schedules = {tuple(int(row[k]) for k in schedule_keys): row
                 for row in selected.values()}
    if include_from is not None:
        with include_from.open() as stream:
            for row in csv.DictReader(stream):
                schedules.setdefault(tuple(int(row[k]) for k in schedule_keys), row)
    jobs, measured, blocks = {}, {}, []
    for rank, (parameters, row) in enumerate(schedules.items(), 1):
        schedule = QSchedule(ordering=row["ordering"], **dict(zip(schedule_keys, parameters)))
        candidates = []
        orders = ("n_major",) if schedule.split_k == 1 else ORDERINGS
        for order in orders:
            case = Candidate("ordering-control", replace(schedule, ordering=order), root=output, memory=memory)
            candidates.append(case)
            prior = row_by_id.get(case.id)
            if prior:
                reference = replace(case, phase=prior["phase"])
                job = reference.job(runner, inputs)
                saved = queue.read_json(job.output / "case_status.json")
                if (saved.get("status") == "SUCCESS" and saved.get("fingerprint") == job.fingerprint
                        and result_present(job)):
                    measured[case.id] = metrics(reference, saved)
                    continue
            jobs[case.id] = case
        blocks.append((rank, schedule, candidates))

    folder = output / "ordering-control"
    pilot = queue.read_json(output / "pilot/resource_usage.json")
    memory_per_job = queue.PILOT_RAM_MULTIPLIER * max(
        pilot["peak_ram_bytes"], pilot.get("cgroup_peak_bytes") or 0)
    scheduler = queue.SweepScheduler(folder, ROOT, job_ram=memory_per_job)
    try:
        task = asyncio.current_task()
        for signum in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
        queue.write_json(folder / "candidate_manifest.json", dict(
            provenance=inputs, new=[c.entry(inputs) for c in jobs.values()],
            reused=list(measured)))
        for case, record in await run_phase(scheduler, list(jobs.values()), runner, inputs):
            measured[case.id] = metrics(case, record)
        report, result_rows = ["# Matched 4F1M ordering comparisons", ""], []
        for rank, schedule, candidates in blocks:
            results = [measured[c.id] for c in candidates]
            values = [r["total_cycles"] for r in results if r["status"] == "SUCCESS"]
            fastest = min(values) if values else None
            report += [
                f"## Group {rank}", "",
                f"BN={schedule.bn}, BK={schedule.bk}, Split-K={schedule.split_k}, "
                f"prefetch={schedule.pf_bn}×{schedule.pf_bk}, Ahead={schedule.ahead}.", "",
                *table(("Ordering", "Total cycles", "Relative to fastest", "Status"), (
                    (r["ordering"], r.get("total_cycles", "—"),
                     f"{r['total_cycles'] / fastest:.3f}×" if r["status"] == "SUCCESS" else "—",
                     r["status"]) for r in results)), "",
            ]
            if schedule.split_k == 1:
                report += ["The six orderings produce the same task sequence at Split-K=1.", ""]
            result_rows.extend(dict(group=rank, **r) for r in results)
        (folder / "comparison.md").write_text("\n".join(report))
        with (folder / "case_results.csv").open("w") as stream:
            writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in result_rows for k in r)))
            writer.writeheader()
            writer.writerows(result_rows)
        scheduler.event("ORDERING_COMPARISON_COMPLETE", groups=len(blocks), measured=len(result_rows))
    finally:
        scheduler.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=ROOT / "build/gtsim_program")
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--include-from", type=Path,
                        help="Also compare the fixed schedules in a previous case-results CSV")
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive")
    queue.use_pidfd_child_watcher()
    asyncio.run(run(args.output.resolve(), args.runner.resolve(), args.groups,
                    args.include_from and args.include_from.resolve()))
