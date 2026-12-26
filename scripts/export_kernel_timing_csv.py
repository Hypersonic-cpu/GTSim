"""Export per-kernel timing and bandwidth metrics from a GTSim result.json to CSV."""

import argparse
import csv
import json
from pathlib import Path

import yaml


FIELDNAMES = [
    "order",
    "kernel",
    "state",
    "launch_cycle",
    "start_cycle",
    "device_complete_cycle",
    "complete_cycle",
    "device_cycles",
    "pct_of_total",
    "hbf_read_bytes",
    "hbf_read_GBps",
    "hbm_read_bytes",
    "hbm_write_bytes",
    "hbm_rw_GBps",
    "sensed_bytes",
    "sensed_MB",
    "nand_senses",
    "prefetch_hits",
    "prefetch_merges",
    "merged_page_requests",
    "hbf_l2_page_requests",
    "hbf_l2_prefetch_pages",
    "hbf_l2_fill_bytes",
    "cta_count",
    "active_sms",
]


def load_core_frequency_mhz(result_path, explicit_mhz):
    if explicit_mhz is not None:
        return explicit_mhz
    resolved_path = result_path.parent / "resolved_config.json"
    if resolved_path.is_file():
        resolved = json.loads(resolved_path.read_text())
        arch_path = Path(resolved.get("hardware", {}).get("architecture", ""))
        if arch_path.is_file():
            arch = yaml.safe_load(arch_path.read_text())
            if "core_frequency_mhz" in arch:
                return float(arch["core_frequency_mhz"])
    return 1980.0


def build_rows(timing, core_frequency_mhz):
    total_cycles = timing["total_cycles"]
    freq_ghz = core_frequency_mhz / 1000.0
    rows = []
    for order, kernel in enumerate(timing["per_kernel"]):
        hbf = kernel.get("memory", {}).get("HBF", {})
        hbm = kernel.get("memory", {}).get("HBM", {})
        counters = hbf.get("counters", {})
        cycles = kernel.get("device_cycles", 0)
        hbf_read_bytes = hbf.get("read_bytes", 0)
        hbm_read_bytes = hbm.get("read_bytes", 0)
        hbm_write_bytes = hbm.get("write_bytes", 0)
        sensed_bytes = counters.get("sensed_bytes", 0)
        rows.append(
            {
                "order": order,
                "kernel": kernel["id"],
                "state": kernel.get("state", ""),
                "launch_cycle": kernel.get("launch_cycle", 0),
                "start_cycle": kernel.get("start_cycle", 0),
                "device_complete_cycle": kernel.get("device_complete_cycle", 0),
                "complete_cycle": kernel.get("complete_cycle", 0),
                "device_cycles": cycles,
                "pct_of_total": round(100.0 * cycles / total_cycles, 3) if total_cycles else 0.0,
                "hbf_read_bytes": hbf_read_bytes,
                "hbf_read_GBps": round(hbf_read_bytes * freq_ghz / cycles, 2) if cycles else 0.0,
                "hbm_read_bytes": hbm_read_bytes,
                "hbm_write_bytes": hbm_write_bytes,
                "hbm_rw_GBps": round((hbm_read_bytes + hbm_write_bytes) * freq_ghz / cycles, 2) if cycles else 0.0,
                "sensed_bytes": sensed_bytes,
                "sensed_MB": round(sensed_bytes / 1e6, 3),
                "nand_senses": counters.get("nand_senses", 0),
                "prefetch_hits": counters.get("prefetch_hits", 0),
                "prefetch_merges": counters.get("prefetch_merges", 0),
                "merged_page_requests": counters.get("merged_page_requests", 0),
                "hbf_l2_page_requests": kernel.get("hbf_l2_page_requests", 0),
                "hbf_l2_prefetch_pages": kernel.get("hbf_l2_prefetch_pages", 0),
                "hbf_l2_fill_bytes": kernel.get("hbf_l2_fill_bytes", 0),
                "cta_count": kernel.get("cta_count", 0),
                "active_sms": kernel.get("active_sms", 0),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Path to result.json or a run directory containing result.json")
    parser.add_argument("-o", "--out", type=Path, help="Output CSV path (default: <run_dir>/kernels.csv)")
    parser.add_argument(
        "--mode",
        choices=("order", "time-desc"),
        default="order",
        help="order: kernel invocation order (default); time-desc: sorted by device_cycles descending",
    )
    parser.add_argument("--core-frequency-mhz", type=float, help="Override GPU core frequency in MHz")
    args = parser.parse_args()

    result_path = args.result / "result.json" if args.result.is_dir() else args.result
    if not result_path.is_file():
        parser.error(f"result file not found: {result_path}")
    out_path = args.out or result_path.parent / (
        "kernels_time_desc.csv" if args.mode == "time-desc" else "kernels.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    timing = json.loads(result_path.read_text())["timing"]
    freq_mhz = load_core_frequency_mhz(result_path, args.core_frequency_mhz)
    rows = build_rows(timing, freq_mhz)
    if args.mode == "time-desc":
        rows.sort(key=lambda r: (-r["device_cycles"], r["order"]))

    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
