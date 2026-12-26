"""Plot per-interval bandwidth series from a GTSim result.json with kernel annotations."""

import argparse
import csv
import json
from pathlib import Path

import yaml

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as error:
    raise SystemExit(f"matplotlib required: {error}")


INTERVAL_US_FALLBACK = 10.0


def load_core_frequency_mhz(result_path):
    resolved_path = result_path.parent / "resolved_config.json"
    if resolved_path.is_file():
        resolved = json.loads(resolved_path.read_text())
        arch_path = Path(resolved.get("hardware", {}).get("architecture", ""))
        if arch_path.is_file():
            arch = yaml.safe_load(arch_path.read_text())
            if "core_frequency_mhz" in arch:
                return float(arch["core_frequency_mhz"])
    return 1980.0


def load_read_ceilings(result_path):
    resolved_path = result_path.parent / "resolved_config.json"
    ceilings = {}
    if resolved_path.is_file():
        resolved = json.loads(resolved_path.read_text())
        memory_path = Path(resolved.get("hardware", {}).get("memory", ""))
        if memory_path.is_file():
            memory = yaml.safe_load(memory_path.read_text())
            for tier, key in (("HBF", "hbf"), ("HBM", "hbm")):
                value = memory.get(key, {}).get("read_bw_GBps", 0)
                if value:
                    ceilings[tier] = float(value)
    return ceilings


def series_to_gbks(samples):
    points = []
    for sample in samples:
        span_s = (sample["end_ps"] - sample["start_ps"]) / 1e12
        if span_s <= 0:
            continue
        mid_us = (sample["start_ps"] + sample["end_ps"]) / 2 / 1e6
        for name, text in (("demand_read", "read"), ("demand_write", "write")):
            value = sample.get("bytes", {}).get(name, 0)
            if value:
                points.append((mid_us, value / span_s / 1e9, text))
    return points


def write_legend(path, kernels, freq_mhz):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["no", "kernel", "launch_cycle", "launch_us", "start_us", "device_cycles"])
        for no, kernel in enumerate(kernels, start=1):
            writer.writerow(
                [
                    no,
                    kernel["id"],
                    kernel.get("launch_cycle", 0),
                    round(kernel.get("launch_cycle", 0) / freq_mhz, 3),
                    round(kernel.get("start_cycle", 0) / freq_mhz, 3),
                    kernel.get("device_cycles", 0),
                ]
            )


def plot_run(result_path, out_dir, freq_mhz):
    timing = json.loads(result_path.read_text())["timing"]
    bandwidth = timing.get("memory_bandwidth") or {}
    kernels = timing["per_kernel"]
    total_us = timing["total_cycles"] / freq_mhz
    if not bandwidth:
        raise SystemExit(f"{result_path}: timing.memory_bandwidth is empty (statistics_interval_ps unset?)")

    tiers = {tier: series_to_gbks(samples) for tier, samples in sorted(bandwidth.items())}
    ceilings = load_read_ceilings(result_path)
    has_write = any(text == "write" for _, _, text in tiers.get("HBM", []))
    rows = 1 + (1 if has_write else 0)
    fig, axes = plt.subplots(
        rows, 1, figsize=(30, 5.5 * rows), sharex=True, squeeze=False,
        gridspec_kw={"hspace": 0.08},
    )
    axes = axes[:, 0]

    launches_us = [kernel.get("launch_cycle", 0) / freq_mhz for kernel in kernels]

    panel = 0
    for tier in ("HBF", "HBM"):
        if tier not in tiers:
            continue
        ax = axes[panel]
        for text, style in (("read", "-"), ("write", "--")):
            points = [(us, gbks) for us, gbks, kind in tiers[tier] if kind == text]
            if points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, style, drawstyle="steps-mid", linewidth=1.2,
                        label=f"{tier} {text}")
        if tier in ceilings:
            ax.axhline(ceilings[tier], color="red", linestyle=":", linewidth=1.0,
                       label=f"{tier} read ceiling {ceilings[tier]:.0f} GB/s")
        panel += 1

    for ax in axes:
        ax.set_ylabel("GB/s")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)
        ax.margins(y=0.12)
        ax.tick_params(labelbottom=False)

    for no, us in enumerate(launches_us, start=1):
        for ax in axes:
            ax.axvline(us, color="grey", linewidth=0.5, alpha=0.6, zorder=0)
        top = axes[0]
        top.annotate(str(no), (us, 1.0), xycoords=("data", "axes fraction"),
                     rotation=90, fontsize=7, ha="right", va="top", color="black")
    axes[-1].set_xlabel(f"time (us), total {total_us:.1f} us, markers = kernel launch")
    axes[0].legend(loc="center right", fontsize=9)
    fig.align_ylabels(axes)

    stem = result_path.parent.name
    png_path = out_dir / f"{stem}_bw.png"
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    legend_path = out_dir / f"{stem}_kernels.csv"
    write_legend(legend_path, kernels, freq_mhz)
    return png_path, legend_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+",
                        help="Run directories containing result.json (or result.json paths)")
    parser.add_argument("-o", "--out", type=Path, help="Output directory (default: <first run dir>/bw_curves)")
    parser.add_argument("--core-frequency-mhz", type=float, help="Override GPU core frequency in MHz")
    args = parser.parse_args()

    out_dir = args.out or args.runs[0].parent / "bw_curves"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        result_path = run / "result.json" if run.is_dir() else run
        if not result_path.is_file():
            raise SystemExit(f"result file not found: {run}")
        freq_mhz = args.core_frequency_mhz or load_core_frequency_mhz(result_path)
        png_path, legend_path = plot_run(result_path, out_dir, freq_mhz)
        print(f"{result_path.parent.name}: {png_path} + {legend_path}")


if __name__ == "__main__":
    main()
