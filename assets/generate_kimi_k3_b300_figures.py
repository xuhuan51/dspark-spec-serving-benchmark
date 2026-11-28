#!/usr/bin/env python3
"""Draw Kimi-K3/B300 figures from the validated measurement summaries."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL = "#32628a", "#2a9d8f"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#374151", "text.color": "#253445",
    "axes.titleweight": "bold", "savefig.facecolor": "white",
})


def quant_figure(summary, output):
    rows = summary["quant_spec_comparisons"]
    positions = np.arange(len(rows))
    labels = [f"{row['quantization']}\nC{row['concurrency']}" for row in rows]
    panels = (
        ("total_tokens_per_s_per_gpu", "Total throughput", "Input + output tokens/s/GPU"),
        ("tpot_p50_ms", "Time per output token", "TPOT p50 (ms)"),
        ("ttft_p50_ms", "Time to first token", "TTFT p50 (ms, log scale)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for panel, (field, title, unit) in enumerate(panels):
        ax = axes[panel]
        baseline = [row["baseline"][field] for row in rows]
        candidate = [row["dspark"][field] for row in rows]
        ax.bar(positions - .18, baseline, .34, label="DSpark off", color=BLUE)
        ax.bar(positions + .18, candidate, .34, label="DSpark on", color=TEAL)
        ax.set(title=title, ylabel=unit, xticks=positions, xticklabels=labels)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        if panel == 0:
            ax.set_ylim(0, max(baseline + candidate) * 1.25)
            for index, row in enumerate(rows):
                ax.text(index, max(baseline[index], candidate[index]) + 55,
                        f"{row['total_throughput_ratio']:.2f}x", ha="center", fontsize=10)
        elif panel == 2:
            ax.set_yscale("log")
            ax.set_ylim(250, 18000)
    fig.suptitle("Kimi-K3 on NVIDIA B300 | Quantization and DSpark", fontsize=17, weight="bold", y=.98)
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, ncol=2, loc="upper center", bbox_to_anchor=(.5, .92), frameon=False)
    fig.text(.5, .025,
             "Measurement summaries | random 8192 input / 1024 output | C1/C16: low-latency; C64: high-throughput\n"
             "Each pair shares the recorded quantization, profile and concurrency. GPU count and runtime revisions were not recorded.",
             ha="center", va="bottom", fontsize=10, color="#566475", linespacing=1.5)
    fig.tight_layout(rect=(0, .14, 1, .84))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def pd_figure(summary, data_dir, output):
    import csv
    with (data_dir / "pd_standalone.csv").open(newline="", encoding="utf-8") as stream:
        raw = [row for row in csv.DictReader(stream) if row["profile"] == "low-latency"]
    row = next(item for item in summary["pd_configuration_comparisons"] if item["profile"] == "low-latency")
    modes = ("standalone", "pd")
    panels = (
        ("output_tokens_per_s", "Total output throughput", "Output tokens/s", 1),
        ("output_tokens_per_s_per_gpu", "Output throughput per GPU", "Output tokens/s/GPU", 1),
        ("tpot_mean_ms", "Time per output token", "Mean TPOT (ms)", 2),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5))
    for ax, (field, title, unit, precision) in zip(axes, panels):
        values = [row[mode][field] for mode in modes]
        bars = ax.bar([0, 1], values, width=.5, color=[BLUE, TEAL])
        ax.set(title=title, ylabel=unit, xticks=[0, 1],
               xticklabels=["Standalone\n8 x B300", "1P1D\n16 x B300"])
        ax.set_ylim(0, max(values) * 1.25)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        for index, mode in enumerate(modes):
            runs = [item for item in raw if item["deployment"] == mode]
            samples = [float(item["output_tokens_per_s"]) / int(item["gpu_count"])
                       if field.endswith("per_gpu") else float(item[field]) for item in runs]
            ax.scatter([index - .035, index + .035], samples,
                       color="#243242", s=24, zorder=3)
            ax.text(index, max(samples + [values[index]]) + max(values) * .055,
                    f"{values[index]:,.{precision}f}", ha="center", fontsize=11)
    fig.suptitle("Kimi-K3 on B300 | Standalone and PD low-latency configurations",
                 fontsize=15, weight="bold", y=.98)
    fig.text(.5, .035,
             "Measurement summaries | random 8192/1024, C32, 64 requests, DSpark, cache flush\n"
             "Bars: arithmetic mean of two runs; dots: reported runs. GPU budgets and profile settings differ.",
             ha="center", va="bottom", fontsize=10, color="#566475", linespacing=1.5)
    fig.tight_layout(rect=(0, .16, 1, .88))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/kimi_k3_b300_20261108")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "benchmark/kimi_k3_b300/analyze.py"),
                    "--data-dir", str(args.data_dir), "--check"], check=True)
    summary = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quant_figure(summary, args.output_dir / "kimi_k3_b300_quant_spec.png")
    pd_figure(summary, args.data_dir, args.output_dir / "kimi_k3_b300_pd.png")
    print(f"Wrote two figures to {args.output_dir}")


if __name__ == "__main__":
    main()
