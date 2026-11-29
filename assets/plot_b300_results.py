"""Regenerate the README figures from the archived 8×B300 benchmark."""
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ASSETS = Path(__file__).resolve().parent
ARCHIVE = ASSETS.parent / "results" / "kimi_k3_b300_20261128"
MODES = ("nospec", "dspark")
CONCURRENCY = (1, 16, 32)
LABELS = {"nospec": "Speculation off", "dspark": "Native DSpark"}
COLORS = {"nospec": "#62748d", "dspark": "#225fd2"}
RUNNING = "#225fd2"
WAITING = "#b45c12"
INK = "#18263b"
MUTED = "#4f5f73"
GRID = "#e4eaf2"
FLUSH = re.compile(r'^\[([^]]+)\].*"POST /flush_cache\S* HTTP/1\.1" 200 OK')
QUEUE = re.compile(r'^sglang:(num_running_reqs|num_queue_reqs)\{[^}]*tp_rank="0"[^}]*\} ([\d.]+)$')


def paired_results():
    with (ARCHIVE / "summary.json").open(encoding="utf-8") as handle:
        rows = json.load(handle)
    paired = {}
    for row in rows:
        if row["case"].startswith("baseline"):
            pair = (row["case"].rsplit("-", 1)[-1], row["concurrency"])
            if pair in paired or row["completed"] != 128:
                raise ValueError(f"Unexpected completed workload: {row['source']}")
            paired[pair] = row
    return paired


def timestamp(line):
    return datetime.fromisoformat(line.removeprefix("# UTC ").strip().replace("Z", "+00:00"))


def snapshot_time(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return next(timestamp(line) for line in handle if line.startswith("# UTC "))


def measurement_window(case, server_log):
    before = snapshot_time(case / "c32-metrics-before.prom.gz")
    after = snapshot_time(case / "c32-metrics-after.prom.gz")
    starts = []
    with gzip.open(server_log, "rt", encoding="utf-8") as handle:
        for line in handle:
            if match := FLUSH.match(line):
                when = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc)
                if before <= when <= after:
                    starts.append(when)
    if len(starts) != 1:
        raise ValueError(f"Expected one successful pre-measurement cache flush in {case}")
    return starts[0], after


def queue_samples(case, server_log):
    start, end = measurement_window(case, server_log)
    snapshots = {}
    when = None
    with gzip.open(case / "metrics.prom.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# UTC "):
                when = timestamp(line)
            elif when is not None and start <= when <= end and (match := QUEUE.match(line)):
                elapsed = (when - start).total_seconds()
                snapshots.setdefault(elapsed, {})[match[1]] = int(float(match[2]))

    points = sorted(snapshots.items())
    if not points or any(len(values) != 2 for _, values in points):
        raise ValueError(f"Incomplete running/waiting snapshot in {case}")
    return (
        [elapsed for elapsed, _ in points],
        [values["num_running_reqs"] for _, values in points],
        [values["num_queue_reqs"] for _, values in points],
    )


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6, colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def save_figure(fig, name):
    fig.savefig(ASSETS / name, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_comparison(paired):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.17, top=0.73, wspace=0.24)
    fig.text(0.06, 0.93, "Kimi-K3 on 8× NVIDIA B300", fontsize=22, weight="bold")
    fig.text(0.06, 0.86, "MXFP4  /  TP8  /  8,192 input + 1,024 output tokens  /  128 requests per case",
             color=MUTED, fontsize=10)
    axes_info = (
        ("output_throughput", "Whole-node output throughput", "Output tokens/s"),
        ("median_tpot_ms", "Median time per output token", "Milliseconds"),
    )
    for ax, (metric, title, unit) in zip(axes, axes_info):
        style_axis(ax)
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_ylabel(unit)
        for mode, offset in zip(MODES, (-0.18, 0.18)):
            values = [paired[mode, c][metric] for c in CONCURRENCY]
            bars = ax.bar(
                [n + offset for n in range(len(CONCURRENCY))],
                values, width=0.31, color=COLORS[mode], label=LABELS[mode],
            )
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color=INK)
        ax.set_ylim(0, max(paired[mode, c][metric] for mode in MODES for c in CONCURRENCY) * 1.19)
        ax.set_xticks(range(len(CONCURRENCY)), [f"C{c}" for c in CONCURRENCY])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.027),
               ncols=2, frameon=False, fontsize=10)
    save_figure(fig, "kimi-k3-b300-dspark.png")


def draw_c32(paired):
    fig = plt.figure(figsize=(12, 5.9))
    grid = fig.add_gridspec(2, 2, width_ratios=(0.88, 1.12), left=0.072, right=0.97,
                           bottom=0.14, top=0.75, wspace=0.32, hspace=0.51)
    latency = fig.add_subplot(grid[:, 0])
    queue_axes = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    queue_axes[1].sharex(queue_axes[0])
    fig.text(0.06, 0.94, "Concurrency 32  |  Tail latency and scheduling", fontsize=20, weight="bold")
    fig.text(0.06, 0.885, "Per-request completion times and server-side queue snapshots",
             color=MUTED, fontsize=10)
    style_axis(latency)
    latency.set_title("End-to-end latency distribution", loc="left", fontweight="bold", pad=12)
    latency.set_xlabel("End-to-end latency (s)")
    latency.set_ylabel("Requests completed by this latency")
    latency.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    latency.set_ylim(0, 1.02)
    latency.axhline(0.95, color=MUTED, linewidth=0.9, linestyle="--")
    for ax, mode in zip(queue_axes, MODES):
        row = paired[mode, 32]
        inputs = ARCHIVE / "runs" / row["source"]
        with gzip.open(inputs, "rt", encoding="utf-8") as handle:
            values = sorted(json.load(handle)["request_e2e_s"])
        if len(values) != row["completed"]:
            raise ValueError(f"Unexpected request count: {inputs}")
        p95 = row["p95_e2e_latency_ms"] / 1_000
        latency.step([values[0], *values], [0, *(i / len(values) for i in range(1, len(values) + 1))],
                     where="post", color=COLORS[mode], linewidth=2,
                     label=f"{LABELS[mode]} · P95 {p95:.2f} s")

        server = ARCHIVE / "deployment" / ("dspark" if mode == "dspark" else "") / "server.log.gz"
        elapsed, running, waiting = queue_samples(inputs.parent, server)
        style_axis(ax)
        ax.set_title(LABELS[mode], loc="left", fontweight="bold", fontsize=11, pad=8)
        queued = sum(count > 0 for count in waiting)
        ax.set_title(f"{queued}/{len(waiting)} samples had waiting requests", loc="right",
                     fontsize=8, color=MUTED, pad=8)
        ax.plot(elapsed, running, color=RUNNING, linewidth=1.45, marker=".", markersize=3, label="Running")
        ax.plot(elapsed, waiting, color=WAITING, linewidth=1.45, marker=".", markersize=3, label="Waiting")
        ax.set(ylim=(0, 34), yticks=(0, 16, 32), ylabel="Requests")

    latency.set_xlim(left=0)
    latency.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8)
    queue_axes[1].set_xlim(left=0)
    queue_axes[0].tick_params(labelbottom=False)
    queue_axes[1].set_xlabel("Seconds since pre-measurement cache flush")
    handles, labels = queue_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.972, 0.888),
               ncols=2, frameon=False, fontsize=9)
    fig.text(0.07, 0.045, "Each mode: 128 timed requests. Queue counts use TP rank 0 snapshots.", color=MUTED, fontsize=9)
    save_figure(fig, "kimi-k3-b300-c32.png")


def main():
    plt.rcParams.update({
        "figure.facecolor": "#f5f7fb",
        "axes.facecolor": "#f5f7fb",
        "text.color": INK,
        "axes.titlecolor": INK,
        "font.family": "DejaVu Sans",
        "font.size": 10,
    })
    paired = paired_results()
    draw_comparison(paired)
    draw_c32(paired)


if __name__ == "__main__":
    main()
