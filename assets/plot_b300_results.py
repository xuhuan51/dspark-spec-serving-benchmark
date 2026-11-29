"""Regenerate the README figures from the archived 8×B300 benchmark."""
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


ASSETS = Path(__file__).resolve().parent
ARCHIVE = ASSETS.parent / "results" / "kimi_k3_b300_20261128"
MODES = ("nospec", "dspark")
CONCURRENCY = (1, 16, 32)
LABELS = {"nospec": "Speculation off", "dspark": "Native DSpark"}
COLORS = {"nospec": "#536677", "dspark": "#087b73"}
RUNNING = "#087b73"
WAITING = "#b65e20"
INK = "#14292f"
MUTED = "#50646c"
GRID = "#e1e8e9"
CONNECTOR = "#a8b9bf"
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


def style_axis(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def save_figure(fig, name):
    fig.savefig(ASSETS / name, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_comparison(paired):
    fig = plt.figure(figsize=(12, 4.55))
    grid = fig.add_gridspec(
        1, 4, width_ratios=(0.51, 1, 1, 1), left=0.052, right=0.964,
        bottom=0.21, top=0.61, wspace=0.16,
    )
    fig.text(0.052, 0.91, "Kimi-K3 on 8× NVIDIA B300", fontsize=23, weight="bold")
    fig.text(0.052, 0.84,
             "MXFP4  /  TP8  /  8,192 input + 1,024 output tokens",
             fontsize=11, color=MUTED)
    fig.add_artist(Line2D([0.052, 0.964], [0.78, 0.78], color=GRID, linewidth=0.8))

    labels_axis = fig.add_subplot(grid[0])
    labels_axis.set_axis_off()
    labels_axis.set_ylim(-0.43, 2.45)
    labels_axis.text(0, 1.16, "Concurrency", transform=labels_axis.transAxes, weight="bold")
    for lane, c in zip((2, 1, 0), CONCURRENCY):
        ratio = paired["dspark", c]["output_throughput"] / paired["nospec", c]["output_throughput"]
        labels_axis.text(0, lane + 0.045, f"C{c}", fontsize=13, weight="bold", va="center")
        labels_axis.text(0, lane - 0.255, f"{ratio:.2f}× throughput", fontsize=9, color=COLORS["dspark"])

    metrics = (
        ("output_throughput", "Output throughput", "tokens/s · whole node", 1),
        ("median_tpot_ms", "TPOT P50", "ms · lower is better", 1),
        ("p95_e2e_latency_ms", "End-to-end P95", "s · lower is better", 1_000),
    )
    for column, (metric, title, units, divisor) in enumerate(metrics, start=1):
        ax = fig.add_subplot(grid[column])
        style_axis(ax, grid_axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.set(ylim=(-0.43, 2.45), yticks=[])
        ax.text(0, 1.16, title, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.text(0, 1.055, units, transform=ax.transAxes, fontsize=9, color=MUTED)
        upper = max(paired[mode, c][metric] / divisor for mode in MODES for c in CONCURRENCY) * 1.17
        ax.set_xlim(0, upper)
        for lane, c in zip((2, 1, 0), CONCURRENCY):
            baseline, dspark = [paired[mode, c][metric] / divisor for mode in MODES]
            points = ((baseline, lane - 0.04), (dspark, lane + 0.04))
            ax.plot(*zip(*points), linewidth=2.2, color=CONNECTOR, solid_capstyle="round", zorder=1)
            for (value, y), mode in zip(points, MODES):
                ax.scatter(value, y, s=38, zorder=2, edgecolors=COLORS[mode], linewidth=1.4,
                           facecolors="white" if mode == "nospec" else COLORS[mode])
                ax.text(value, lane + (0.14 if mode == "dspark" else -0.16), f"{value:.2f}",
                        ha="left" if value < upper * 0.11 else "center",
                        va="bottom" if mode == "dspark" else "top",
                        fontsize=9.5, color=COLORS[mode], weight="bold" if mode == "dspark" else "normal")

    handles = [
        Line2D([], [], linestyle="none", marker="o", markeredgewidth=1.4,
               markeredgecolor=COLORS[mode],
               markerfacecolor="white" if mode == "nospec" else COLORS[mode], label=LABELS[mode])
        for mode in MODES
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.045, 0.04),
               ncols=2, frameon=False, fontsize=10)
    fig.text(0.963, 0.081, "128 timed requests per case  ·  2026-11-28",
             ha="right", color=MUTED, fontsize=9)
    save_figure(fig, "kimi-k3-b300-dspark.png")


def draw_c32(paired):
    fig = plt.figure(figsize=(12, 6))
    grid = fig.add_gridspec(
        2, 2, width_ratios=(0.94, 1.06), left=0.075, right=0.965,
        bottom=0.16, top=0.63, wspace=0.32, hspace=0.48,
    )
    latency = fig.add_subplot(grid[:, 0])
    baseline_queue = fig.add_subplot(grid[0, 1])
    queue_axes = [baseline_queue, fig.add_subplot(grid[1, 1], sharex=baseline_queue)]

    fig.text(0.052, 0.927, "C32  /  End-to-end latency and scheduling", fontsize=22, weight="bold")
    fig.text(0.052, 0.866, "Kimi-K3 MXFP4  ·  8× B300  ·  128 timed requests per mode",
             fontsize=10, color=MUTED)
    for x, metric, label in [(0.052, "median_e2e_latency_ms", "END-TO-END P50"),
                              (0.322, "p95_e2e_latency_ms", "END-TO-END P95")]:
        before, after = [paired[mode, 32][metric] / 1_000 for mode in MODES]
        fig.text(x, 0.79, label, color=MUTED, fontsize=8, weight="bold")
        fig.text(x, 0.727, f"{before:.2f} → {after:.2f} s", fontsize=17, weight="bold")
    fig.add_artist(Line2D([0.052, 0.965], [0.69, 0.69], color=GRID, linewidth=0.8))

    style_axis(latency)
    latency.set_title("Request latency distribution", loc="left", fontweight="bold", pad=10)
    latency.set_xlabel("End-to-end latency (s)")
    latency.set_ylabel("Cumulative requests")
    latency.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    latency.set(ylim=(0, 1.01), yticks=(0, 0.25, 0.50, 0.75, 1))
    latency.axhline(0.95, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
    latency.text(0.012, 0.95, "95%", transform=latency.get_yaxis_transform(),
                 va="top", fontsize=8, color=MUTED)

    for ax, mode in zip(queue_axes, MODES):
        row = paired[mode, 32]
        inputs = ARCHIVE / "runs" / row["source"]
        with gzip.open(inputs, "rt", encoding="utf-8") as handle:
            values = sorted(json.load(handle)["request_e2e_s"])
        if len(values) != row["completed"]:
            raise ValueError(f"Unexpected request count: {inputs}")
        latency.step([0, *values], [0, *(n / len(values) for n in range(1, len(values) + 1))],
                     where="post", color=COLORS[mode], linewidth=2,
                     label=LABELS[mode])

        server = ARCHIVE / "deployment" / ("dspark" if mode == "dspark" else "") / "server.log.gz"
        elapsed, running, waiting = queue_samples(inputs.parent, server)
        style_axis(ax)
        ax.set_title(LABELS[mode], loc="left", fontweight="bold", fontsize=11, pad=6)
        queued = sum(count > 0 for count in waiting)
        ax.set_title(f"{queued}/{len(waiting)} snapshots with a queue", loc="right",
                     fontsize=8.5, color=MUTED, pad=6)
        ax.fill_between(elapsed, running, color=RUNNING, alpha=0.12, step="post")
        ax.step(elapsed, running, color=RUNNING, where="post", linewidth=1.4, label="Running")
        ax.step(elapsed, waiting, color=WAITING, where="post", linewidth=1.4, label="Waiting")
        ax.set(ylim=(0, 34), yticks=(0, 16, 32), ylabel="Requests")

    latency.set_xlim(left=0)
    latency.legend(loc="lower right", frameon=False, fontsize=9)
    queue_axes[1].set_xlim(left=0)
    queue_axes[0].tick_params(labelbottom=False)
    queue_axes[1].set_xlabel("Elapsed time since cache flush (s)")
    handles, labels = queue_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.975, 0.73),
               ncols=2, frameon=False, fontsize=9)
    fig.text(0.052, 0.052, "Timing compares speculation off → native DSpark. Queue counts are TP rank 0 snapshots.",
             color=MUTED, fontsize=9)
    save_figure(fig, "kimi-k3-b300-c32.png")


def main():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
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
