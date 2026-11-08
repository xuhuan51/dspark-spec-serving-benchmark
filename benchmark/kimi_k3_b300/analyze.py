#!/usr/bin/env python3
"""Validate and analyze the team's Kimi-K3/B300 summary records without a GPU."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "results" / "kimi_k3_b300_20261108"
QUANT_FIELDS = (
    "quantization", "spec", "profile", "concurrency", "input_tokens",
    "output_tokens", "ttft_p50_ms", "tpot_p50_ms", "total_tokens_per_s_per_gpu",
)
PD_FIELDS = (
    "deployment", "profile", "profile_settings", "round", "gpu_count",
    "concurrency", "requests", "successful_requests", "input_tokens_per_request",
    "output_tokens_per_request", "actual_input_tokens", "actual_output_tokens",
    "output_tokens_per_s", "total_tokens_per_s", "ttft_mean_ms",
    "ttft_median_ms", "tpot_mean_ms",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path, fields, integer_fields, float_fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(fields), f"{path.name}: unexpected columns")
        rows = list(reader)
    for number, row in enumerate(rows, start=2):
        require(None not in row and all(row.values()), f"{path.name}:{number}: empty/extra cells")
        for field in integer_fields:
            row[field] = int(row[field])
            require(row[field] > 0, f"{path.name}:{number}: invalid {field}")
        for field in float_fields:
            row[field] = float(row[field])
            require(math.isfinite(row[field]) and row[field] > 0,
                    f"{path.name}:{number}: invalid {field}")
    return rows


def analyze(data_dir):
    provenance = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    require(provenance["schema_version"] == 1, "Unsupported provenance schema")
    for name in ("quant_spec.csv", "pd_standalone.csv"):
        actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        require(actual == provenance["files"][name]["sha256"], f"{name}: SHA-256 mismatch")

    quant = read_rows(
        data_dir / "quant_spec.csv", QUANT_FIELDS,
        ("concurrency", "input_tokens", "output_tokens"),
        ("ttft_p50_ms", "tpot_p50_ms", "total_tokens_per_s_per_gpu"),
    )
    require(len(quant) == provenance["files"]["quant_spec.csv"]["rows"] == 12,
            "Expected 12 quantization/speculation records")
    quant_index = {}
    for row in quant:
        require(row["quantization"] in ("MXFP4", "NVFP4"), "Unknown quantization")
        require(row["spec"] in ("none", "dspark"), "Unknown speculative method")
        require((row["input_tokens"], row["output_tokens"]) == (8192, 1024),
                "Quantization workload changed")
        require((row["profile"], row["concurrency"]) in (
            ("low-latency", 1), ("low-latency", 16), ("high-throughput", 64)),
            "Unexpected profile/concurrency combination")
        key = (row["quantization"], row["profile"], row["concurrency"], row["spec"])
        require(key not in quant_index, "Duplicate quantization/speculation record")
        quant_index[key] = row

    quant_comparisons = []
    for quantization in ("MXFP4", "NVFP4"):
        for profile, concurrency in (("low-latency", 1), ("low-latency", 16),
                                     ("high-throughput", 64)):
            key = (quantization, profile, concurrency)
            baseline = quant_index[(*key, "none")]
            dspark = quant_index[(*key, "dspark")]
            ratio = dspark["total_tokens_per_s_per_gpu"] / baseline["total_tokens_per_s_per_gpu"]
            quant_comparisons.append({
                "quantization": quantization, "profile": profile, "concurrency": concurrency,
                "baseline": baseline, "dspark": dspark,
                "total_throughput_ratio": ratio,
                "total_throughput_change_pct": (ratio - 1) * 100,
                "tpot_p50_reduction_pct": (1 - dspark["tpot_p50_ms"] / baseline["tpot_p50_ms"]) * 100,
                "ttft_p50_change_pct": (dspark["ttft_p50_ms"] / baseline["ttft_p50_ms"] - 1) * 100,
            })

    pd_rows = read_rows(
        data_dir / "pd_standalone.csv", PD_FIELDS,
        ("round", "gpu_count", "concurrency", "requests", "successful_requests",
         "input_tokens_per_request", "output_tokens_per_request", "actual_input_tokens",
         "actual_output_tokens"),
        ("output_tokens_per_s", "total_tokens_per_s", "ttft_mean_ms",
         "ttft_median_ms", "tpot_mean_ms"),
    )
    require(len(pd_rows) == provenance["files"]["pd_standalone.csv"]["rows"] == 10,
            "Expected 10 PD/standalone run records")
    groups = {}
    for row in pd_rows:
        mode = row["deployment"]
        require(mode in ("pd", "standalone"), "Unknown deployment")
        require(row["gpu_count"] == (16 if mode == "pd" else 8), "GPU allocation changed")
        require((row["concurrency"], row["requests"], row["successful_requests"]) == (32, 64, 64),
                "PD/standalone workload or completion counts changed")
        require((row["input_tokens_per_request"], row["output_tokens_per_request"]) == (8192, 1024),
                "PD/standalone token lengths changed")
        require(row["actual_input_tokens"] == row["requests"] * row["input_tokens_per_request"],
                "Input token accounting mismatch")
        require(row["actual_output_tokens"] == row["requests"] * row["output_tokens_per_request"],
                "Output token accounting mismatch")
        # The source rounds total throughput to integer tokens/s.
        require(math.isclose(row["total_tokens_per_s"], row["output_tokens_per_s"] * 9,
                             rel_tol=0, abs_tol=1), "Total/output throughput accounting mismatch")
        groups.setdefault((mode, row["profile"]), []).append(row)

    expected_groups = {
        ("pd", "low-latency"), ("pd", "balanced"), ("pd", "high-throughput"),
        ("standalone", "low-latency"), ("standalone", "balanced"),
    }
    require(set(groups) == expected_groups, "Unexpected deployment/profile groups")
    repeats = []
    for (mode, profile), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["round"])
        require([row["round"] for row in rows] == [1, 2], "Missing or duplicate run")
        require(len({row["profile_settings"] for row in rows}) == 1, "Settings changed across repeats")
        repeats.append({
            "deployment": mode, "profile": profile,
            "round2_vs_round1_output_change_pct":
                (rows[1]["output_tokens_per_s"] / rows[0]["output_tokens_per_s"] - 1) * 100,
        })

    pd_comparisons = []
    for profile in ("low-latency", "balanced"):
        modes = {}
        for mode in ("standalone", "pd"):
            rows = groups[(mode, profile)]
            means = {field: statistics.mean(row[field] for row in rows) for field in (
                "output_tokens_per_s", "total_tokens_per_s", "ttft_mean_ms", "tpot_mean_ms")}
            means["gpu_count"] = rows[0]["gpu_count"]
            means["output_tokens_per_s_per_gpu"] = means["output_tokens_per_s"] / means["gpu_count"]
            modes[mode] = means
        baseline, candidate = modes["standalone"], modes["pd"]
        pd_comparisons.append({
            "profile": profile, "aggregation": "ratio of arithmetic means of two reported runs",
            "standalone": baseline, "pd": candidate,
            "output_throughput_ratio": candidate["output_tokens_per_s"] / baseline["output_tokens_per_s"],
            "per_gpu_output_throughput_ratio":
                candidate["output_tokens_per_s_per_gpu"] / baseline["output_tokens_per_s_per_gpu"],
            "tpot_mean_reduction_pct": (1 - candidate["tpot_mean_ms"] / baseline["tpot_mean_ms"]) * 100,
            "ttft_mean_change_pct": (candidate["ttft_mean_ms"] / baseline["ttft_mean_ms"] - 1) * 100,
        })
    return {
        "schema_version": 1, "model": "Kimi-K3", "hardware": "NVIDIA B300",
        "evidence_type": "team measurement summary; offline analysis",
        "record_counts": {"quant_spec": len(quant), "pd_standalone": len(pd_rows)},
        "quant_spec_comparisons": quant_comparisons,
        "pd_configuration_comparisons": pd_comparisons,
        "pd_repeat_changes": repeats,
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, help="Write recomputed JSON to this path")
    parser.add_argument("--check", action="store_true", help="Compare with committed summary.json")
    args = parser.parse_args()
    require(not (args.check and args.output), "Choose --check or --output")
    summary = rounded(analyze(args.data_dir))
    if args.check:
        saved = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
        require(summary == saved, "Committed summary differs from the recomputed results")
        print("PASS: file hashes, 22 records, token accounting, resource counts, and derived summary")
    elif args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
