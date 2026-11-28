#!/usr/bin/env python3
"""Recompute the published Kimi-K3/B300 MXFP4 comparison without a GPU."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "results" / "kimi_k3_b300_20261108"
QUANT_FIELDS = (
    "quantization", "spec", "profile", "concurrency", "input_tokens",
    "output_tokens", "ttft_p50_ms", "tpot_p50_ms", "total_tokens_per_s_per_gpu",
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
    require(provenance["schema_version"] == 2, "Unsupported provenance schema")
    source = provenance["files"]["quant_spec.csv"]
    actual = hashlib.sha256((data_dir / "quant_spec.csv").read_bytes()).hexdigest()
    require(actual == source["sha256"], "quant_spec.csv: SHA-256 mismatch")

    quant = read_rows(
        data_dir / "quant_spec.csv", QUANT_FIELDS,
        ("concurrency", "input_tokens", "output_tokens"),
        ("ttft_p50_ms", "tpot_p50_ms", "total_tokens_per_s_per_gpu"),
    )
    require(len(quant) == source["rows"] == 6, "Expected six public records")
    profiles = {1: "low-latency", 16: "low-latency", 64: "balanced"}
    workload = provenance["workload"]
    expected_lengths = (workload["input_tokens"], workload["output_tokens"])
    quant_index = {}
    for row in quant:
        concurrency = row["concurrency"]
        spec = row["spec"]
        require(row["quantization"] == "MXFP4", "Expected MXFP4")
        require(spec in ("none", "dspark"), "Unknown speculative method")
        require((row["input_tokens"], row["output_tokens"]) == expected_lengths,
                "Unexpected workload")
        require(profiles.get(concurrency) == row["profile"], "Unexpected concurrency or profile")
        key = (concurrency, spec)
        require(key not in quant_index, "Duplicate public result")
        quant_index[key] = row

    comparisons = []
    for concurrency, profile in profiles.items():
        baseline = quant_index[(concurrency, "none")]
        dspark = quant_index[(concurrency, "dspark")]
        ratio = dspark["total_tokens_per_s_per_gpu"] / baseline["total_tokens_per_s_per_gpu"]
        comparisons.append({
            "quantization": "MXFP4",
            "profile": profile,
            "concurrency": concurrency,
            "baseline": baseline,
            "dspark": dspark,
            "total_throughput_ratio": ratio,
            "total_throughput_change_pct": (ratio - 1) * 100,
            "tpot_p50_reduction_pct": (1 - dspark["tpot_p50_ms"] / baseline["tpot_p50_ms"]) * 100,
            "ttft_p50_change_pct": (dspark["ttft_p50_ms"] / baseline["ttft_p50_ms"] - 1) * 100,
        })

    return {
        "schema_version": 2,
        "model": provenance["model"],
        "hardware": provenance["hardware"],
        "evidence_type": "public SGLang benchmark with simulated acceptance",
        "record_counts": {"quant_spec": len(quant)},
        "quant_spec_comparisons": comparisons,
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
        print("PASS: CSV hash, six public records, and derived summary")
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
