"""Summarize archived Kimi-K3 runs without importing SGLang."""
import argparse
import gzip
import json
from pathlib import Path
import sys

METRICS = (
    "completed",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "output_throughput",
    "total_throughput",
    "median_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "median_tpot_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "median_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "median_e2e_latency_ms",
    "p95_e2e_latency_ms",
    "p99_e2e_latency_ms",
    "accept_length",
    "spec_accepted_drafts",
    "spec_proposed_drafts",
    "spec_accept_rate_pooled",
    "spec_request_coverage",
)


def read_result(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one benchmark result")
    return rows[0]


def summarize(directory):
    summaries = []
    for case in sorted(directory.glob("*/*")):
        if not (case / "complete").is_file():
            continue
        outputs = sorted((*case.glob("c*.jsonl"), *case.glob("c*.jsonl.gz")))
        if not outputs:
            raise ValueError(f"{case}: completed case has no result")
        for path in outputs:
            row = read_result(path)
            completed = row["completed"]
            details = row.get("request_e2e_s", [])
            if len([value for value in details if value is not None]) != completed:
                raise ValueError(f"{path}: incomplete per-request latency data")
            if case.name.endswith(("-dspark", "-dflash2")):
                if row.get("spec_request_coverage") != completed:
                    raise ValueError(f"{path}: incomplete speculative acceptance data")
            summaries.append({
                "run_id": case.parent.name,
                "case": case.name,
                "concurrency": int(path.name.split(".")[0][1:]),
                "source": str(path.relative_to(directory)),
                **{metric: row.get(metric) for metric in METRICS},
            })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing RUN_ID/case subdirectories")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
