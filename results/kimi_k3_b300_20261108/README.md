# Kimi-K3 / NVIDIA B300 team measurements

These are team measurement summaries supplied and confirmed by the project
maintainer on 2026-11-08. This directory contains two experiment groups from the
provided notes: 12 quantization/speculation cases and 10 PD/standalone run records.
The import date is not the experiment date.

| File | Contents |
| --- | --- |
| [quant_spec.csv](quant_spec.csv) | MXFP4/NVFP4, DSpark off/on, C1/C16/C64; random 8192/1024 |
| [pd_standalone.csv](pd_standalone.csv) | Two runs for each of five deployment profiles; random 8192/1024, C32, 64 requests |
| [provenance.json](provenance.json) | Ownership, metric definitions, recorded controls, missing environment fields, CSV hashes |
| [summary.json](summary.json) | Recomputed speculation ratios, PD resource-normalized comparisons and repeat variation |

In `quant_spec.csv`, throughput counts **input plus output tokens per GPU**;
TTFT and TPOT are **p50**, in milliseconds. The GPU count, request count and
number of repeats were not present in that group's source summary.

In `pd_standalone.csv`, throughput is explicitly split into output-only and
input-plus-output values. TTFT has separate **mean** and **median** columns;
TPOT is a **mean**. All latency columns are in milliseconds. Standalone uses
8 GPUs and PD uses 16 GPUs. `profile_settings` preserves the supplied settings
verbatim; the units of the `mamba` values were not specified.

Raw request logs, model/runtime revisions, full launch commands and semantic
quality evaluations were not included with these summaries. The analysis script
checks the transcribed records and recalculates comparisons without running a
GPU experiment.

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
```

See the [Chinese analysis report](../../reports/kimi_k3_b300_team_benchmark_20261108.md)
for the results and their comparison scopes.
