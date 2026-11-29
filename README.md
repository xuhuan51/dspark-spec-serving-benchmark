# Kimi-K3 on B300 · DSpark Serving Benchmark

**English** · [简体中文](README.zh-CN.md)

This benchmark measures the effect of native DSpark on Kimi-K3 MXFP4 serving with SGLang on a single **8× NVIDIA B300** node. The archived run compares autoregressive decoding and DSpark at client concurrency **1, 16, and 32**, with six completed cases and 128 measured requests per case.

[Benchmark record](results/kimi_k3_b300_20261128/README.md) · [Deployment and reproduction](reports/kimi_k3_b300_reference.md#复测步骤) · [Per-request data and metrics](results/kimi_k3_b300_20261128/runs)

## Paired benchmark

![Whole-node output throughput and median time per output token with speculation off and with DSpark at concurrency 1, 16, and 32](assets/kimi-k3-b300-dspark.png)

| Client concurrency | Whole-node output tokens/s | Throughput gain | TTFT P95 (s) | TPOT P50 (ms) | End-to-end P95 (s) | Draft acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 45.44 → 188.90 | **4.16×** | 1.37 → 1.39 | 20.69 → 3.69 | 22.55 → 6.72 | 84.70% |
| 16 | 293.46 → 423.89 | **+44.4%** | 20.66 → 15.95 | 40.71 → 32.84 | 56.17 → 53.63 | 84.94% |
| 32 | 321.50 → 507.73 | **+57.9%** | 39.81 → 36.49 | 68.60 → 48.56 | 94.74 → 95.15 | 84.77% |

Arrows read from speculation off to DSpark. Throughput counts generated tokens across the node. TTFT measures time to the first token. TPOT measures the average time per output token after the first. The draft acceptance column pools accepted and proposed drafts across successful requests. [Full latency percentiles and acceptance counts](results/kimi_k3_b300_20261128/summary.json)

## Throughput, tail latency, and memory

With DSpark enabled, increasing client concurrency from 16 to 32 raised output throughput by **19.8%**, from **423.89 to 507.73 tokens/s**. End-to-end P95 rose from **53.63 to 95.15 s**. At C32, DSpark reduced median TPOT from 68.60 to 48.56 ms while the end-to-end P95 stayed around 95 s.

![C32 end-to-end latency distribution from individual requests and time series of running and waiting requests for each decoding mode](assets/kimi-k3-b300-c32.png)

At C32 with DSpark, the server reported waiting requests in **41 of 45** snapshots and peaked at **31 running requests**. The two cache pools below were allocated at startup under the same static memory fraction of **0.85** and the same scheduler limit of **32 running requests**.

| Per-GPU resource | Speculation off | Native DSpark |
| --- | ---: | ---: |
| KDA state pool capacity | 280 slots | 197 slots |
| Target MLA KV pool capacity | 637,888 tokens | 562,432 tokens |
| C32 peak GPU memory used (sampled) | 242.2 GiB | 244.4 GiB |

Queue counts come from service snapshots. The state and KV figures come from the engine's allocation logs. [Baseline deployment evidence](results/kimi_k3_b300_20261128/deployment) · [DSpark deployment evidence](results/kimi_k3_b300_20261128/deployment/dspark)

## Experimental setup

| Setting | Value |
| --- | --- |
| Hardware and parallelism | 1 node, 8× NVIDIA B300, TP8, DCP1, unified prefill and decode |
| Model and runtime | Kimi-K3 MXFP4, SGLang v0.5.22-cu130 |
| DSpark configuration | Matching Kimi-K3 draft checkpoint, 7 proposed tokens, verification window of 8, ReplaySSM enabled |
| Fixed workload | 8,192 input / 1,024 output tokens, random workload, seed 42, greedy sampling |
| Timing procedure | 64 warmup requests per case, prefix cache flush, then 128 measured requests |
| Archived signals | Request latency and acceptance counters, Prometheus snapshots, GPU samples, launch arguments, topology and startup logs |

The scope is one paired run on the archived node. The communication preflight recorded inactive NVLink on GPU 1. Both modes used the same node and NCCL configuration. [Exact launch arguments and communication checks](results/kimi_k3_b300_20261128/README.md)

## Reproduce and inspect

1. To recompute the archived run summaries, run the command below from the repository root. It reads the completed cases and checks per-request latency and speculative counter coverage.

   ~~~bash
   python3 benchmark/kimi_k3_b300/summarize_run.py results/kimi_k3_b300_20261128/runs
   ~~~

2. With Matplotlib installed, regenerate both figures from the archived summary, per-request output, and scheduling metrics.

   ~~~bash
   python3 assets/plot_b300_results.py
   ~~~

3. For a fresh GPU run, prepare the local target and draft checkpoints, the pinned SGLang image, and the input dataset. Use the smoke test before running the C1/C16 baseline and the C32 workload. [GPU reproduction instructions](reports/kimi_k3_b300_reference.md#复测步骤)

The archived public SGLang reference reports **input plus output tokens/s per GPU** with a simulated DSpark acceptance length of **4.5**. This project's paired figures use **whole-node output tokens/s** and measured draft acceptance. Run the offline public-reference check with `python3 benchmark/kimi_k3_b300/analyze.py --check`. [Public reference and provenance](results/kimi_k3_b300_20261108/README.md)
