<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Speculative decoding for Kimi-K3 on NVIDIA B300</strong>
</p>

<p align="center">
  8× B300 &nbsp;·&nbsp; Kimi-K3 MXFP4 &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM
</p>

<p align="center">
  <a href="#benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="results/kimi_k3_b300_20261128/README.md">Experiment log</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

A real-hardware benchmark of native DSpark versus autoregressive decoding, using the same model, node and workload at three client concurrency levels.

<table>
  <tr>
    <td align="center" width="33%"><h2>4.16×</h2>Output throughput<br/><sub>Concurrency 1</sub></td>
    <td align="center" width="33%"><h2>−82.2%</h2>Median TPOT<br/><sub>Concurrency 1</sub></td>
    <td align="center" width="33%"><h2>+57.9%</h2>Output throughput<br/><sub>Concurrency 32</sub></td>
  </tr>
</table>

## Benchmark

![Paired output throughput and median TPOT at C1, C16 and C32 on 8 B300 GPUs](assets/dspark-serving-overview.svg)

| Client concurrency | Output tokens/s (off → DSpark) | Throughput speedup | Median TPOT reduction | Draft acceptance |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 45.44 → 188.90 | **4.16×** | 82.2% | 84.70% |
| 16 | 293.46 → 423.89 | **1.44×** | 19.3% | 84.94% |
| 32 | 321.50 → 507.73 | **1.58×** | 29.2% | 84.77% |

Throughput counts generated tokens across all eight GPUs; TPOT is time per output token after the first token. Draft acceptance is pooled across successful requests.

**High-concurrency trade-off.** At C32, median TPOT falls from 68.60 to 48.56 ms, but end-to-end P95 remains about 95 s (94.74 → 95.15 s). The DSpark run shows waiting requests in 41/45 scheduler snapshots. Under the same static memory fraction (0.85), KDA state capacity falls from 280 to 197 slots and target MLA KV capacity from 637,888 to 562,432 tokens per GPU. These observations do not establish a causal explanation for tail latency.

[Full latency and acceptance metrics](results/kimi_k3_b300_20261128/summary.json) · [Latency distribution and scheduler traces](assets/kimi-k3-b300-c32.png) · [Allocation and startup logs](results/kimi_k3_b300_20261128/deployment)

## Experimental setup

| Component | Configuration |
| --- | --- |
| Hardware | 1 node · 8× NVIDIA B300 |
| Target / engine | Kimi-K3 MXFP4 · SGLang v0.5.22-cu130 |
| Parallelism | TP8 / DCP1 · colocated prefill and decode |
| Speculation | Native DSpark · matching draft checkpoint · 7 proposed tokens · verification window 8 · ReplaySSM |
| Workload | 8,192 input / 1,024 output tokens · random workload · seed 42 · greedy sampling |
| Measurement | C1 / C16 / C32 · 64 warmup requests and prefix-cache flush per case · 128 measured requests per case · 6 completed cases |

**Scope:** One paired run on November 28, 2026. GPU 1 had inactive NVLink during the communication preflight; both modes used the same node and NCCL configuration. Results are workload- and hardware-specific, not a general speedup guarantee. The random workload measures serving performance, not generation quality.

## Reproduce

Recompute the archived metrics without GPUs:

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/summarize_run.py results/kimi_k3_b300_20261128/runs
```

Regenerate the detailed figures (requires Matplotlib):

```bash
python3 assets/plot_b300_results.py
```

For a fresh GPU run, prepare the target and draft checkpoints, pinned image and input dataset, then follow the [deployment and reproduction guide](reports/kimi_k3_b300_reference.md#复测步骤).

## Artifacts

| Resource | Contents |
| --- | --- |
| [Experiment record](results/kimi_k3_b300_20261128/README.md) | Full results, measurement methodology and communication preflight |
| [Raw runs](results/kimi_k3_b300_20261128/runs) | Per-request data, GPU samples and Prometheus metrics |
| [Deployment evidence](results/kimi_k3_b300_20261128/deployment) | Launch configuration, topology and startup logs |
| [Public reference](results/kimi_k3_b300_20261108/README.md) | SGLang reference using input + output tokens/s/GPU and simulated acceptance length 4.5; not directly comparable with the measured output-only throughput above |
