# Kimi-K3 / B300 public reference

This directory contains the public SGLang MXFP4 rows for the single-node B300 DSpark on/off comparison.

| File | Contents |
| --- | --- |
| [quant_spec.csv](quant_spec.csv) | Six public rows at concurrency 1, 16, and 64 |
| [provenance.json](provenance.json) | Published runtime, workload, acceptance setting, and CSV digest |
| [summary.json](summary.json) | Throughput and latency ratios recomputed from the CSV |

Throughput is **input plus output tokens/s/GPU**. TTFT and TPOT are **p50 in milliseconds**. SGLang fixed the DSpark acceptance length at **4.5** for these runs. The project's own B300 benchmark is pending.

[SGLang data](https://github.com/sgl-project/sglang/blob/main/docs/src/snippets/configs/moonshotai/kimi-k3-benchmarks.jsx#L454-L557) · [Benchmark conditions](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx#L208-L212)
