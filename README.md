# Kimi-K3 Speculative Decoding on B300

**English** · [简体中文](README.zh-CN.md)

This project evaluates native DSpark serving for **Kimi-K3 MXFP4 on a single 8×NVIDIA B300 node** with SGLang. The first paired run measured speculative decoding off and on under the same model, GPU budget, and workload at concurrency 1, 16, and 32.

**Status** — The run scripts, log collection, and public reference data are ready. The project's own GPU benchmark is pending.

## Reproduction

| Stage | Workload | Comparison |
| --- | --- | --- |
| Fixed-length baseline | 8,192 input / 1,024 output tokens at concurrency 1 and 16 | Speculation off vs. native DSpark |
| High-concurrency follow-up | Same 8,192 / 1,024 workload at concurrency 32 | Check how throughput and TPOT gains change under load |
| Multi-turn replay | The same recorded conversation turns in both runs | Measured acceptance length, output throughput, and latency |

Record the SGLang and model revisions, GPU topology, launch arguments, and the effective running-request limit. Measure output tokens/s, TTFT, and TPOT in both modes. For DSpark, also record accepted tokens per verification step. Keep the synthetic and multi-turn runs in separate result sets.

[Launch and benchmark procedure](reports/kimi_k3_b300_reference.md#复测步骤) · [Reference data](results/kimi_k3_b300_20261108/README.md)

[Paired B300 results, per-request metrics, and communication diagnostics](results/kimi_k3_b300_20261128/README.md)

## Public baseline

SGLang's published 8×B300 data uses SGLang v0.5.18 at `71de97b2` and fixes the DSpark acceptance length at **4.5**. The public throughput column counts **input + output tokens/s/GPU**. The planned run measures acceptance on the submitted prompts and reports output throughput separately. [SGLang benchmark conditions](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx#L208-L212)

The offline check recomputes the public table's ratios using only the Python standard library.

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
```
