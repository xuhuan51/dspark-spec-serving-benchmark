<h1 align="center">DSpark Serving Benchmark</h1>

<p align="center">
  <strong>Kimi-K3 在 NVIDIA B300 上的投机解码性能实测</strong>
</p>

<p align="center">
  8× B300 &nbsp;·&nbsp; Kimi-K3 MXFP4 &nbsp;·&nbsp; SGLang &nbsp;·&nbsp; ReplaySSM
</p>

<p align="center">
  <a href="#性能对照">性能对照</a> &nbsp;·&nbsp;
  <a href="#实验复现">实验复现</a> &nbsp;·&nbsp;
  <a href="results/kimi_k3_b300_20261128/README.md">实验记录</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

---

在相同模型、节点与负载下，对比原生 DSpark 和常规自回归解码，验证不同客户端并发下的吞吐与延迟收益。

<table>
  <tr>
    <td align="center" width="33%"><h2>4.16×</h2>输出吞吐<br/><sub>并发 1</sub></td>
    <td align="center" width="33%"><h2>−82.2%</h2>TPOT P50<br/><sub>并发 1</sub></td>
    <td align="center" width="33%"><h2>+57.9%</h2>输出吞吐<br/><sub>并发 32</sub></td>
  </tr>
</table>

## 性能对照

![8×B300 上三种并发的整机输出吞吐与 TPOT P50 对照](assets/dspark-serving-overview.svg)

| 客户端并发 | 整机输出 token/s（关 → 开） | 吞吐倍率 | TPOT P50 降幅 | 草稿接受率 |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 45.44 → 188.90 | **4.16×** | 82.2% | 84.70% |
| 16 | 293.46 → 423.89 | **1.44×** | 19.3% | 84.94% |
| 32 | 321.50 → 507.73 | **1.58×** | 29.2% | 84.77% |

吞吐按 8 卡整机实际输出 token 计算；TPOT 为首 token 之后每个输出 token 的平均耗时；草稿接受率按成功请求的实际接受数与提议数之和计算。

**高并发下的性能权衡：** C32 的 TPOT P50 从 68.60 降至 48.56 ms，但端到端 P95 仍约为 95 秒（94.74 → 95.15 s）。DSpark 组 45 次调度采样中有 41 次存在等待请求。在相同静态显存比例（0.85）下，单卡 KDA 状态池从 280 降至 197 槽，目标模型 MLA KV 池从 637,888 降至 562,432 token。现有证据尚不足以确定尾延迟的具体成因。

[完整延迟及接受率数据](results/kimi_k3_b300_20261128/summary.json) · [延迟分布与调度曲线](assets/kimi-k3-b300-c32.png) · [显存分配与启动日志](results/kimi_k3_b300_20261128/deployment)

## 实验配置

| 项目 | 配置 |
| --- | --- |
| 硬件 | 单机 8× NVIDIA B300 |
| 模型 / 引擎 | Kimi-K3 MXFP4 · SGLang v0.5.22-cu130 |
| 并行方式 | TP8 / DCP1 · Prefill 与 Decode 共置 |
| 投机解码 | 原生 DSpark · 匹配的草稿模型 · 7 个草稿 token · 验证窗口 8 · ReplaySSM |
| 负载 | 8,192 输入 / 1,024 输出 token · 随机负载 · 种子 42 · 贪心采样 |
| 测量 | C1 / C16 / C32 · 每组预热 64 个请求后清空前缀缓存 · 每组实测 128 个请求 · 六组全部完成 |

**验证范围：** 2026-11-28 同一节点的一轮配对实验，通信预检发现 GPU 1 的 NVLink 为 inactive，两种模式沿用相同节点与 NCCL 配置。结果仅适用于本次负载及硬件条件；随机负载用于测量推理性能，不用于评估生成质量。

## 实验复现

无需 GPU 即可复算归档指标：

```bash
git clone https://github.com/xuhuan51/dspark-spec-serving-benchmark.git
cd dspark-spec-serving-benchmark
python3 benchmark/kimi_k3_b300/summarize_run.py results/kimi_k3_b300_20261128/runs
```

安装 Matplotlib 后重新生成详细分析图：

```bash
python3 assets/plot_b300_results.py
```

真机复跑需准备目标模型、草稿模型、固定版镜像与输入数据，参见[部署与复测步骤](reports/kimi_k3_b300_reference.md#复测步骤)。

## 实验资料

| 资料 | 内容 |
| --- | --- |
| [完整实验记录](results/kimi_k3_b300_20261128/README.md) | 完整结果、测量口径及通信预检 |
| [原始数据](results/kimi_k3_b300_20261128/runs) | 逐请求数据、GPU 采样与 Prometheus 指标 |
| [部署日志](results/kimi_k3_b300_20261128/deployment) | 启动配置、拓扑及服务日志 |
| [公开参考](results/kimi_k3_b300_20261108/README.md) | SGLang 公开数据采用输入＋输出 token/s/GPU 及模拟接受长度 4.5，不能直接与上文实测整机输出吞吐比较 |
