# Kimi-K3 / B300 团队推理性能评测

本文整理团队在 NVIDIA B300 上的 Kimi-K3 / SGLang 测试记录。数据归属由项目维护者于
2026-11-08 确认为团队实测；本次更新完成汇总转录、指标归一、离线复核和图表生成。
2026-11-08 是整理日期，材料没有记录各组实验的执行日期。

本次纳入两组数据：[量化与 DSpark 对照](../results/kimi_k3_b300_20261108/quant_spec.csv)
12 条记录，以及 [PD / 单机部署对照](../results/kimi_k3_b300_20261108/pd_standalone.csv)
10 条逐轮汇总。原始笔记中的其他测试组未混入本次对比。

## 1. 指标定义与实验条件

| 条件 | 量化 / DSpark 对照 | PD / 单机对照 |
| --- | --- | --- |
| 模型 / 框架 / 硬件 | Kimi-K3 / SGLang / B300 | Kimi-K3 / SGLang / B300 |
| 负载 | random，8192 输入 / 1024 输出 | random，8192 输入 / 1024 输出 |
| 并发 | 1、16、64 | 32 |
| 请求数 | 汇总未记录 | 每轮 64，请求全部成功 |
| 量化 | MXFP4、NVFP4 | 汇总未记录 |
| 投机解码 | none、DSpark | DSpark |
| 缓存 | 汇总未记录 | flush-cache |
| 吞吐 | 输入 + 输出 token/s/GPU | 生成 token/s、输入 + 输出 token/s；另计算每卡生成吞吐 |
| 延迟统计 | TTFT / TPOT 均为 p50 | TTFT 同时记录均值与中位数，TPOT 为均值 |
| 卡数 | 汇总未记录，不据此推算整机吞吐 | 单机 8×B300；1P1D 合计 16×B300，Mooncake/EFA |
| 轮数 | 汇总未记录 | 每配置两轮，未记录随机配对或一致随机种子 |

两组数据分别分析。第一组并发 1 / 16 使用 low-latency，64 使用 high-throughput；
不同策略之间的数值变化不能单独归因为并发。完整定义及记录中的缺项见
[provenance.json](../results/kimi_k3_b300_20261108/provenance.json)。

## 2. 量化与 DSpark 对照

下表在同一量化、记录策略和并发下，对比 DSpark 开关。吞吐比为开启 / 关闭；TPOT
降幅为 `1 - 开启值 / 关闭值`；TTFT 变化为 `开启值 / 关闭值 - 1`。

| 量化 | 并发 / 策略 | 总 token/s/GPU：关闭 → 开启 | 吞吐比 | TPOT p50 降幅 | TTFT p50 变化 |
| --- | --- | --- | ---: | ---: | ---: |
| MXFP4 | 1 / low-latency | 127 → 351 | 2.764× | 66.6% | +2.9% |
| MXFP4 | 16 / low-latency | 785 → 1,319 | 1.680× | 49.3% | +11.4% |
| MXFP4 | 64 / high-throughput | 1,395 → 1,987 | 1.424× | 39.1% | +3.5% |
| NVFP4 | 1 / low-latency | 107 → 313 | 2.925× | 68.0% | +3.0% |
| NVFP4 | 16 / low-latency | 742 → 1,345 | 1.813× | 53.3% | +11.2% |
| NVFP4 | 64 / high-throughput | 1,373 → 1,946 | 1.417× | 46.6% | +5.4% |

![Kimi-K3 B300 量化与 DSpark 的吞吐、TPOT、TTFT 对照](../assets/kimi_k3_b300_quant_spec.png)

记录中的六组对照均呈现更高吞吐、更低 TPOT，同时 TTFT 上升。以 MXFP4、并发 16
为例，TPOT p50 为 19.47 → 9.88 ms，TTFT p50 为 3,539 → 3,942 ms。服务配置选择
需要同时考虑首 token 约束与持续生成速度，不能只依据吞吐比。

这些比值来自团队汇总表中的配置对照；材料未附完整启动参数、模型 / 草稿 revision
或重复测量分布，不能把差值进一步归因为某个个人源码改动或单一执行阶段。

## 3. 单机与 PD 分离

每轮实际输入为 524,288 token、输出为 65,536 token，64 / 64 请求成功。吞吐存在
四舍五入：总 token/s 约为生成 token/s 的 9 倍。分析脚本允许总吞吐绝对误差 1 token/s。

### 低延迟配置

| 指标 | 单机 8×B300，r1 / r2 | 1P1D 16×B300，r1 / r2 |
| --- | --- | --- |
| 生成吞吐 token/s | 1,441.2 / 1,506.5 | 2,162.7 / 2,158.1 |
| 每卡生成吞吐 token/s/GPU | 180.15 / 188.31 | 135.17 / 134.88 |
| TTFT 均值 | 4.83 / 3.99 s | 6.12 / 6.09 s |
| TTFT 中位数 | 1.94 / 1.91 s | 5.03 / 5.27 s |
| TPOT 均值 | 16.32 / 16.29 ms | 7.11 / 7.07 ms |

![Kimi-K3 B300 单机与 PD 低延迟配置的整机吞吐、每卡吞吐和 TPOT](../assets/kimi_k3_b300_pd.png)

先分别对每种配置的两轮记录取算术均值，再计算配置间比值：

- PD 整机生成吞吐为单机的 **1.466×**，每卡生成吞吐为 **0.733×**；
- TPOT 均值下降 **56.5%**，TTFT 均值增加 **38.4%**。

两种配置的 GPU 预算与细节不同：单机记录为 `dcp 1, custom-AR on, mamba 0.86`，
PD 为 `dcp 1/1, symm on, mamba 0.17`。以上描述部署配置的观测差异，不把它作为
固定卡数下、仅改变 PD 开关的消融结论。`mamba` 数值按原记录保留，材料未给出其单位。

### 重复测量的波动

PD balanced 生成吞吐为 1,649.1 → 999.7 token/s，第二轮下降 **39.4%**；
PD high-throughput 为 1,675.6 → 1,029.5 token/s，下降 **38.6%**。PD low-latency
两轮变化为 **−0.2%**。这里报告两轮原值及变化，不从两轮汇总推断波动根因或统计显著性。

因此，对比时需同时报告重复轮次、整机吞吐、每卡吞吐、TTFT 和 TPOT。其余配置的均值
及变化已由脚本写入 [summary.json](../results/kimi_k3_b300_20261108/summary.json)。

## 4. 记录与实现范围

本次新增内容是团队实测汇总及其分析工具。现有 A30 / Qwen3.8 的验证预算、CUDA Graph
适配和原始实验继续保留，见[原项目指南](../benchmark/qwen38_multigpu/README.zh-CN.md)。
不将这些 A30 源码改动视为 Kimi-K3 / B300 测试中已实施的优化。

当前材料没有附原始逐请求日志、完整启动命令、软件 / 权重 revision 或语义质量评测。
CSV 中的请求完成计数不等价于生成质量验证；离线复核检查转录一致性、单位、token
核算、卡数和派生计算，不重新验证 GPU 测量或完整部署复现。

## 5. 离线复核与图表再生成

仅核对数据和计算，使用 Python 标准库即可：

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
python3 benchmark/kimi_k3_b300/analyze.py --output outputs/kimi-k3-b300-summary.json
```

脚本核对 CSV SHA-256、12 条量化 / 投机记录、10 条部署逐轮记录、请求与 token 计数、
GPU 资源配置，并重算六组投机对照及两组 PD 配置均值对照。

图表由同一份已验证的数据生成：

```bash
python3 -m pip install -r assets/requirements.txt
python3 assets/generate_kimi_k3_b300_figures.py
```

图表第二组柱高为两轮算术均值，黑点为原始轮次；保留每卡吞吐面板以展示资源差异。
