# Kimi-K3 / B300 投机解码

[English](README.md) · **简体中文**

在单机 **8×NVIDIA B300** 上使用 SGLang 部署 **Kimi-K3 MXFP4**，评估原生 DSpark 对生成速度和服务吞吐的影响。第一轮固定权重、GPU 数量和请求集，对照关闭投机与开启 DSpark。

**当前进度** · 复测脚本、日志采集和公开参考数据已整理，本项目的真机压测待运行。

## 复测内容

| 阶段 | 负载 | 对照 |
| --- | --- | --- |
| 固定长度基线 | 8,192 输入 / 1,024 输出，客户端并发 1、16 | 关闭投机 vs. 原生 DSpark |
| 多轮请求回放 | 两组使用相同的会话与请求顺序 | 实际接受长度、输出吞吐和时延 |

保存 SGLang 与模型版本、GPU 拓扑、启动参数、实际运行请求上限和逐轮压测结果。两组都记录输出 token/s、TTFT 和 TPOT。DSpark 组额外记录每步实际接受的 token 数。

[启动与压测步骤](reports/kimi_k3_b300_reference.md#复测步骤) · [公开参考数据](results/kimi_k3_b300_20261108/README.md)

[当前复测与通信预检](results/kimi_k3_b300_20261128/README.md)

## 公开参考

SGLang 的公开成绩使用 8×B300、SGLang v0.5.18（`71de97b2`），并将 DSpark 接受长度设为 **4.5**。公开表的吞吐是**输入＋输出 token/s/GPU**。本项目的复测会记录实际接受长度，并单独统计输出吞吐。 [SGLang 测试条件](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx#L208-L212)

公开数据与派生指标可用 Python 标准库复核。

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
```
