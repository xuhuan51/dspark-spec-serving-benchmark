# Kimi-K3 / B300 复测记录

首轮于 2026-11-28 启动。使用 Kimi-K3 MXFP4、单节点 8×B300、TP8 / DCP1 与 SGLang v0.5.22-cu130。关投机服务已通过生成探针，独立客户端在同一常驻服务上执行 8K/1K 压测。

## 短测

关闭投机，1,024 输入 / 128 输出 token，客户端并发 1。4/4 请求完成，共生成 512 个 token。

| 指标 | 结果 |
| --- | ---: |
| 输出吞吐 | 42.09 token/s |
| TTFT P50 / P95 | 389.73 / 596.22 ms |
| TPOT P50 / P95 | 20.51 / 20.51 ms |
| 端到端延迟 P50 / P95 | 2,994.03 / 3,200.05 ms |

8 个 rank 的主权重加载最大耗时 2,972.77 秒。从记录启动命令到首次成功生成探针间隔 66 分 54 秒，包含 FlashInfer autotune、CUDA Graph 捕获和启动预热。运行请求上限实测为 32。首个正式客户端因监控子进程短暂继承文件锁而退出，修复后在原常驻服务继续运行。

[逐请求采集、GPU 采样和 Prometheus](runs/resident-r1/smoke-nospec) · [部署日志和配置](deployment) · [汇总指标](summary.json)

公开归档保留测量字段，移除生成文本和节点标识。接受率在关投机模式下为空。

## 通信预检

- [宿主机 NCCL Tests](diagnostics/host-nccl-preflight.txt) 记录 GPU 1 的 NVLink inactive、不同卡对带宽和多卡测试超时。
- [部署镜像中的 TP8 探针](diagnostics/serving-image-tp8-probe.txt) 中，8 个 rank 都通过了 4 字节和 8 MiB 的求和校验，进程退出超时。探针给出运算正确性和退出状态。

## 测量口径

并发 1 和 16 跑完后，追加相同 8K/1K 负载的并发 32，以便对比投机收益随负载的变化。压测轮次将记录完成请求数、实际输入与输出 token、输出吞吐，以及 TTFT、TPOT、ITL、端到端延迟的 P50/P95/P99。保留逐请求耗时、错误、GPU 采样和 Prometheus 快照。投机轮次额外保留每个请求的接受草稿数、提议数和验证轮次。整场接受率使用实际接受数与提议数的总和计算。

[部署与复测步骤](../../reports/kimi_k3_b300_reference.md)
