# Kimi-K3 / B300 投机解码参考与复测

## SGLang 公开基线

以下是 SGLang 公开结果中的 **Kimi-K3 MXFP4、单机 8×B300 共置**对照。运行时为 v0.5.18（`71de97b2`）。负载是 8,192 输入 / 1,024 输出的随机请求，预热 64 次并在压测前清空前缀缓存。DSpark 组使用 `SGLANG_SIMULATE_ACC_LEN=4.5` 固定模拟接受长度。 [测试说明](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx#L208-L212)

| 并发 / 策略 | 总 token/s/GPU，关闭 → 开启 | TTFT P50，关闭 → 开启 | TPOT P50，关闭 → 开启 |
| --- | ---: | ---: | ---: |
| 1 / Low-Latency | 127 → 351 | 378 → 389 ms | 8.51 → 2.84 ms |
| 16 / Low-Latency | 785 → 1,319 | 3,539 → 3,942 ms | 19.47 → 9.88 ms |
| 64 / Balanced | 1,395 → 1,987 | 11,635 → 12,038 ms | 40.19 → 24.47 ms |

[公开跑分原表](https://github.com/sgl-project/sglang/blob/main/docs/src/snippets/configs/moonshotai/kimi-k3-benchmarks.jsx#L454-L557) · [CSV 与来源](../results/kimi_k3_b300_20261108/README.md)

## 复测步骤

### 固定部署条件

- 硬件采用单节点 8×B300、TP8、DCP1，共置 Prefill 和 Decode。
- 运行时使用本地 [`lmsysorg/sglang:v0.5.22-cu130` 镜像](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)。脚本记录镜像摘要、模型配置和分片索引哈希。
- 各组使用同一份 Kimi-K3 MXFP4，关闭自定义 AllReduce，使通信经 NCCL。上下文上限 16,384，`mem-fraction-static=0.85`，请求上限设为 32。实际可运行请求数由 `server_info` 和启动日志核对。
- 服务串行启动并绑定回环地址。各模式复用同一 workload、随机种子和缓存处理方式。真实接受长度由服务实测。运行脚本允许本地 Kimi-K3 checkpoint 自带的 processor 代码，并以只读方式挂载模型目录。

### 对照组与运行顺序

| 模式 | 配置 | 用途 |
| --- | --- | --- |
| `nospec` | 关闭投机，SGLang 自回归生成 | 本项目的端到端基线 |
| `dspark` | 原生 DSPARK，7 个草稿 token、验证窗口 8，使用 Kimi-K3 draft 与 ReplaySSM | 冻结的原生投机基线 |
| `dflash2` | DFLASH 入口加载 Kimi-K3 DFlash2 draft，block size 8，ReplaySSM | 第二种草稿方案。在该组合通过 smoke 后纳入对照 |

先跑 `nospec` 和 `dspark` 的 smoke（1,024 输入 / 128 输出、并发 1、4 请求、2 轮预热），检查启动、返回、指标和清理。然后跑 baseline（8,192 输入 / 1,024 输出、并发 1 和 16、各 128 请求、64 次预热）。用 `baseline-c32` 将同样的固定负载补测到并发 32，同时检查服务的实际运行槽位和队列。至少三轮配对，交替组顺序。DFlash2 通过同样的 smoke 后加入相同负载。公开表用于核对测试口径和结果量级。

B300 本地的 DSpark 草稿配置与 [RadixArk/Kimi-K3-DSpark](https://huggingface.co/RadixArk/Kimi-K3-DSpark) 的 `56ce616ad7486f0e96cbb51ef23ed5a1bce1d92d` 版本 SHA-256 一致，草稿权重文件约 4.5 GB。

后续用同一份多轮请求记录回放，保持会话内顺序、采样参数和输出上限一致。加入个人改动后，以对应的原生投机组为基线，独立量化增量。

### 在部署镜像中检查 TP8

先查看 `nvidia-smi topo -m`、`nvidia-smi nvlink -s` 和计算进程。下列探针对空闲的 8 卡运行，每个 rank 都校验 4 字节和 8 MiB 的 AllReduce。探针完成时间包含同步和初始化，另用 NCCL Tests 采集通信带宽。 [NCCL Tests](https://github.com/NVIDIA/nccl-tests)

```bash
export SGLANG_IMAGE=lmsysorg/sglang:v0.5.22-cu130
docker run --pull never --rm --gpus all --network host --ipc host \
  -v "$PWD/benchmark/kimi_k3_b300/check_tp8.py:/tmp/k3_tp8_probe.py:ro" \
  --entrypoint timeout "$SGLANG_IMAGE" -k 5s 115s \
  python3 -m torch.distributed.run --standalone --nproc-per-node=8 /tmp/k3_tp8_probe.py
```

### 运行服务与压测

从仓库根目录运行。目标模型及 draft 目录以只读方式挂载到容器。每次调用负责启动服务、等待模型生成探针、压测、采样和清理该次容器。共享节点需在空闲时运行。

```bash
export TARGET_MODEL=/path/to/Kimi-K3
export DSPARK_MODEL=/path/to/Kimi-K3-DSpark
export DFLASH2_MODEL=/path/to/Kimi-K3-DFlash2
export DATASET_PATH=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
export SERVING_PORT=30000

bash benchmark/kimi_k3_b300/run.sh smoke nospec smoke-01
bash benchmark/kimi_k3_b300/run.sh smoke dspark smoke-01
bash benchmark/kimi_k3_b300/run.sh baseline nospec r1
bash benchmark/kimi_k3_b300/run.sh baseline dspark r1

# Repeat with reversed order for r2.
bash benchmark/kimi_k3_b300/run.sh smoke dflash2 smoke-01
```

### 常驻服务重复压测

服务需要常驻时，用 `bench_resident.sh` 附着到已经启动的容器。压测控制器负责准备输入、等待健康探针、采集指标和退出自己的采样进程。服务继续运行。通过固定的本地 ShareGPT JSON 生成随机长度数据，记录原文件哈希，内网环境可离线运行。

```bash
export DATASET_PATH=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
export SERVING_PORT=30000
bash benchmark/kimi_k3_b300/bench_resident.sh K3_CONTAINER smoke warm-r1
bash benchmark/kimi_k3_b300/bench_resident.sh K3_CONTAINER baseline warm-r1
bash benchmark/kimi_k3_b300/bench_resident.sh K3_CONTAINER baseline-c32 warm-r1
```

常驻容器由同一运行镜像启动，并挂载 `/run-output` 与 `/bench-tools`。结果保存在该容器输出挂载下的 `measurements/<RUN_ID>/<workload>/`。关闭投机与原生 DSpark 的 draft worker 在引擎启动时确定。要测另一种配置，需在独立服务上启动该配置。

### 日志与指标

每个模式写入 `outputs/kimi-k3-b300/<RUN_ID>/<workload>-<mode>/`。可以用 `tail -f` 跟踪 `server.log` 和当前 `c*-benchmark.log`。

| 文件 | 核对内容 |
| --- | --- |
| `image.txt`、`model-metadata.sha256`、`launch.sh`、`c*-command.sh` | 镜像、配置、启动和压测原参 |
| `topology.txt`、`nvlink.txt`、`gpus-before.csv`、`gpus-after.csv` | 拓扑、NVLink 及运行前后的卡状态 |
| `server.log`、`server-info.json` | 权重加载、CUDA Graph、后端、KV / KDA 池、实际运行并发上限、异常 |
| `gpu.csv`、`metrics*.prom`、`c*-metrics-before.prom`、`c*-metrics-after.prom` | 各卡利用率、显存、功耗，及服务的运行 / 排队、缓存和投机计数 |
| `c*.jsonl`、`c*-benchmark.log` | 完成请求数、实际输入输出 token、输出 token/s、TTFT / TPOT P50 与 P95、`accept_length`、逐请求端到端耗时和草稿计数 |
| `complete`、`cleanup.log` | 核对全部请求完成，再确认该次服务退出和显存释放 |

客户端复用固定版本的 SGLang 压测逻辑，并保存流式响应末尾的逐请求草稿计数。整场接受率按成功请求的实际接受草稿数总和除以提议草稿数总和，两个计数均排除 bonus token。另保留带时间戳的 SGLang 接受率采样。

汇报投机收益时使用整机**输出 token/s**；对照公开表时单独报告**输入＋输出 token/s/GPU**。保留引擎的接受长度定义和原始值。Nsight 单独抓取短窗口，区分 draft、target verify、状态提交与 NCCL，正式吞吐由未开 profiler 的重复运行给出。

[首轮真机对照及原始记录](../results/kimi_k3_b300_20261128/README.md)覆盖关投机和原生 DSpark 的 C1 / C16 / C32。下方命令可离线复核六条公开参考数据。

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
```
