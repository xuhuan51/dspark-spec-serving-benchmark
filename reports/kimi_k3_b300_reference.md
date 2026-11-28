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

本轮计划使用 `lmsysorg/sglang:v0.5.22-cu130`。记录容器镜像摘要和实际权重版本。启动前记录 `nvidia-smi topo -m`、NVLink 状态和 NCCL all-reduce 带宽，并确认本轮使用的 8 张卡可用。

### 启动服务

在配置好 SGLang 的 Bash 环境中设置两份权重路径。先设 `MODE=nospec` 启动基线，完成该组压测后退出服务，将模式改成 `dspark` 再启动。两组依次运行。

```bash
export MODEL_PATH=/path/to/Kimi-K3
export DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark
export MODE=nospec
export PORT=30000
export RUN_ID=r1

args=(
  --model-path "$MODEL_PATH"
  --tp-size 8
  --context-length 16384
  --mem-fraction-static 0.85
  --max-running-requests 32
  --host 127.0.0.1
  --port "$PORT"
)

if [[ "$MODE" == dspark ]]; then
  args+=(
    --speculative-algorithm DSPARK
    --speculative-draft-model-path "$DRAFT_MODEL_PATH"
    --speculative-dspark-block-size 7
    --enable-linear-replayssm-spec
  )
fi

unset SGLANG_SIMULATE_ACC_LEN
mkdir -p outputs
python3 -m sglang.launch_server "${args[@]}" 2>&1 | tee "outputs/${MODE}-${RUN_ID}-server.log"
```

### 压测 8K/1K

服务就绪后，在另一个 shell 设置对应的 `MODE`、`PORT` 和 `RUN_ID`。同一轮的两种模式使用同一个随机种子。

```bash
export MODE=nospec
export PORT=30000
export RUN_ID=r1

mkdir -p outputs
for concurrency in 1 16; do
  python3 -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port "$PORT" \
    --dataset-name random \
    --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
    --num-prompts 128 --request-rate inf --max-concurrency "$concurrency" \
    --seed 42 --warmup-requests 64 --flush-cache --output-details \
    --output-file "outputs/${MODE}-${RUN_ID}-c${concurrency}.jsonl"
done
```

至少跑三轮配对对照，交替两组启动顺序，为每轮使用新的 `RUN_ID`。保存输出吞吐、TTFT / TPOT 的 P50 和 P95、失败请求数、实际运行请求上限以及 DSpark 的实际接受长度。随后使用同一份多轮请求记录回放，保留会话内顺序，并将回放结果单独记录。

本项目真机结果待运行。可以先离线校验公开参考值。

```bash
python3 benchmark/kimi_k3_b300/analyze.py --check
```
