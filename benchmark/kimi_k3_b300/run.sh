#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# != 3 || ! $3 =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: $0 {smoke|baseline|baseline-c32} {nospec|dspark|dflash2} RUN_ID" >&2
    exit 2
fi
workload=$1
mode=$2
run_id=$3

case "$workload" in
    smoke) input=1024; output=128; prompts=4; warmup=2; concurrency=(1) ;;
    baseline) input=8192; output=1024; prompts=128; warmup=64; concurrency=(1 16) ;;
    baseline-c32) input=8192; output=1024; prompts=128; warmup=64; concurrency=(32) ;;
    *) echo "Unknown workload: $workload" >&2; exit 2 ;;
esac

target=$(realpath -e -- "${TARGET_MODEL:?Set TARGET_MODEL to the Kimi-K3 MXFP4 directory}")
image=${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.22-cu130}
port=${SERVING_PORT:-30000}
startup_timeout=${STARTUP_TIMEOUT:-7200}
bench_timeout=${BENCH_TIMEOUT:-7200}
[[ $port =~ ^[0-9]{1,5}$ && $startup_timeout =~ ^[1-9][0-9]*$ && $bench_timeout =~ ^[1-9][0-9]*$ ]]
[[ -s "$target/config.json" && -s "$target/model.safetensors.index.json" ]]
dataset_args=()
if [[ -n ${DATASET_PATH:-} ]]; then
    data=$(realpath -e -- "$DATASET_PATH")
    [[ -s $data ]]
    dataset_args=(--dataset-path /bench-dataset.json)
fi

draft=
spec_args=()
case "$mode" in
    nospec) ;;
    dspark)
        draft=$(realpath -e -- "${DSPARK_MODEL:?Set DSPARK_MODEL to a matching Kimi-K3 DSpark draft}")
        spec_args=(--speculative-algorithm DSPARK --speculative-dspark-block-size 7)
        ;;
    dflash2)
        draft=$(realpath -e -- "${DFLASH2_MODEL:?Set DFLASH2_MODEL to a matching Kimi-K3 DFlash2 draft}")
        spec_args=(--speculative-algorithm DFLASH --speculative-dflash-block-size 8)
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
out_root=${OUT_ROOT:-"$repo/outputs/kimi-k3-b300"}
mkdir -p -- "$out_root"
out_root=$(realpath -e -- "$out_root")
exec 9>"$out_root/.run.lock"
flock -n 9 || { echo "Another run is using $out_root" >&2; exit 1; }

# A generation service occupies all eight GPUs. Check before touching the model.
apps=$(timeout -k 2 15 nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $apps ]] || { echo "GPU compute process detected; launch skipped." >&2; exit 1; }
inventory=$(timeout -k 2 15 nvidia-smi --query-gpu=index,name,memory.used,driver_version --format=csv,noheader,nounits)
printf '%s\n' "$inventory" | awk -F, 'index($2,"B300") && $3+0 == 0 {idle++} END {exit !(NR == 8 && idle == 8)}' ||
    { echo "Expected eight idle B300 GPUs; launch skipped." >&2; exit 1; }
python3 - "$port" <<'PY'
import socket
import sys

with socket.socket() as listener:
    listener.bind(("127.0.0.1", int(sys.argv[1])))
PY

run_dir="$out_root/$run_id/$workload-$mode"
mkdir -p -- "$out_root/$run_id"
mkdir -- "$run_dir"
image_info=$(docker image inspect --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")
image_id=${image_info%% *}
printf '%s\n' "$image_info" > "$run_dir/image.txt"
printf '%s\n' "$inventory" > "$run_dir/gpus-before.csv"
timeout -k 2 15 nvidia-smi topo -m > "$run_dir/topology.txt"
timeout -k 2 15 nvidia-smi nvlink -s > "$run_dir/nvlink.txt" 2>&1 || true
sha256sum "$target/config.json" "$target/model.safetensors.index.json" > "$run_dir/model-metadata.sha256"
printf "%s\n" "$(date -u +%FT%TZ)" > "$run_dir/started-at"

mounts=(-v "$target:/model:ro" -v "$run_dir:/run-output" -v "$repo/benchmark/kimi_k3_b300:/bench-tools:ro")
if [[ ${#dataset_args[@]} -ne 0 ]]; then
    read -r dataset_sha _ < <(sha256sum -- "$data")
    printf '%s %s\n' "$dataset_sha" "$(basename -- "$data")" > "$run_dir/dataset.sha256"
    mounts+=(-v "$data:/bench-dataset.json:ro")
fi
if [[ -n $draft ]]; then
    [[ -s "$draft/config.json" ]]
    sha256sum "$draft/config.json" >> "$run_dir/model-metadata.sha256"
    mounts+=(-v "$draft:/draft:ro")
    spec_args+=(--speculative-draft-model-path /draft --enable-linear-replayssm-spec)
fi

container="k3-b300-$mode-$$-$RANDOM"
url="http://127.0.0.1:$port"
server_args=(
    -m sglang.launch_server
    --model-path /model
    --trust-remote-code
    --tp-size 8
    --dcp-size 1
    --disable-custom-all-reduce
    --context-length 16384
    --mem-fraction-static 0.85
    --max-running-requests 32
    --enable-metrics
    --host 127.0.0.1
    --port "$port"
)
launch=(
    docker run --pull never --rm --name "$container"
    --gpus all --network host --ipc host
    -e SGLANG_SIMULATE_ACC_LEN=-1 -e NCCL_DEBUG=WARN
    "${mounts[@]}" --entrypoint python3 "$image_id"
    "${server_args[@]}" "${spec_args[@]}"
)
printf '%q ' "${launch[@]}" > "$run_dir/launch.sh"
printf '\n' >> "$run_dir/launch.sh"

server_pid=
monitor_pid=
cleanup() {
    if [[ -n $monitor_pid ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    if [[ -n $server_pid ]]; then
        if kill -0 "$server_pid" 2>/dev/null; then
            timeout -k 2 25 docker stop --time 15 "$container" >> "$run_dir/cleanup.log" 2>&1 ||
                timeout -k 2 8 docker kill "$container" >> "$run_dir/cleanup.log" 2>&1 || true
            kill "$server_pid" 2>/dev/null || true
        fi
        wait "$server_pid" 2>/dev/null || true
    fi
    timeout -k 2 15 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        > "$run_dir/gpus-after.csv" 2>> "$run_dir/cleanup.log" || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

capture_metrics() {
    printf '\n# UTC %s\n' "$(date -u +%FT%TZ)"
    curl --noproxy '*' --max-time 4 -fsS "$url/metrics"
}

monitor() {
    printf '%s\n' 'timestamp,index,utilization_pct,memory_used_mib,memory_total_mib,power_w' > "$run_dir/gpu.csv"
    while kill -0 "$server_pid" 2>/dev/null; do
        timeout -k 2 8 nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
            --format=csv,noheader,nounits >> "$run_dir/gpu.csv" 2>> "$run_dir/monitor.log" || true
        capture_metrics >> "$run_dir/metrics.prom" 2>> "$run_dir/monitor.log" || true
        sleep 5
    done
}

"${launch[@]}" > "$run_dir/server.log" 2>&1 &
server_pid=$!
echo "Waiting for $workload/$mode. Log directory: $run_dir"
deadline=$((SECONDS + startup_timeout))
until curl --noproxy '*' --max-time 10 -fsS "$url/health_generate" > /dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "SGLang did not become ready. See $run_dir/server.log" >&2
        exit 1
    fi
    sleep 5
done
curl --noproxy '*' --max-time 12 -fsS "$url/server_info" > "$run_dir/server-info.json"
capture_metrics > "$run_dir/metrics-before.prom"
monitor 9>&- &
monitor_pid=$!

for c in "${concurrency[@]}"; do
    capture_metrics > "$run_dir/c$c-metrics-before.prom"
    bench=(
        docker exec "$container" python3 /bench-tools/bench_with_metrics.py
        --backend sglang --host 127.0.0.1 --port "$port"
        --dataset-name random "${dataset_args[@]}" --random-input-len "$input" --random-output-len "$output"
        --random-range-ratio 1.0 --num-prompts "$prompts" --request-rate inf --max-concurrency "$c"
        --seed 42 --warmup-requests "$warmup" --flush-cache --output-details --cache-report
        --output-file "/run-output/c$c.jsonl"
    )
    printf '%q ' "${bench[@]}" > "$run_dir/c$c-command.sh"
    printf '\n' >> "$run_dir/c$c-command.sh"
    echo "Running $workload/$mode at concurrency $c"
    timeout -k 10 "$bench_timeout" "${bench[@]}" 2>&1 | tee "$run_dir/c$c-benchmark.log"
    python3 - "$run_dir/c$c.jsonl" "$prompts" <<'PY'
import json
from pathlib import Path
import sys

with Path(sys.argv[1]).open() as records:
    summaries = [json.loads(line) for line in records if line.strip()]
if not summaries:
    raise SystemExit("SGLang did not write a benchmark summary")
summary = summaries[-1]
if summary["completed"] != int(sys.argv[2]):
    raise SystemExit(f"Only {summary['completed']}/{sys.argv[2]} requests completed")
PY
    capture_metrics > "$run_dir/c$c-metrics-after.prom"
    curl --noproxy '*' --max-time 12 -fsS "$url/server_info" > "$run_dir/c$c-server-info-after.json"
done
printf '%s\n' "$(date -u +%FT%TZ)" > "$run_dir/complete"
