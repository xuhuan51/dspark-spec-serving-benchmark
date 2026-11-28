#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# != 3 || ! $3 =~ ^[[:alnum:]][[:alnum:]._-]*$ ]]; then
    echo "Usage: $0 CONTAINER {smoke|baseline|baseline-c32} RUN_ID" >&2
    exit 2
fi
container=$1
workload=$2
run_id=$3
case "$workload" in
    smoke) input=1024; output=128; prompts=4; warmup=2; concurrency=(1) ;;
    baseline) input=8192; output=1024; prompts=128; warmup=64; concurrency=(1 16) ;;
    baseline-c32) input=8192; output=1024; prompts=128; warmup=64; concurrency=(32) ;;
    *) echo "Unknown workload: $workload" >&2; exit 2 ;;
esac

data=$(realpath -e -- "${DATASET_PATH:?Set DATASET_PATH to a local ShareGPT JSON file}")
port=${SERVING_PORT:-30000}
startup_timeout=${STARTUP_TIMEOUT:-7200}
bench_timeout=${BENCH_TIMEOUT:-7200}
[[ $port =~ ^[0-9]{1,5}$ && $startup_timeout =~ ^[1-9][0-9]*$ && $bench_timeout =~ ^[1-9][0-9]*$ ]]
url="http://127.0.0.1:$port"
mount=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/run-output"}}{{.Source}}{{end}}{{end}}' "$container")
[[ -n $mount && -d $mount ]] || { echo "The container lacks the benchmark output mount." >&2; exit 1; }
docker inspect --format '{{.State.Running}}' "$container" | grep -qx true

exec 9>"$mount/.resident-bench.lock"
flock -n 9 || { echo "Another benchmark is attached to $container." >&2; exit 1; }
read -r dataset_sha _ < <(sha256sum "$data")
remote_data="/tmp/k3-sharegpt-$dataset_sha.json"
if ! docker exec "$container" test -s "$remote_data"; then
    docker cp "$data" "$container:$remote_data.partial"
    docker exec "$container" sh -c 'printf "%s  %s\n" "$1" "$2" | sha256sum -c - && mv "$2" "$3"' \
        sh "$dataset_sha" "$remote_data.partial" "$remote_data"
fi

out_root="$mount/measurements/$run_id"
mkdir -p -- "$out_root"
run_dir="$out_root/$workload"
mkdir -- "$run_dir"
printf '%s %s\n' "$dataset_sha" "$(basename -- "$data")" > "$run_dir/dataset.sha256"
docker inspect --format '{{.Image}}' "$container" > "$run_dir/image.txt"
printf '%s\n' "$(date -u +%FT%TZ)" > "$run_dir/started-at"

capture_metrics() {
    printf '\n# UTC %s\n' "$(date -u +%FT%TZ)"
    curl --noproxy '*' --max-time 4 -fsS "$url/metrics"
}

monitor() {
    printf '%s\n' 'timestamp,index,utilization_pct,memory_used_mib,memory_total_mib,power_w' > "$run_dir/gpu.csv"
    while true; do
        timeout -k 2 8 nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
            --format=csv,noheader,nounits >> "$run_dir/gpu.csv" 2>> "$run_dir/monitor.log" || true
        if [[ -s "$run_dir/server-info.json" ]]; then
            capture_metrics >> "$run_dir/metrics.prom" 2>> "$run_dir/monitor.log" || true
        fi
        sleep 5
    done
}

monitor 9>&- &
monitor_pid=$!
finish() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Waiting for %s. Output directory %s\n' "$container" "$run_dir"
deadline=$((SECONDS + startup_timeout))
until curl --noproxy '*' --max-time 10 -fsS "$url/health_generate" >/dev/null 2>&1; do
    if ! docker inspect --format '{{.State.Running}}' "$container" 2>/dev/null | grep -qx true ||
       (( SECONDS >= deadline )); then
        echo "The resident service did not become ready." >&2
        exit 1
    fi
    sleep 8
done
curl --noproxy '*' --max-time 12 -fsS "$url/server_info" > "$run_dir/server-info.json"

for c in "${concurrency[@]}"; do
    capture_metrics > "$run_dir/c$c-metrics-before.prom"
    client=(
        docker exec "$container" python3 /bench-tools/bench_with_metrics.py
        --backend sglang --host 127.0.0.1 --port "$port"
        --dataset-name random --dataset-path "$remote_data"
        --random-input-len "$input" --random-output-len "$output" --random-range-ratio 1.0
        --num-prompts "$prompts" --request-rate inf --max-concurrency "$c"
        --seed 42 --warmup-requests "$warmup" --flush-cache --output-details --cache-report
        --output-file "/run-output/measurements/$run_id/$workload/c$c.jsonl"
    )
    printf '%q ' "${client[@]}" > "$run_dir/c$c-command.sh"
    printf '\n' >> "$run_dir/c$c-command.sh"
    printf 'Running %s at concurrency %s at %s\n' "$workload" "$c" "$(date -Iseconds)"
    timeout -k 10 "$bench_timeout" "${client[@]}" 2>&1 | tee "$run_dir/c$c-benchmark.log"
    python3 - "$run_dir/c$c.jsonl" "$prompts" <<'PY'
import json
from pathlib import Path
import sys

with Path(sys.argv[1]).open() as records:
    rows = [json.loads(line) for line in records if line.strip()]
if len(rows) != 1 or rows[0]["completed"] != int(sys.argv[2]):
    raise SystemExit("Benchmark did not complete all scheduled requests")
if sum(value is not None for value in rows[0]["request_e2e_s"]) != int(sys.argv[2]):
    raise SystemExit("Benchmark did not record per-request latency")
PY
    capture_metrics > "$run_dir/c$c-metrics-after.prom"
    curl --noproxy '*' --max-time 12 -fsS "$url/server_info" > "$run_dir/c$c-server-info-after.json"
done
printf '%s\n' "$(date -u +%FT%TZ)" > "$run_dir/complete"
