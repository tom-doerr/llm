#!/bin/bash
# repeat-offload.sh [PAIRS]   (runs ON spark-3 under a gpu-run claim, as a systemd-run --user unit)
# Qwen4 NVFP4 at 0.55, replay c=64, KV offload off and on alternately (off,on,off,on,...), so neighbours on the GPU
# hit both arms alike. Logs every GPU process + utilisation every 15 s to results/repeat-offload/gpu-tenants.log.
set -euo pipefail
pairs=${1:-2}
B=$HOME/qwen4-bench; R=$B/results/repeat-offload; KV=$B/kvoff-nvfp4
mkdir -p "$R"
( while true; do
    echo "== $(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null |
      while IFS=, read -r pid name mem; do
        echo "  $mem $(docker ps -q | xargs -r docker inspect -f '{{.State.Pid}} {{.Name}}' 2>/dev/null | awk -v p="$(cut -d' ' -f4 /proc/$pid/stat 2>/dev/null)" '$1==p{print $2}')$(grep -oE '[a-zA-Z0-9@._-]+\.service' /proc/$pid/cgroup 2>/dev/null | tail -1) $name"
      done
    sleep 15
  done ) >> "$R/gpu-tenants.log" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null; docker rm -f q4b-kvprune >/dev/null 2>&1 || true' EXIT
clear_kv() { docker run --rm -v "$KV:/kv" --entrypoint sh vllm/vllm-openai:qwen4 -c 'rm -rf /kv/*'; }
for i in $(seq 1 "$pairs"); do
  for arm in off on; do
    name=repeat-offload/r$i-$arm
    echo "$(date -Is) run $name"
    if [ $arm = on ]; then
      clear_kv; "$B/kv-prune.sh" "$KV" 64 10
      RUN_NAME=$name SKIP_MMLU=1 KV_OFFLOAD_DIR=$KV KV_CPU_GB=8 EXTRA_ARGS="--max-num-batched-tokens 16384" \
        "$B/run-arm.sh" q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64
      docker rm -f q4b-kvprune >/dev/null; clear_kv
    else
      RUN_NAME=$name SKIP_MMLU=1 EXTRA_ARGS="--max-num-batched-tokens 16384" \
        "$B/run-arm.sh" q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64
    fi
  done
done
echo "$(date -Is) repeat-offload DONE"
