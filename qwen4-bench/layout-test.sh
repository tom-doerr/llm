#!/bin/bash
# layout-test.sh   (runs ON spark-3 inside the gpu-run claim held by container q4b-hold; stops q4b-hold at the end)
# Is the offload arm's speed (Dec 15 repeats: 227/256 vs 126/186 generated tok/s at 64 running) its KV cache layout?
# 1. single-stream latency with VLLM_KV_CACHE_LAYOUT=BLNHC (compare: ab-latency base)
# 2. replay c=64 without offload, default layout vs BLNHC, interleaved twice
set -uo pipefail
B=$HOME/qwen4-bench; R=$B/results/layout; mkdir -p "$R"
( while true; do echo "== $(date -Is)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    sleep 15; done ) >> "$R/gpu-tenants.log" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null; docker stop -t 5 q4b-hold >/dev/null 2>&1; echo "$(date -Is) q4b-hold stopped (claim released)"' EXIT
echo "$(date -Is) latency BLNHC" | tee -a "$R/gpu-tenants.log"
if KV_LAYOUT=BLNHC "$B/arm.sh" q4nvfp4 0.45 --max-num-batched-tokens 16384 > "$R/lat-blnhc.start.log" 2>&1; then
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 2 > /dev/null
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 6 | tee "$R/lat-blnhc.txt"
  docker logs q4b-q4nvfp4 > "$R/lat-blnhc.server.log" 2>&1
  "$B/arm.sh" stop q4nvfp4
else
  echo "BLNHC failed to start:"; tail -30 "$R/lat-blnhc.start.log"; docker logs q4b-q4nvfp4 2>&1 | tail -30
  "$B/arm.sh" stop q4nvfp4; exit 1
fi
for i in 3 4; do
  for lay in default BLNHC; do
    name=layout/r$i-$lay
    echo "$(date -Is) run $name" | tee -a "$R/gpu-tenants.log"
    if [ $lay = default ]; then env=(); else env=(KV_LAYOUT=BLNHC); fi
    env "${env[@]}" RUN_NAME=$name SKIP_MMLU=1 EXTRA_ARGS="--max-num-batched-tokens 16384" \
      "$B/run-arm.sh" q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64
  done
done
echo "$(date -Is) layout-test DONE"
