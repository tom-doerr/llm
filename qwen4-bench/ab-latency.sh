#!/bin/bash
# ab-latency.sh [N]   (runs ON spark-3 under a gpu-run claim) single-stream latency of Qwen4 NVFP4 in four setups:
# baseline (n-gram table read from disk, MTP), table in memory, no MTP, both. All at gpu-mem 0.45 (batch 1 does not
# need KV; the in-memory table needs ~20 GB more). Each setup: start, 2 warm-up requests, N probes, GPU tenants, stop.
set -euo pipefail
n=${1:-6}
B=$HOME/qwen4-bench; R=$B/results/ab-latency; mkdir -p "$R"
# every GPU process every 10 s (a neighbour such as the voice app's MiniCPM loading mid-run must show up)
( while true; do echo "== $(date -Is)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    nvidia-smi pmon -c 1 -s u 2>/dev/null | awk '$4 != "-" && $1 !~ /#/'; sleep 10; done ) >> "$R/gpu-tenants.log" 2>&1 &
trap "kill $! 2>/dev/null" EXIT
for setup in base mem nomtp mem-nomtp; do
  case $setup in
    base) env=() ;; mem) env=(ENGRAM_DISK=false) ;; nomtp) env=(NO_MTP=1) ;; mem-nomtp) env=(ENGRAM_DISK=false NO_MTP=1) ;;
  esac
  echo "$(date -Is) setup $setup ${env[*]:-}" | tee -a "$R/gpu-tenants.log"
  env "${env[@]}" "$B/arm.sh" q4nvfp4 0.45 --max-num-batched-tokens 16384 > "$R/$setup.start.log" 2>&1 \
    || { echo "$setup failed to start:"; tail -20 "$R/$setup.start.log"; continue; }
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 2 > /dev/null          # warm-up (graphs, caches)
  nvidia-smi pmon -c 1 -s u > "$R/$setup.tenants.txt" 2>&1 || true
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 "$n" | tee "$R/$setup.txt"
  nvidia-smi pmon -c 1 -s u >> "$R/$setup.tenants.txt" 2>&1 || true
  docker logs q4b-q4nvfp4 > "$R/$setup.server.log" 2>&1
  "$B/arm.sh" stop q4nvfp4
done
echo "$(date -Is) ab-latency DONE"
