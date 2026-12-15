#!/bin/bash
# prod-gap.sh HOLD   (runs ON spark-3 inside a gpu-run claim held by container HOLD; stops HOLD at the end)
# Why does production on spark-2 decode a single stream at 28.8 tok/s when the bench arm on spark-3 does 49?
# Single-stream latency at production's 0.55: Rust frontend, Python frontend, Python + kvobs (= production),
# and the n-gram table in memory (0.65: the table sits on the GPU, at 0.45 nothing was left for KV).
set -uo pipefail
hold=$1
B=$HOME/qwen4-bench; R=$B/results/prod-gap; mkdir -p "$R"
( while true; do echo "== $(date -Is)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    sleep 10; done ) >> "$R/gpu-tenants.log" 2>&1 &
sampler=$!
CAP=$HOME/crash-predict/capctl/config.json
cp -a "$CAP" "$R/capctl-config.before.json"
cap_restore() { cp "$R/capctl-config.before.json" "$CAP"; }
trap 'cap_restore; kill $sampler 2>/dev/null; docker stop -t 5 "$hold" >/dev/null 2>&1; echo "$(date -Is) $hold stopped (claim released), capctl config restored"' EXIT
for setup in rust py py-kvobs py-kvobs-slowcpu py-kvobs-fastcpu py-kvobs-2100 mem065; do
  case $setup in
    rust) env=() mem=0.55 ;; py) env=(PY_FRONTEND=1) mem=0.55 ;; py-kvobs) env=(PY_FRONTEND=1 KVOBS=1) mem=0.55 ;;
    py-kvobs-slowcpu) env=(PY_FRONTEND=1 KVOBS=1 CPUSET=0-4,10-14) mem=0.55 ;;   # worst case of spark-2's CPU placement
    py-kvobs-fastcpu) env=(PY_FRONTEND=1 KVOBS=1 CPUSET=5-9,15-19) mem=0.55 ;;   # pinned to the fast X925 cores
    py-kvobs-2100) env=(PY_FRONTEND=1 KVOBS=1) mem=0.55 ;;                       # spark-2's clock (capctl max_cap 2100)
    mem065) env=(ENGRAM_DISK=false) mem=0.65 ;;
  esac
  if [ $setup = py-kvobs-2100 ]; then
    python3 -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); c['max_cap']=2100; json.dump(c,open(p+'.tmp','w'))" "$CAP" && mv "$CAP.tmp" "$CAP"
  else cap_restore; fi
  echo "$(date -Is) setup $setup ${env[*]:-} mem $mem" | tee -a "$R/gpu-tenants.log"
  env "${env[@]}" "$B/arm.sh" q4nvfp4 $mem --max-num-batched-tokens 16384 > "$R/$setup.start.log" 2>&1 \
    || { echo "$setup failed to start:"; grep -E "Error" "$R/$setup.start.log" | tail -3; "$B/arm.sh" stop q4nvfp4; continue; }
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 2 > /dev/null
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 6 | tee "$R/$setup.txt"
  echo "  clock during probe: $(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader)" | tee -a "$R/$setup.txt"
  docker logs q4b-q4nvfp4 > "$R/$setup.server.log" 2>&1
  "$B/arm.sh" stop q4nvfp4
done
echo "$(date -Is) prod-gap DONE"
