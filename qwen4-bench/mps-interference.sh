#!/bin/bash
# mps-interference.sh   (spark-3, inside a gpu-run claim) does light GPU work in ANOTHER context slow Qwen4's single
# stream far more than its share? spark-2's MPS server keeps 9-14 % SM busy even with the video renderer "idle", and
# spark-2 decodes at 28.8 tok/s where spark-3 does ~47 with production's setup (Dec 15 prod-gap).
# Production's setup (Python frontend + kvobs, 0.55, 2100 MHz like spark-2); probes: no load, MPS client at 10 % and
# 50 % duty, a plain (non-MPS) context at 10 %.
set -uo pipefail
B=$HOME/qwen4-bench; R=$B/results/mps-interference; mkdir -p "$R"
CAP=$HOME/crash-predict/capctl/config.json; cp -a "$CAP" "$R/capctl-config.before.json"
cleanup() {
  docker stop -t 30 q4b-load >/dev/null 2>&1; docker rm q4b-load >/dev/null 2>&1
  cp "$R/capctl-config.before.json" "$CAP"; "$B/arm.sh" stop q4nvfp4; echo "$(date -Is) cleaned up"
}
trap cleanup EXIT
python3 -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); c['max_cap']=2100; json.dump(c,open(p+'.tmp','w'))" "$CAP" && mv "$CAP.tmp" "$CAP"
PY_FRONTEND=1 KVOBS=1 "$B/arm.sh" q4nvfp4 0.55 --max-num-batched-tokens 16384 > "$R/start.log" 2>&1 || { tail -20 "$R/start.log"; exit 1; }
python3 "$B/latency_probe.py" http://127.0.0.1:8100 2 > /dev/null
load() {  # load NAME DUTY mps|plain
  local mps=(); [ "$3" = mps ] && mps=(-v "$HOME/.cache/cuda-mps:/cuda-mps" -e CUDA_MPS_PIPE_DIRECTORY=/cuda-mps/pipe -e CUDA_MPS_LOG_DIRECTORY=/cuda-mps/log)
  docker run -d --name q4b-load --gpus all --ipc host "${mps[@]}" -v "$B/gpu_load.py:/gpu_load.py:ro" \
    --entrypoint python3 vllm/vllm-openai:qwen4 /gpu_load.py "$2" 1800 >/dev/null
  timeout 120 bash -c 'until docker logs q4b-load 2>&1 | grep -q running; do sleep 2; done'
}
unload() { docker stop -t 30 q4b-load >/dev/null; docker logs q4b-load 2>&1 | tail -1; docker rm q4b-load >/dev/null; }
probe() {  # probe NAME
  echo "== $1  $(date -Is)" | tee -a "$R/results.txt"
  nvidia-smi pmon -c 3 -s u 2>/dev/null | awk '$4 != "-" && $1 !~ /#/' | sort -u -k2,2 | tee -a "$R/results.txt"
  python3 "$B/latency_probe.py" http://127.0.0.1:8100 6 | tail -1 | tee -a "$R/results.txt"
  echo "  clock $(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader)" | tee -a "$R/results.txt"
}
probe none
load mps10 0.10 mps; probe mps-10pct; unload
load mps50 0.50 mps; probe mps-50pct; unload
load plain10 0.10 plain; probe plain-10pct; unload
probe none-again
echo "$(date -Is) mps-interference DONE"
