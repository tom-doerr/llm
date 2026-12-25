#!/bin/bash
# run-profile.sh   (spark-3, inside a gpu-run claim) decode-step costs and kernel traces of production's server config
set -euo pipefail
. "$HOME/gpu-share-bench/lib.sh"
B=$HOME/gpu-share-bench Q=$HOME/qwen4-bench
stop() { docker stop -t 60 q4b-q4nvfp4 >/dev/null 2>&1 || true; docker rm q4b-q4nvfp4 >/dev/null 2>&1 || true; }
trap stop EXIT; stop
export PATCH_DIR=$Q/patches/ctx-retry   # the engine waits for contiguous memory instead of dying
mkdir -p "$B/prof"
export EXTRA_DOCKER="-e VLLM_SERVER_DEV_MODE=1 -v $B:/bench" LMHEAD_Q=nvfp4
retry "$Q/arm.sh" q4nvfp4 0.30 --max-num-batched-tokens 16384 --kv-cache-memory-bytes 20G \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/bench/prof","torch_profiler_with_stack":false}' "$@"
python3 "$B/step_probe.py" "$B/results/steps-${LABEL:-base}.jsonl" "$B/prof"
ls -la "$B/prof"
echo "$(date -Is) profile DONE"
