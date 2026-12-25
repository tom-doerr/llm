#!/bin/bash
# run-chunk.sh   (spark-3, inside a gpu-run claim) prefill cap per request and step: off / 4224 / 2112, interleaved
set -euo pipefail
. "$HOME/gpu-share-bench/lib.sh"
B=$HOME/gpu-share-bench Q=$HOME/qwen4-bench R=$HOME/gpu-share-bench/results MODEL=RadixArk/Qwen4-35B-A3B-NVFP4
stop() { docker stop -t 60 q4b-q4nvfp4 >/dev/null 2>&1 || true; docker rm q4b-q4nvfp4 >/dev/null 2>&1 || true; }
trap stop EXIT; stop
export PATCH_DIR=$Q/patches/ctx-retry   # the engine waits for contiguous memory instead of dying
export EXTRA_DOCKER="-e VLLM_SERVER_DEV_MODE=1" LMHEAD_Q=nvfp4
: > "$R/none.jsonl"
for cap in ${CAPS:-0 4224 2112 0 4224}; do
  a=(); [ "$cap" = 0 ] || a=(--long-prefill-token-threshold "$cap")
  retry "$Q/arm.sh" q4nvfp4 0.30 --max-num-batched-tokens 16384 --kv-cache-memory-bytes "${KV:-24G}" "${a[@]}"
  t0=$(date +%s); out="$R/replay-chunk$cap-$t0.jsonl"
  python3 "$Q/replay.py" "$Q/data/workload.jsonl" "$out" --url http://127.0.0.1:8100 --model "$MODEL" \
    --concurrency "${CONC:-48}" --warmup 150 --duration "${DUR:-420}" >/dev/null
  python3 "$B/score.py" chunk "cap$cap" "$t0" 150 "$out" "$R/none.jsonl" | tee -a "$R/chunk.jsonl"
  stop
done
echo "$(date -Is) chunk DONE"
