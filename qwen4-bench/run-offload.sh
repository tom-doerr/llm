#!/bin/bash
# run-offload.sh ARM MODEL_ID   (runs ON spark-3)
# KV-offload correctness + effect test. GPU KV is capped small (--kv-cache-memory) so the dossiers do not fit
# and get evicted between rounds. Three runs of offload_check.py on the same dossiers:
#   off      no offload (reference)
#   on       OffloadingConnector, CPU tier + NVMe fs tier
#   pruned   same, with kv-prune.sh capping the fs tier hard, so files vanish under the running engine
# Each run records accuracy / cross-dossier leaks per round and the server's cache + offload metrics.
set -euo pipefail
arm=$1 model=$2
B=$HOME/qwen4-bench
R=$B/results/offload-$arm
KVDIR=$HOME/kv-offload-test
mkdir -p "$R"
exec > >(tee -a "$R/run.log") 2>&1
KVMEM=${KVMEM:-3G}
common_args="--kv-cache-memory $KVMEM --enable-prompt-tokens-details --max-num-batched-tokens 16384 --max-num-seqs 32"
check() {  # $1 = label
  python3 "$B/offload_check.py" "$B/data/mmlupro400.jsonl" "$R/$1.jsonl" --url http://127.0.0.1:8100 \
    --model "$model" --dossiers "${DOSSIERS:-48}" --tokens-per-dossier 9000 --rounds 3 --concurrency 16
  curl -s 127.0.0.1:8100/metrics | grep -v '^#' | grep -i -E 'prefix_cache|offload|external|kv_transfer|preempt' \
    | grep -v -E '_bucket|_created' > "$R/$1.metrics.txt" || true
  docker logs "q4b-$arm" > "$R/$1.server.log" 2>&1
  grep -c -i -E 'error|traceback' "$R/$1.server.log" || true
  du -sh "$KVDIR" 2>/dev/null || true
}
echo "$(date -Is) == off (reference)"
"$B/arm.sh" "$arm" 0.55 $common_args
check off
"$B/arm.sh" stop "$arm"
docker run --rm -v "$KVDIR:/kv" --entrypoint sh vllm/vllm-openai:qwen4 -c 'rm -rf /kv/*'
echo "$(date -Is) == on (CPU ${KV_CPU_GB:-8} GB + fs tier)"
KV_OFFLOAD_DIR=$KVDIR "$B/arm.sh" "$arm" 0.55 $common_args
check on
"$B/arm.sh" stop "$arm"
echo "$(date -Is) == pruned (fs tier capped at ${PRUNE_GB:-2} GB, pruned every 10 s)"
KV_OFFLOAD_DIR=$KVDIR "$B/arm.sh" "$arm" 0.55 $common_args
"$B/kv-prune.sh" "$KVDIR" "${PRUNE_GB:-2}" 10
check pruned
docker logs q4b-kvprune > "$R/pruner.log" 2>&1; docker rm -f q4b-kvprune >/dev/null
"$B/arm.sh" stop "$arm"
docker run --rm -v "$KVDIR:/kv" --entrypoint sh vllm/vllm-openai:qwen4 -c 'rm -rf /kv/*'
echo "$(date -Is) offload test DONE"
grep -h TOTAL "$R"/../offload-$arm/run.log || true
