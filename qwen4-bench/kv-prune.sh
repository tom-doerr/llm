#!/bin/bash
# kv-prune.sh DIR CAP_GB [INTERVAL_S]   (runs ON spark-3)
# vLLM's fs KV tier has no size cap or eviction (Dec 2026), so this caps it from outside: every INTERVAL_S,
# if DIR holds more than CAP_GB, delete the least recently modified files until it is under 90 % of the cap.
# The tier's files are root-owned (written by the container), so the loop runs in a throwaway container.
# Logs one line per prune (bytes before, files deleted) to stdout: `docker logs q4b-kvprune`.
set -euo pipefail
dir=$1 cap_gb=$2 every=${3:-30}
docker rm -f q4b-kvprune >/dev/null 2>&1 || true
docker run -d --name q4b-kvprune --network none -v "$dir:/kv" --entrypoint bash vllm/vllm-openai:qwen4 -c '
cap=$(( '"$cap_gb"' * 1024 * 1024 * 1024 )); keep=$(( cap * 9 / 10 ))
while true; do
  used=$(du -sb /kv | cut -f1)
  if [ "$used" -gt "$cap" ]; then
    n=$(find /kv -type f -printf "%T@ %s %p\n" | sort -n |
        awk -v over=$(( used - keep )) "{ if (acc < over) { print \$3; acc += \$2 } }" | tee /tmp/del | wc -l)
    xargs -r -d "\n" rm -f < /tmp/del
    echo "$(date -Is) used=$used cap=$cap deleted=$n files"
  fi
  sleep '"$every"'
done'
echo "pruner q4b-kvprune running: $dir capped at $cap_gb GB"
