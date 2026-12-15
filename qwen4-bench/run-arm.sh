#!/bin/bash
# [RUN_NAME=dir] run-arm.sh ARM GPU_MEM MODEL_ID [CONCURRENCIES]   (runs ON spark-3, as a systemd-run --user unit)
# One full arm: start the server (arm.sh), MMLU-Pro quality, replay at each concurrency, server stats,
# stop. Results in ~/qwen4-bench/results/ARM/. Fails loudly: a step that fails stops the arm.
set -euo pipefail
arm=$1 mem=$2 model=$3 concs=${4:-"64 128"}
B=$HOME/qwen4-bench
R=$B/results/${RUN_NAME:-$arm}   # RUN_NAME: a second run of the same arm (e.g. with KV offload)
mkdir -p "$R"
exec > >(tee -a "$R/run.log") 2>&1
echo "$(date -Is) arm $arm mem $mem model $model concurrencies $concs"
# always remove the server, also when a step fails (Dec 15: a failed analyze left it holding 39 GB of spark-3's GPU)
trap 'docker logs "q4b-$arm" > "$R/server.log" 2>&1 || true; "$B/arm.sh" stop "$arm"' EXIT
"$B/arm.sh" "$arm" "$mem" ${EXTRA_ARGS:-}
docker logs "q4b-$arm" > "$R/server-start.log" 2>&1
grep -E "max_num_seqs|maximum concurrency|KV cache size|Available KV" "$R/server-start.log" | tail -5 || true
if [ "${SKIP_MMLU:-0}" != 1 ]; then   # SKIP_MMLU=1: replay only (repeat runs)
  echo "$(date -Is) MMLU-Pro"
  python3 "$B/quality_mmlupro.py" "$B/data/mmlupro400.jsonl" "$R/mmlupro.jsonl" --url http://127.0.0.1:8100 \
    --model "$model" --concurrency 32 | tee "$R/mmlupro.txt"
fi
for c in $concs; do
  echo "$(date -Is) replay c=$c"
  python3 "$B/replay.py" "$B/data/workload.jsonl" "$R/replay-c$c.jsonl" --url http://127.0.0.1:8100 \
    --model "$model" --concurrency "$c" --warmup "${WARMUP:-180}" --duration "${DURATION:-900}"
  python3 "$B/analyze.py" "$B/data/workload.jsonl" "$R/replay-c$c.jsonl" | tee "$R/replay-c$c.txt"
  free -g | head -2 | tail -1
done
echo "$(date -Is) arm $arm DONE"
