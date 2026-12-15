#!/bin/bash
# chain-prod-gap.sh   (runs on spark-1 as a systemd-run --user unit) after spark-3's layout test: a fresh gpu-run claim
# on spark-3, then prod-gap.sh there (which stops the hold container = releases the claim when done).
set -euo pipefail
LOG=$HOME/qwen4-bench-data/gpu-run.log
while ssh spark-3 'systemctl --user is-active -q q4b-layout'; do sleep 30; done
while systemctl --user is-active -q gpu-run-q4repeat; do sleep 10; done
echo "=== $(date -Is) Qwen4 prod-gap latency (spark-2 28.8 vs spark-3 49 tok/s single stream)" >> "$LOG"
systemd-run --user --unit gpu-run-q4gap -p StandardOutput=append:$LOG -p StandardError=append:$LOG -E CLAIM="45 minutes" \
  "$HOME/git/private/nas-infra/services/resource-control/gpu-run" spark-3 q4b-hold2 \
  "Qwen4 single-stream latency: frontend/kvobs/n-gram table (Tom wants lower voice latency, Dec 15)" \
  -- --rm --entrypoint sleep vllm-node-aug 3h
timeout 2400 bash -c "until sed -n '/prod-gap latency/,\$p' '$LOG' | grep -q 'starting q4b-hold2'; do sleep 15; done"
ssh spark-3 'systemd-run --user --unit=q4b-prod-gap -p StandardOutput=append:$HOME/qwen4-bench/logs/prod-gap.log -p StandardError=append:$HOME/qwen4-bench/logs/prod-gap.log $HOME/qwen4-bench/prod-gap.sh q4b-hold2'
