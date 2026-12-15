#!/bin/bash
# gated-blocks.sh   (spark-1, systemd-run --user unit) the rest of Dec 15's spark-3 tests, yielding to Tom's idea-rank use
# (meta-session on Tom's delegation): before each block, if idea-rank's website had input in the last 10 min
# (consumer_gate twitter-pipeline wait_s > 0) release the gpu-run claim and wait for 10 quiet minutes; release when done.
set -uo pipefail
LOG=$HOME/qwen4-bench-data/gpu-run.log
GPURUN=$HOME/git/private/nas-infra/services/resource-control/gpu-run
HOLD=q4b-hold3
say() { echo "$(date -Is) $*"; }
gate_wait() { docker exec -i resource-control-db psql -tA -U postgres -d resource_control \
  -c "SELECT ceil(wait_s) FROM consumer_gate WHERE name = 'twitter-pipeline'"; }
claimed() { ssh spark-3 "docker ps -q -f name=^$HOLD\$" | grep -q .; }
release() {
  claimed || return 0
  ssh spark-3 "docker stop -t 5 $HOLD >/dev/null"
  while systemctl --user is-active -q gpu-run-q4gated; do sleep 5; done
  systemctl --user reset-failed gpu-run-q4gated 2>/dev/null; say "claim released"
}
trap release EXIT
claim() {
  claimed && return 0
  while systemctl --user is-active -q gpu-run-q4repeat; do sleep 10; done   # the layout test's claim (one per host)
  echo "=== $(date -Is) Qwen4 gated test block" >> "$LOG"
  systemd-run --user --unit gpu-run-q4gated -p StandardOutput=append:$LOG -p StandardError=append:$LOG \
    -E CLAIM="45 minutes" "$GPURUN" spark-3 $HOLD \
    "Qwen4 KV layout + frontend latency tests, yielding to idea-rank input (Dec 15)" \
    -- --rm --entrypoint sleep vllm-node-aug 4h >/dev/null
  until sed -n '/gated test block/,$p' "$LOG" | tail -5 | grep -q "starting $HOLD"; do
    systemctl --user is-active -q gpu-run-q4gated || { say "gpu-run gave up"; tail -3 "$LOG"; exit 1; }; sleep 10; done
  say "claimed"
}
gate() {   # returns when idea-rank has been quiet 10 min; releases the claim while waiting
  local w; w=$(gate_wait)
  [ "$w" = 0 ] && return
  say "idea-rank input $((600 - w)) s ago: releasing, waiting for 10 quiet minutes"; release
  while w=$(gate_wait); [ "$w" != 0 ]; do sleep 60; done
  say "idea-rank quiet for 10 min"
}
run_s3() {  # run_s3 UNIT CMD: a unit on spark-3, wait for it to end
  ssh spark-3 "systemd-run --user --unit=$1 -p StandardOutput=append:\$HOME/qwen4-bench/logs/$1.log -p StandardError=append:\$HOME/qwen4-bench/logs/$1.log /bin/bash -c '$2'" >/dev/null
  while ssh spark-3 "systemctl --user is-active -q $1"; do sleep 30; done
}
# 0. the layout test: let its current block (r4-default) finish, then stop it before r4-BLNHC (its trap releases)
until ssh spark-3 'grep -q "run layout/r4-BLNHC" ~/qwen4-bench/logs/layout.log' || ! ssh spark-3 'systemctl --user is-active -q q4b-layout'; do sleep 15; done
ssh spark-3 'systemctl --user stop q4b-layout; ~/qwen4-bench/arm.sh stop q4nvfp4' >/dev/null
say "layout test stopped after r4-default"
# 1. r4-BLNHC
gate; claim
run_s3 q4b-gated-r4blnhc 'KV_LAYOUT=BLNHC RUN_NAME=layout/r4-BLNHC SKIP_MMLU=1 EXTRA_ARGS="--max-num-batched-tokens 16384" $HOME/qwen4-bench/run-arm.sh q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64'
say "r4-BLNHC done"
# 2. prod-gap (its own trap stops a container named none: the claim stays ours)
gate; claim
run_s3 q4b-gated-prodgap '$HOME/qwen4-bench/prod-gap.sh none'
say "prod-gap done"
