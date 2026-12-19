#!/bin/bash
# gated-blocks2.sh [UNIT COMMAND]...   (spark-1, systemd-run --user unit) spark-3 test blocks, one gpu-run claim.
# Like gated-blocks.sh (yields to idea-rank input: release while Tom used it in the last 10 min), plus: qwen-metric-api
# (spark-3, not paused by gpu-run, 69 % SM while scoring) is stopped while we hold the claim and started on release;
# GPU tenants are logged all along (results/gated2-gpu-tenants.log).
set -uo pipefail
LOG=$HOME/qwen4-bench-data/gpu-run.log
GPURUN=$HOME/git/private/nas-infra/services/resource-control/gpu-run
HOLD=q4b-hold4 S3=/home/tom/qwen4-bench
MIN_FREE_GB=${MIN_FREE_GB:-75}   # Dec 19: a run at gpu util 0.55 needs ~0.55 x 121.7 GiB free plus headroom
say() { echo "$(date -Is) $*"; }
gate_wait() { docker exec -i resource-control-db psql -tA -U postgres -d resource_control \
  -c "SELECT ceil(wait_s) FROM consumer_gate WHERE name = 'twitter-pipeline'"; }
claimed() { ssh spark-3 "docker ps -q -f name=^$HOLD\$" | grep -q .; }
release() {
  ssh spark-3 "docker start qwen-metric-api >/dev/null; docker ps --format '{{.Names}} {{.Status}}' | grep qwen-metric-api"
  claimed || return 0
  ssh spark-3 "docker stop -t 5 $HOLD >/dev/null"
  while systemctl --user is-active -q gpu-run-q4gated2; do sleep 5; done
  systemctl --user reset-failed gpu-run-q4gated2 2>/dev/null; say "claim released"
}
kill_bench() {  # stop every q4b-* benchmark container except the hold (fail closed: no model runs unclaimed)
  ssh spark-3 "docker ps --format '{{.Names}}' | grep '^q4b-' | grep -vx $HOLD | xargs -r docker rm -f"; }
cleanup() { kill_bench; release; ssh spark-3 "systemctl --user stop q4b-tenants 2>/dev/null"; }
trap cleanup EXIT
claim() {
  if ! claimed; then
    local start; start=$(wc -l < "$LOG")   # only lines after this one count (Dec 16: an old "starting" line matched)
    echo "=== $(date -Is) Qwen4 gated2 test block" >> "$LOG"
    systemd-run --user --unit gpu-run-q4gated2 -p StandardOutput=append:$LOG -p StandardError=append:$LOG \
      -E CLAIM="45 minutes" "$GPURUN" --exclusive benchmark spark-3 $HOLD \
      "${REASON:-Qwen4 bench blocks (llm/qwen4-bench), yielding to idea-rank input}" \
      -- --rm --entrypoint sleep vllm-node-aug 4h >/dev/null
    until tail -n +$((start + 1)) "$LOG" | grep -q "starting $HOLD"; do
      systemctl --user is-active -q gpu-run-q4gated2 || { say "gpu-run gave up"; tail -3 "$LOG"; exit 1; }; sleep 10; done
    say "claimed"
  fi
  ssh spark-3 "docker stop -t 30 qwen-metric-api >/dev/null && echo qwen-metric-api stopped"
}
gate() {
  local w; w=$(gate_wait)
  [ "$w" = 0 ] && return
  say "idea-rank input $((600 - w)) s ago: releasing, waiting for 10 quiet minutes"; release
  while w=$(gate_wait); [ "$w" != 0 ]; do sleep 60; done
  say "idea-rank quiet for 10 min"
}
mem_ok() {  # Dec 19: enough MemAvailable on spark-3 (checked after claiming, renderers drained)?
  local gb; gb=$(ssh spark-3 "awk '/MemAvailable/ {print int(\$2 / 1048576)}' /proc/meminfo")
  [ "${gb:-0}" -ge "$MIN_FREE_GB" ] && return 0
  say "spark-3 MemAvailable ${gb:-?} GiB < $MIN_FREE_GB GiB"; return 1
}
gpu_quiet() {  # Dec 16: are spark-3's other GPU tenants near idle? (sitecam-finder at 93 % SM halved our single-stream
  # numbers.) Sum of per-process SM % over 3 one-second samples; checked after claiming (the paused renderers are MPS
  # clients too), while our own server is stopped between blocks.
  local busy
  busy=$(ssh spark-3 'nvidia-smi pmon -c 3 -s u' | awk '!/^#/ && $4 ~ /^[0-9]+$/ {s += $4} END {print s + 0}')
  [ "$busy" -lt 30 ] && return 0
  say "spark-3 GPU busy without our server (SM sum $busy over 3 samples)"; return 1
}
run_s3() {  # run_s3 UNIT COMMAND (absolute paths: systemd expands a leading $WORD itself)
  ssh spark-3 "systemd-run --user --unit=$1 -p StandardOutput=append:$S3/logs/$1.log -p StandardError=append:$S3/logs/$1.log /bin/bash -c '$2'" >/dev/null
  local miss=0   # Dec 19: a hold that died (claim lapsed 08:14) left the model running unclaimed and spark-3 hung
  while ssh spark-3 "systemctl --user is-active -q $1"; do
    if claimed; then miss=0; else miss=$((miss + 1)); fi
    if [ $miss -ge 2 ]; then
      say "claim $HOLD is gone while block $1 runs: stopping the block and its containers"
      ssh spark-3 "systemctl --user stop $1"; kill_bench; exit 1
    fi
    sleep 30; done
  ssh spark-3 "systemctl --user reset-failed $1 2>/dev/null; tail -2 $S3/logs/$1.log"
}
ssh spark-3 "systemd-run --user --unit=q4b-tenants -p StandardOutput=append:$S3/results/gated2-gpu-tenants.log /bin/bash -c 'while true; do echo == \$(date -Is); nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; nvidia-smi pmon -c 1 -s u | grep -v \"#\"; sleep 15; done'" >/dev/null
# blocks: pairs of UNIT 'COMMAND' from the arguments (default: Dec 15's r5-BLNHC + prod-gap)
[ $# -gt 0 ] || set -- q4b-g2-r5blnhc "KV_LAYOUT=BLNHC RUN_NAME=layout/r5-BLNHC SKIP_MMLU=1 EXTRA_ARGS=\"--max-num-batched-tokens 16384\" $S3/run-arm.sh q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64" q4b-g2-prodgap "$S3/prod-gap.sh none"
while [ $# -ge 2 ]; do
  gate; claim
  if ! mem_ok || ! gpu_quiet; then say "releasing the claim, retrying in 10 min"; release; sleep 600; continue; fi
  say "block $1"
  run_s3 "$1" "$2"
  shift 2
done
say "all blocks done"
