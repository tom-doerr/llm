#!/bin/bash
# vLLM watchdog: poll health, save crash logs, redeploy
# Usage: ./vllm-watchdog.sh [interval_secs] [max_fails]
INTERVAL="${1:-300}"
MAX_FAILS="${2:-2}"
DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$DIR/crash-logs"
# vLLM itself on :8001 (llm-router holds :8000 since Dec 17 2026)
URL="http://192.168.110.2:8001/v1/models"
METRICS="http://192.168.110.2:8001/metrics"
CHAT="http://192.168.110.2:8001/v1/chat/completions"
ALERTS="http://127.0.0.1:8090/nas-alerts"      # ntfy on spark-1, the phone listens
f=0
last_gen=""
mkdir -p "$LOG_DIR"
echo "$(date): watchdog start (${INTERVAL}s, ${MAX_FAILS} fails)"

save_crash_logs() {
  TS=$(date +%Y%m%d_%H%M%S)
  D="$LOG_DIR/$TS"
  mkdir -p "$D"
  for n in 2 3; do
    on spark-$n "docker inspect vllm_node --format '{{json .State}}'" > "$D/spark$n-state.json" 2>&1
    on spark-$n "docker logs vllm_node" > "$D/spark$n.log" 2>&1
    on spark-$n "journalctl -k --since '1 hour ago'" > "$D/spark$n-dmesg.log" 2>&1
  done
  echo "$(date): crash logs saved to $D"
}

on() { ssh -o ConnectTimeout=10 -o BatchMode=yes "$@"; }

alert() {
  echo "$(date): ALERT $1"
  curl -s -m10 -H "Title: LLM" -d "$1" "$ALERTS" >/dev/null || echo "$(date): the alert was not sent"
}

# Since Dec 31 2026 the server is split over spark-2 (API) and spark-3 (deploy-qwen4.sh NODES=2, label nodes=2). A part
# without its other one waits for good, and /health stays 200 for minutes: look at spark-3's part directly.
# up = fine or not split; gone = docker on spark-3 says it does not run; silent = spark-3 does not answer
other_part() {
  nodes=$(on spark-2 "docker inspect -f '{{index .Config.Labels \"nodes\"}}' vllm_node" 2>/dev/null)
  [ "$nodes" = 2 ] || { echo up; return; }
  s=$(on spark-3 "docker inspect -f '{{.State.Running}}' vllm_node 2>/dev/null || echo none") || { echo silent; return; }
  [ "$s" = true ] && echo up || echo gone
}

# both machines, or spark-2 alone when that does not work: half the room and slower, so it says so
redeploy() {
  DRAIN_WAIT=0 bash "$DIR/deploy-qwen4.sh" && return
  alert "The LLM did not start over spark-2 + spark-3. Starting it on spark-2 alone (less KV cache, slower). Back to both: ~/llm/deploy-qwen4.sh on spark-1. Logs: $LOG_DIR"
  NODES=1 DRAIN_WAIT=0 LABEL="watchdog: split start failed, spark-2 alone" bash "$DIR/deploy-qwen4.sh" \
    || alert "The LLM does not start on spark-2 alone either. Next try in ~15 min."
}

check_ok() {
  # layer 1: API up at all?
  curl -s -m30 "$URL" | python3 -c \
    "import sys,json; json.load(sys.stdin)" 2>/dev/null || return 1
  # layer 2: engine wedge (Aug 8: engine core died at 8.5->0 tok/s
  # while /v1/models kept answering 200 for 40+ min). Metrics-gated:
  # requests running but the generation counter frozen since the
  # last poll (and the KV cache too: it fills while a long prompt is read, and nothing is written then) -> disambiguate with ONE live completion (sleep-idle
  # engines wake and answer; a wedged engine times out). Never
  # probes with inference during normal operation (DAG caution).
  m=$(curl -s -m15 "$METRICS") || { last_gen=""; return 0; }
  run=$(echo "$m" | awk '/^vllm:num_requests_running/{s+=$2} END{printf "%d", s+0}')
  gen=$(echo "$m" | awk '/^vllm:generation_tokens_total/{s+=$2} END{printf "%d", s+0}')
  gen="$gen $(echo "$m" | awk '/^vllm:kv_cache_usage_perc/{v=$2} END{print v}')"
  if [ "${run:-0}" -gt 0 ] && [ -n "$last_gen" ] && \
     [ "$gen" = "$last_gen" ]; then
    echo "$(date): $run running, generation frozen -- live probe"
    model=$(curl -s -m10 "$URL" | python3 -c \
      "import sys,json;print(json.load(sys.stdin)['data'][0]['id'])" \
      2>/dev/null)
    out=$(curl -s -m90 "$CHAT" -H 'content-type: application/json' \
      -d '{"model":"'"$model"'","messages":[{"role":"user","content":"say ok"}],"max_tokens":3}')
    echo "$out" | grep -q '"content"' || { last_gen=$gen; return 1; }
  fi
  last_gen=$gen
  return 0
}

while true; do
  if ! flock -n "$HOME/.cache/vllm-deploy.lock" true; then      # started by hand or by another session
    echo "$(date): a deploy is running"
    f=0
    sleep "$INTERVAL"
    continue
  fi
  part=$(other_part)
  if [ "$part" = gone ]; then
    echo "$(date): spark-3's part does not run: both start again"
    f=$MAX_FAILS
  elif [ "$part" = up ] && check_ok; then
    [ $f -gt 0 ] && echo "$(date): recovered"
    f=0
  else
    f=$((f+1))
    echo "$(date): fail ($f/$MAX_FAILS)$([ "$part" = up ] || echo ", spark-3 $part")"
  fi
  if [ $f -ge $MAX_FAILS ]; then
    echo "$(date): saving crash logs and redeploying"
    save_crash_logs
    redeploy
    f=0
    sleep 600
  fi
  sleep "$INTERVAL"
done
