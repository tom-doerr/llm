#!/bin/bash
# quiet-probe-spark2.sh [UNTIL_HHMM]   (spark-1, systemd-run --user) single-stream latency of PRODUCTION on spark-2 at a
# quiet moment: waits until vllm running < 2 for 60 s (gives up at UNTIL, default 0800), then 6 probes + GPU tenants,
# load, clock, temperature. Read-only on production (a handful of normal requests).
set -uo pipefail
until_t=${1:-0800}; M=http://192.168.110.2:8000/metrics; OUT=$HOME/qwen4-bench-data/quiet-probe-spark2.txt
running() { curl -s -m 5 $M | awk '/^vllm:num_requests_running\{/ {print int($2)}'; }
quiet=0
while [ "$(date +%H%M)" != "$until_t" ]; do
  r=$(running); if [ -n "$r" ] && [ "$r" -lt 2 ]; then quiet=$((quiet + 10)); else quiet=0; fi
  if [ $quiet -ge 60 ]; then
    { echo "== $(date -Is) quiet (running $r for 60 s)"
      ssh spark-2 'cat /proc/loadavg; nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader; nvidia-smi pmon -c 3 -s u | grep -v "#" | sort -u -k2,2; grep Normal /proc/buddyinfo'
      python3 $HOME/llm/qwen4-bench/latency_probe.py http://192.168.110.2:8000 6
      ssh spark-2 'nvidia-smi pmon -c 2 -s u | grep -v "#" | sort -u -k2,2; nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader'
    } >> "$OUT" 2>&1
    exit 0
  fi
  sleep 10
done
echo "== $(date -Is) no quiet minute before $until_t" >> "$OUT"
