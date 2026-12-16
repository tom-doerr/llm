#!/bin/bash
# prod-windows.sh   (spark-1; systemd-run --user --unit q4-prod-windows ~/llm/qwen4-bench/prod-windows.sh)
# Production test windows on spark-2 (user, Dec 16: "keep restarting the production server to evaluate settings").
# Each window: watchdog paused, deploy-qwen4.sh with SPEC_JSON + LABEL (recorded in prod-deploys.jsonl), watchdog
# resumed, WINDOW_MIN minutes of production traffic. A failed start redeploys the default and moves on. Only lossless
# changes here (speculative decoding: every token is verified by the target model). Compare with prod_window_stats.py.
set -uo pipefail
cd /home/tom/llm
WINDOW_MIN=${WINDOW_MIN:-60}
MTP='"method":"mtp","index_share_for_mtp_iteration":true'
DFL='"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7'
windows=(
  "W1 MTP1 + draft lm_head nvfp4|{$MTP,\"num_speculative_tokens\":1,\"draft_lm_head_quantization\":\"nvfp4\"}"
  "W2 baseline MTP1|"
  "W3 DFlash2 7 drafts|{$DFL}"
  "W4 MTP2 + draft lm_head nvfp4|{$MTP,\"num_speculative_tokens\":2,\"draft_lm_head_quantization\":\"nvfp4\"}"
  "W5 DFlash2 7 drafts (repeat)|{$DFL}"
  "W6 baseline MTP1 (repeat)|"
)
say() { echo "$(date -Is) $*"; }
deploy() {  # deploy LABEL SPEC_JSON
  systemctl --user stop vllm-watchdog
  if LABEL="prod test $1" SPEC_JSON="$2" ./deploy-qwen4.sh; then ok=0; else ok=1; fi
  if [ $ok != 0 ]; then
    say "FAILED to start $1: redeploying the default"
    LABEL="prod test fallback after failed $1" ./deploy-qwen4.sh || say "default redeploy FAILED too"
  fi
  systemctl --user start vllm-watchdog
  return $ok
}
for w in "${windows[@]}"; do
  label=${w%%|*} spec=${w#*|}
  say "window $label: $spec"
  deploy "$label" "$spec" || continue
  sleep $((WINDOW_MIN * 60))
done
say "windows done: back to the default"
deploy "end of test windows: default MTP1" ""
python3 /home/tom/llm/qwen4-bench/prod_window_stats.py --last 8
