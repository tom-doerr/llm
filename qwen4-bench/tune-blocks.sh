#!/bin/bash
# tune-blocks.sh   (spark-1; systemd-run --user --unit q4-tune-blocks ~/llm/qwen4-bench/tune-blocks.sh)
# Dec 16 test program 2 on spark-3 (mtp-blocks.sh failed from its 4th block on: vLLM's startup check wants
# gpu-mem x total FREE even with --kv-cache-memory-bytes; mem 0.35 here, the KV size is fixed by bytes anyway).
# Single stream (mtp_probe.py, 4 round-robin rounds of prose/code/json x temperature 0/default):
#   MTP k = 1..4, drafter lm_head in NVFP4 for k = 1..3, DFlash2 (7 drafts; per-token and block verification).
# Replay at 64 in flight, 15 min, metrics/logging flags on: k=1 (+ MMLU-Pro), k=1 + lm_head NVFP4, k=2 + lm_head
# NVFP4, DFlash2, batch-size k schedule, prefix-match-unit 64 + shared-prefix checkpoints, bf16 SSM state
# (+ MMLU-Pro), k=1 again (drift). Production-like: Python API server + kvobs, NVFP4 weights, fp8 KV.
set -euo pipefail
S3=/home/tom/qwen4-bench
MEM=0.35
SS_KV=17179869184      # 16 GiB: plenty for one stream
RP_KV=32212254720      # 30 GiB (production: 34-35.5 GiB at 0.55)
METRICS="--kv-cache-metrics --cudagraph-metrics --enable-mfu-metrics --enable-logging-iteration-details --enable-prompt-tokens-details"
COMMON="--max-num-batched-tokens 16384"
blocks=()
ss() {  # ss NAME ENV EXTRA
  blocks+=(q4t-ss-$1 "$2 PY_FRONTEND=1 KVOBS=1 $S3/arm.sh q4nvfp4 $MEM $COMMON --kv-cache-memory-bytes $SS_KV $3 && python3 $S3/mtp_probe.py http://127.0.0.1:8100 4 $S3/results/mtp/ss-$1.jsonl | tee $S3/results/mtp/ss-$1.txt; docker logs q4b-q4nvfp4 > $S3/results/mtp/ss-$1.server.log 2>&1; $S3/arm.sh stop q4nvfp4")
}
rp() {  # rp NAME ENV EXTRA
  blocks+=(q4t-rp-$1 "RUN_NAME=mtp/c64-$1 PY_FRONTEND=1 KVOBS=1 $2 EXTRA_ARGS=\"$COMMON --kv-cache-memory-bytes $RP_KV $METRICS $3\" $S3/run-arm.sh q4nvfp4 $MEM RadixArk/Qwen4-35B-A3B-NVFP4 64")
}
ss k1b "MTP_K=1" ""
ss k2 "MTP_K=2" ""
ss k3 "MTP_K=3" ""
ss k4 "MTP_K=4" ""
ss k1-lmq "MTP_K=1 LMHEAD_Q=nvfp4" ""
ss k2-lmq "MTP_K=2 LMHEAD_Q=nvfp4" ""
ss k3-lmq "MTP_K=3 LMHEAD_Q=nvfp4" ""
ss dflash7 "SPEC=dflash" ""
ss dflash7-block "SPEC=dflash DFLASH_BLOCK=1" ""
rp k1 "MTP_K=1" ""
rp k1-lmq "SKIP_MMLU=1 MTP_K=1 LMHEAD_Q=nvfp4" ""
rp k2-lmq "SKIP_MMLU=1 MTP_K=2 LMHEAD_Q=nvfp4" ""
rp dflash7 "SKIP_MMLU=1 SPEC=dflash" ""
rp ksched "SKIP_MMLU=1 MTP_K=3 LMHEAD_Q=nvfp4 KSCHED=1:4:3,5:16:2,17:256:1" ""
rp k1-pmu64 "SKIP_MMLU=1 MTP_K=1" "--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint"
rp k1-ssmbf16 "MTP_K=1" "--mamba-ssm-cache-dtype bfloat16"
rp k1-repeat "SKIP_MMLU=1 MTP_K=1" ""
REASON="Qwen4 speculative decoding / prefix-cache tests (Dec 16, user), yielding to idea-rank input" \
  exec /home/tom/llm/qwen4-bench/gated-blocks2.sh "${blocks[@]}"
