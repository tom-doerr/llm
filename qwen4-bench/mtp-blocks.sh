#!/bin/bash
# mtp-blocks.sh   (spark-1; run as: systemd-run --user --unit q4-mtp-blocks ~/llm/qwen4-bench/mtp-blocks.sh)
# Dec 16 test program on spark-3 through gated-blocks2.sh (one gpu-run claim, yields to idea-rank input):
#  1. single stream per MTP draft depth k = 0..5 (mtp_probe.py: prose / code / json, temperature 0 and default),
#     plus k=1 with the extra metrics/logging flags (their overhead);
#  2. replay at 64 in flight (15 min) for k = 1, 2, 3; prefix-match-unit 64 + shared-prefix Mamba checkpoints;
#     bf16 SSM state (block 2112 -> ~1088 tokens, + MMLU-Pro); k=1 again at the end (drift).
# Production-like: Python API server + kvobs, NVFP4, fp8 KV, 16384 batched tokens. KV size FIXED per block
# (--kv-cache-memory-bytes) so spark-3's neighbours cannot change it between arms (the Dec 15 lesson).
set -euo pipefail
S3=/home/tom/qwen4-bench
SS_KV=17179869184      # 16 GiB: plenty for one stream
RP_KV=32212254720      # 30 GiB (production has 35.5 GiB at 0.55)
METRICS="--kv-cache-metrics --cudagraph-metrics --enable-mfu-metrics --enable-logging-iteration-details --enable-prompt-tokens-details"
COMMON="--max-num-batched-tokens 16384"
blocks=()
ss() {  # ss NAME ENV EXTRA
  blocks+=(q4m-ss-$1 "$2 PY_FRONTEND=1 KVOBS=1 $S3/arm.sh q4nvfp4 0.55 $COMMON --kv-cache-memory-bytes $SS_KV $3 && python3 $S3/mtp_probe.py http://127.0.0.1:8100 4 $S3/results/mtp/ss-$1.jsonl | tee $S3/results/mtp/ss-$1.txt; docker logs q4b-q4nvfp4 > $S3/results/mtp/ss-$1.server.log 2>&1; $S3/arm.sh stop q4nvfp4")
}
rp() {  # rp NAME ENV EXTRA
  blocks+=(q4m-rp-$1 "RUN_NAME=mtp/c64-$1 PY_FRONTEND=1 KVOBS=1 $2 EXTRA_ARGS=\"$COMMON --kv-cache-memory-bytes $RP_KV $METRICS $3\" $S3/run-arm.sh q4nvfp4 0.55 RadixArk/Qwen4-35B-A3B-NVFP4 64")
}
ss k1 "MTP_K=1" ""
ss k1-metrics "MTP_K=1" "$METRICS"
ss k0 "NO_MTP=1" ""
ss k2 "MTP_K=2" ""
ss k3 "MTP_K=3" ""
ss k4 "MTP_K=4" ""
ss k5 "MTP_K=5" ""
rp k1 "SKIP_MMLU=1 MTP_K=1" ""
rp k2 "SKIP_MMLU=1 MTP_K=2" ""
rp k3 "SKIP_MMLU=1 MTP_K=3" ""
rp k1-pmu64 "SKIP_MMLU=1 MTP_K=1" "--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint"
rp k1-ssmbf16 "MTP_K=1" "--mamba-ssm-cache-dtype bfloat16"
rp k1-repeat "SKIP_MMLU=1 MTP_K=1" ""
REASON="Qwen4 MTP depth / prefix-cache / metrics tests (Dec 16, user), yielding to idea-rank input" \
  exec /home/tom/llm/qwen4-bench/gated-blocks2.sh "${blocks[@]}"
