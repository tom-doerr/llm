#!/bin/bash
# tune5-blocks.sh  (spark-1; systemd-run --user --unit q4-tune5-blocks ~/llm/qwen4-bench/tune5-blocks.sh)
# Dec 17 program 5: MTP k = 5, 6 with the draft lm_head in NVFP4. Program 3's attempt died at startup:
# "QSA ring capacity 12 must divide the attention block size 2176" (k >= 5 -> ring 12; k >= 2 grows the hybrid
# block to 2176). The DFlash2 patch dir carries the ring fix (qsa_indexer.py: grow the ring to 16); its other two
# files are inert for MTP (no aux layers set). Plus k = 4 again in the same session as the reference.
# Program 4's header follows.
# Dec 17 program 4: the DFlash2 port (patches/dflash2/: aux hidden-state taps in Qwen4ExpModel, "dflash" allowed,
# QSA ring grown to divide the block size for 7 drafts), bind-mounted by arm.sh PATCH_DIR. Order per its TESTPLAN:
# K=3 block verification (known-good shape elsewhere), K=7, K=7 with a bf16 draft KV (as trained), then c64.
# Program 3's header follows.
# Dec 17 test program 3 (user: "did we stop at mtp3? results still seemed to improve"; "do check" the MTP2 KV cause).
# Single stream: draft lm_head NVFP4 at k = 3 (reference, same session), 4, 5, 6; k = 3 + ReplaySSM.
# Replay c64: k = 1 + lm_head NVFP4 (reference), the same + ReplaySSM, k = 2 + lm_head NVFP4 + ReplaySSM.
# Why ReplaySSM: with prefix caching every request holds 2 + k (+ checkpoints) SSM state blocks per Mamba group
# (single_type_kv_cache_manager.py MambaManager.max_allocated_blocks_per_request, num_speculative_blocks =
# num_speculative_tokens), and --use-replayssm makes num_speculative_blocks 0 (mamba/abstract.py
# get_mamba_num_speculative_blocks) and skips the per-step full-state store (config/cache.py). The docstring says
# Gated DeltaNet supports "Triton standard decode only": a block may die at startup or fall back; the log says which.
# Program 2's header follows.
# Dec 16 test program 2 on spark-3 (mtp-blocks.sh failed from its 4th block on: vLLM's startup check wants
# gpu-mem x total FREE even with --kv-cache-memory-bytes; mem 0.35 here, the KV size is fixed by bytes anyway).
# Single stream (mtp_probe.py, 4 round-robin rounds of prose/code/json x temperature 0/default):
#   MTP k = 1..4, drafter lm_head in NVFP4 for k = 1..3, DFlash2 (7 drafts; per-token and block verification).
# Replay at 64 in flight, 15 min, metrics/logging flags on: k=1 (+ MMLU-Pro), k=1 + lm_head NVFP4, k=2 + lm_head
# NVFP4, DFlash2, batch-size k schedule, prefix-match-unit 64 + shared-prefix checkpoints, bf16 SSM state
# (+ MMLU-Pro), k=1 again (drift). Production-like: Python API server + kvobs, NVFP4 weights, fp8 KV.
set -euo pipefail
while systemctl --user is-active -q q4-tune4-blocks; do sleep 60; done   # after program 4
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
P="PATCH_DIR=$S3/patches/dflash2 LMHEAD_Q=nvfp4"
ss k4-lmq-ref2 "MTP_K=4 LMHEAD_Q=nvfp4" ""
ss k5-lmq-ring "$P MTP_K=5" ""
ss k6-lmq-ring "$P MTP_K=6" ""
ss k4-lmq-ring "$P MTP_K=4" ""
REASON="Qwen4 MTP k=5/6 tests (Dec 17, user), yielding to idea-rank input" \
  exec /home/tom/llm/qwen4-bench/gated-blocks2.sh "${blocks[@]}"
