#!/bin/bash
# arm.sh ARM GPU_MEM [extra vllm args...]   (runs ON spark-3; port 8100; container name q4b-ARM)
# Starts one benchmark arm's vLLM container and waits until /health answers (or the container dies).
# Arms:
#   prod36     Qwen3.6-35B-A3B-FP8 on the production image, production flags (no MTP)
#   q4fp8      Qwen4-35B-A3B-FP8 (official) on vllm/vllm-openai:qwen4, fp8 KV, MTP 1, n-gram table on disk
#   q4nvfp4    RadixArk/Qwen4-35B-A3B-NVFP4 (loads on the stock qwen4 image), same flags as q4fp8
# KV_OFFLOAD_DIR=/path [KV_CPU_GB=8] on a q4 arm adds the OffloadingConnector: CPU tier + an NVMe fs tier there
# arm.sh stop ARM   removes the container.
set -euo pipefail
B=$HOME/qwen4-bench
PORT=${PORT:-8100}
if [ "$1" = stop ]; then docker rm -f "q4b-$2" >/dev/null 2>&1 || true; echo "stopped q4b-$2"; exit 0; fi
arm=$1 mem=$2; shift 2
name=q4b-$arm
docker rm -f "$name" >/dev/null 2>&1 || true
# CPUSET=0-4,10-14: pin the container to those cores (GB10: 0-4 + 10-14 are the slow A725s, 5-9 + 15-19 the fast X925s)
common=(--name "$name" -d --gpus all --ipc host --network host --shm-size 16g ${CPUSET:+--cpuset-cpus "$CPUSET"}
        -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -e HF_HUB_OFFLINE=1)
q4flags=(--host 127.0.0.1 --port "$PORT" --trust-remote-code --tensor-parallel-size 1
         --max-model-len 262144 --gpu-memory-utilization "$mem" --enable-prefix-caching
         --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --disable-flashinfer-autotune
         --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
         --engram-config "{\"disk_offload\": ${ENGRAM_DISK:-true}}")
# NO_MTP=1: no speculative decoding; ENGRAM_DISK=false: the n-gram table in (pinned host) memory, not read from disk
# Speculative decoding (Dec 16). Named options, no JSON in the environment (the gated runner's quoting strips quotes):
#   MTP_K=n          n MTP draft tokens per step (default 1 = production)
#   LMHEAD_Q=fp8|nvfp4  quantize the drafter's copy of the shared lm_head (BF16 in RadixArk: ~1 GB read per draft step)
#   KSCHED=a:b:k,... draft count by batch size, e.g. 1:4:3,5:16:2,17:256:1 (num_speculative_tokens_per_batch_size)
#   SPEC=dflash [DFLASH_K=7] [DFLASH_BLOCK=1]  RadixArk/Qwen4-35B-A3B-Dflash2 drafter instead of MTP
#   NO_MTP=1         no speculative decoding
spec=""
if [ "${SPEC:-mtp}" = dflash ]; then
  spec="\"method\":\"dflash\",\"model\":\"RadixArk/Qwen4-35B-A3B-Dflash2\",\"num_speculative_tokens\":${DFLASH_K:-7}"
  [ -n "${DRAFT_KV:-}" ] && spec="$spec,\"kv_cache_dtype\":\"$DRAFT_KV\""
  [ "${DFLASH_BLOCK:-0}" = 1 ] && spec="$spec,\"rejection_sample_method\":\"block\""
else
  spec="\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_K:-1},\"index_share_for_mtp_iteration\":true"
fi
[ -n "${LMHEAD_Q:-}" ] && spec="$spec,\"draft_lm_head_quantization\":\"$LMHEAD_Q\""
if [ -n "${KSCHED:-}" ]; then
  sched=$(echo "$KSCHED" | tr ',' '\n' | awk -F: '{printf "%s[%s,%s,%s]", (NR>1?",":""), $1, $2, $3}')
  spec="$spec,\"num_speculative_tokens_per_batch_size\":[$sched]"
fi
[ "${NO_MTP:-0}" = 1 ] || q4flags+=(--speculative-config "{$spec}")
q4env=(-e VLLM_USE_RUST_FRONTEND=$([ "${PY_FRONTEND:-0}" = 1 ] && echo 0 || echo 1) -e VLLM_ENGINE_READY_TIMEOUT_S=1800
       -v "$HOME/.cache/vllm-q4:/root/.cache/vllm")
# PY_FRONTEND=1: the Python API server (production's, for kvobs); KVOBS=1 (needs PY_FRONTEND=1): production's kvobs
# engine plugin + middleware, copied from spark-2:~/.cache/vllm/kvobs to ~/qwen4-bench/kvobs (mounted read-only)
if [ "${KVOBS:-0}" = 1 ]; then
  [ "${PY_FRONTEND:-0}" = 1 ] || { echo "KVOBS=1 needs PY_FRONTEND=1" >&2; exit 1; }
  [ -d "$B/kvobs/kvobs" ] || { echo "no kvobs plugin in $B/kvobs" >&2; exit 1; }
  q4env+=(-e PYTHONPATH=/kvobs -v "$B/kvobs:/kvobs:ro")
fi
# KV_LAYOUT=BLNHC: the KV cache layout the offload connector forces (Dec 15: offload runs decoded 1.4-1.8x faster)
[ -z "${KV_LAYOUT:-}" ] || q4env+=(-e VLLM_KV_CACHE_LAYOUT="$KV_LAYOUT")
[ "${KVOBS:-0}" = 1 ] && q4flags+=(--middleware kvobs.middleware.KVObsMiddleware)
Q4_IMAGE=${Q4_IMAGE:-vllm/vllm-openai:qwen4}   # another image for the q4nvfp4 arm (Dec 25: a nightly)
# PATCH_DIR=DIR: every file under DIR/vllm/... is bind-mounted read-only over the image's vllm package (Dec 17,
# the DFlash2 port: llm/qwen4-bench/patches/dflash2/). Python 3.14 dist-packages path of the qwen4 image.
if [ -n "${PATCH_DIR:-}" ]; then
  while IFS= read -r f; do
    q4env+=(-v "$PATCH_DIR/$f:/usr/local/lib/python3.14/dist-packages/$f:ro")
  done < <(cd "$PATCH_DIR" && find vllm -type f -name '*.py')
fi
# EXTRA_DOCKER="-e A=B -v X:Y": more docker run arguments (Dec 25: an MPS pipe directory, dev-mode endpoints, a profile dir)
extra_docker=(); [ -z "${EXTRA_DOCKER:-}" ] || read -ra extra_docker <<<"$EXTRA_DOCKER"
q4env+=("${extra_docker[@]}")
if [ -n "${KV_OFFLOAD_DIR:-}" ]; then
  mkdir -p "$KV_OFFLOAD_DIR"
  cfg=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":%d,"blocks_per_chunk":1,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kv"}]}}' $(( ${KV_CPU_GB:-8} * 1024 * 1024 * 1024 )))
  q4env+=(-v "$KV_OFFLOAD_DIR:/kv")
  q4flags+=(--kv-transfer-config "$cfg")
fi
case $arm in
  prod36)
    docker run "${common[@]}" -v "$B/qwen36-prod-chat-template.jinja:/workspace/tmpl.jinja:ro" \
      -v "$HOME/.cache/vllm-prod36:/root/.cache/vllm" \
      -e LD_PRELOAD=/usr/local/lib/python3.12/dist-packages/ray/core/libjemalloc.so \
      -e MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000 \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_SLEEP_WHEN_IDLE=1 \
      --entrypoint vllm vllm-node-aug serve Qwen/Qwen3.6-35B-A3B-FP8 --host 127.0.0.1 --port "$PORT" \
      --max-model-len 262144 --gpu-memory-utilization "$mem" --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml --reasoning-parser qwen3 --kv-cache-dtype fp8 --load-format fastsafetensors \
      --attention-backend flashinfer --enable-prefix-caching --chat-template /workspace/tmpl.jinja -tp 1 \
      --generation-config auto --override-generation-config '{"presence_penalty":1.0}' \
      --max-num-batched-tokens 65536 "$@" ;;
  q4fp8)
    docker run "${common[@]}" "${q4env[@]}" vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B-FP8 "${q4flags[@]}" "$@" ;;
  q4nvfp4)
    docker run "${common[@]}" "${q4env[@]}" "$Q4_IMAGE" RadixArk/Qwen4-35B-A3B-NVFP4 \
      "${q4flags[@]}" "$@" ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
echo "$(date -Is) started $name (gpu-mem $mem), waiting for /health"
t0=$(date +%s)
until curl -sf -m 5 "127.0.0.1:$PORT/health" >/dev/null; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" != true ]; then
    echo "$(date -Is) $name DIED during startup:"; docker logs "$name" 2>&1 | grep -vE "^\s*$" | tail -120; exit 1
  fi
  sleep 10
done
echo "$(date -Is) $name healthy after $(( $(date +%s) - t0 )) s"
docker logs "$name" 2>&1 | grep -E -i "KV cache|maximum concurrency|GiB|engram|speculative" | tail -12
