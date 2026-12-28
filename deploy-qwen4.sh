#!/bin/bash
# Deploy RadixArk/Qwen4-35B-A3B-NVFP4 single-node (TP=1) on spark-2, on the day-0 vllm/vllm-openai:qwen4 image.
# Production since Dec 15 2026 (Tom's go), replacing deploy.sh (Qwen3.6-35B-A3B-FP8). Served ONLY under its own id
# (Tom: no alias for the old id; services log the model they use, an alias would falsify that). Measured Dec 9 on spark-3 (notes/2026-12-09-qwen4-fp8-kv-offload-research.md):
# at 0.55: 2.89M KV tokens, +28-35 % requests/h and +60 % output tok/s vs Qwen3.6, MMLU-Pro 79.7 vs 77.2, vision OK.
# Clients:   http://spark-2:8000/v1 = llm-router (nas-infra services/llm-router, docker on spark-2, since Dec 17
#            2026), which forwards to this vLLM on :8001 (VLLM_PORT). A redeploy DRAINS it in the router first
#            (no new requests, up to DRAIN_WAIT s for the running ones; new ones are HELD, not refused), then
#            re-enables it right after removing the container, so the router holds requests until the new server
#            is healthy and serves the right model. DRAIN_WAIT=0 skips the wait (the watchdog: a dead server).
# Usage: ./deploy-qwen4.sh            start (replaces the container vllm_node, waits for /health)
#        ./deploy-qwen4.sh check      preflight only: image + weights on spark-2, prints the command, starts nothing
#        ./deploy-qwen4.sh stop
# Env:   GPU_MEM=0.55   --gpu-memory-utilization. 0.55 holds about the KV cache Qwen3.6 has at 0.65 (2.89M tokens
#                       measured) with ~12 GB more free on spark-2; NVFP4 weights are 25 GiB vs 34.5.
#        KVOBS=1        kvobs (nas-infra services/vllm-kvobs): engine plugin + middleware. Needs the Python API
#                       server, so it cannot combine with RUST_FRONTEND=1.
#        RUST_FRONTEND=0  1 = the Rust API server the Dec 9 benchmark ran with (requires KVOBS=0).
#        METRICS=1      observability (Dec 16, user: "improve the logging"): KV residency metrics (1 % of blocks
#                       sampled: block lifetime, idle time before eviction, reuse gaps), CUDA-graph and MFU metrics,
#                       per-step iteration log lines (prefill/decode requests + tokens, GPU ms), and
#                       usage.prompt_tokens_details.cached_tokens in responses. Overhead measured on spark-3 first.
#                       The container log rotates (5 x 100 MB): iteration lines are ~3/s.
#        EXTRA_VLLM_ARGS='...'  appended last (vLLM takes the LAST value of a repeated flag).
#        SPEC_JSON='{...}'  speculative config for a production test window (default: MTP 1). A watchdog redeploy
#                       does not set it, so a crash falls back to the default configuration.
#        KV_GIB=36      fixed KV cache size (--kv-cache-memory-bytes; default 36 since Dec 19, user), so it no longer
#                       depends on what else uses spark-2's memory at startup (Dec 1-18, sized from GPU_MEM 0.55: 1.90M-
#                       3.60M tokens). FP8 KV ~13 KiB/token: 36 GiB ~ 2.9M tokens. A fixed size turns OFF this build's
#                       extensible (lazily committed) KV cache, so the whole size is taken at startup; too little free
#                       memory = the start FAILS (loud). KV_GIB= (empty) = sized from GPU_MEM as before.
#        MAX_LEN=1048576  --max-model-len (Qwen4's native context, config max_position_embeddings; 262144 until Dec 19).
#        SOLO=1         solo scheduling (Dec 18, Tom's go; ~/git/agent_private/vllm_solo/): image qwen4-solo = qwen4 + a
#                       scheduler patch (requests with priority <= -10 or vllm_xargs.solo get a share of the GPU's time in
#                       steps of their own, others paused not preempted; since Dec 28 the share falls with the age of the
#                       user's message, 90 % -> 25 %; before: alone for <= 300 s), control API GET/POST :8001/solo, rules
#                       ~/git/agent_private/vllm_solo/rules.yaml -> spark-2 ~/.cache/vllm/solo/rules.yaml (re-read live).
#                       SOLO=0 = the original image without it (rollback: also edit the default here, or the watchdog
#                       redeploys SOLO=1).
#        ENCODER_CACHE=262144  tokens of encoded pictures kept for reuse (--encoder-cache-size; Dec 28, Tom). vLLM's own
#                       value is max-num-batched-tokens = 16,384 = one 12 MP photo, so a chat with 4 photos encoded all of
#                       them again on every turn (~5.8 s each). ~4 KB a token = ~1 GiB; the batch encodes ~140k tokens/h, so
#                       a photo stays for over an hour. Pictures stay in memory only.
#        LABEL='why'    recorded in qwen4-bench/prod-deploys.jsonl (every deploy appends one line there: times,
#                       label, ~/llm git rev, image id, model rev, KV size, full command), so production metrics can
#                       be split by configuration window. The watchdog's redeploys appear with LABEL unset.
# Rollback: ./deploy.sh --no-build (Qwen3.6, ~3 min).
set -euo pipefail
cd "$(dirname "$0")"
SOLO="${SOLO:-1}"
if [ "$SOLO" = 1 ]; then IMAGE=vllm/vllm-openai:qwen4-solo; else IMAGE=vllm/vllm-openai:qwen4; fi
MODEL=RadixArk/Qwen4-35B-A3B-NVFP4
MODEL_REV=b5e5f103                     # the revision benchmarked Dec 9 (snapshot dir prefix)
GPU_MEM="${GPU_MEM:-0.55}"
KV_GIB="${KV_GIB-36}"
MAX_LEN="${MAX_LEN:-1048576}"
KVOBS="${KVOBS:-1}"
RUST_FRONTEND="${RUST_FRONTEND:-0}"
METRICS="${METRICS:-1}"   # spark-3 check Dec 16: no overhead within noise (40.3 vs 40.9 tok/s single stream)
NAME=vllm_node                         # same name as deploy.sh: watchdog, monitor and crash-log tools use it
VLLM_PORT="${VLLM_PORT:-8001}"         # behind llm-router since Dec 17 2026 (it holds :8000)
DRAIN_WAIT="${DRAIN_WAIT:-300}"
ENCODER_CACHE="${ENCODER_CACHE:-262144}"
ROUTER_INSTANCE=spark2                 # this server's name in the router's router.yaml

router() {  # router drain|enable: no-op when the router container is not running
    ssh spark-2 "docker ps -q -f name=^llm-router\$ | grep -q . || exit 0
      case $1 in
        drain)  docker exec llm-router python3 /app/llm-router-ctl drain $ROUTER_INSTANCE --wait $DRAIN_WAIT ;;
        enable) docker exec llm-router python3 /app/llm-router-ctl enable $ROUTER_INSTANCE ;;
      esac" || echo "router $1: in-flight requests remain (they are cut off)" >&2
}
remove_container() {  # drain, remove, re-enable (the router then holds requests until the new server is healthy)
    [ -n "$(ssh spark-2 "docker ps -q -f name=^$NAME\$")" ] && router drain
    ssh spark-2 "docker rm -f $NAME 2>/dev/null" || true
    router enable >/dev/null
}

if [ "${1:-}" = stop ]; then
    remove_container
    echo "Stopped (the router holds requests until a server is back)."; exit 0
fi
if [ "$KVOBS" = 1 ] && [ "$RUST_FRONTEND" = 1 ]; then
    echo "KVOBS=1 needs the Python API server (its middleware); use RUST_FRONTEND=1 only with KVOBS=0" >&2; exit 1
fi

if [ "$SOLO" = 1 ] && [ "$METRICS" != 1 ]; then
    echo "SOLO=1 needs METRICS=1: the share of prioritized requests is kept with vLLM's GPU time per step" >&2; exit 1
fi

# Preflight: never stop the running server for a start that cannot work.
ssh spark-2 "docker image inspect $IMAGE >/dev/null" \
    || { echo "spark-2 has no $IMAGE (copy: docker save on spark-3 | ssh spark-2 docker load)" >&2; exit 1; }
snap=$(ssh spark-2 "ls -d ~/.cache/huggingface/hub/models--${MODEL/\//--}/snapshots/${MODEL_REV}* 2>/dev/null | head -1")
[ -n "$snap" ] || { echo "spark-2 has no $MODEL snapshot $MODEL_REV" >&2; exit 1; }
ssh spark-2 "test \"\$(cat ~/.cache/huggingface/hub/models--${MODEL/\//--}/refs/main)\" = \"$(basename "$snap")\"" \
    || { echo "spark-2: refs/main of $MODEL does not name $(basename "$snap") (HF_HUB_OFFLINE resolves through it)" >&2; exit 1; }
nshards=$(ssh spark-2 "ls $snap/*.safetensors | wc -l")
[ "$nshards" = 11 ] || { echo "spark-2: $snap has $nshards of 11 safetensors shards" >&2; exit 1; }

# NUMPY_MADVISE_HUGEPAGE=0 (Dec 28): spark-2 has no free 2 MB blocks, so every huge-page fault of a big array compacts
# memory first: preparing one 12 MP photo took 3.9 + 3.8 s, without them 0.6-2.2 + 0.1-0.3 s.
ENV_ARGS="-e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e NUMPY_MADVISE_HUGEPAGE=0"
KVOBS_ARGS=""
if [ "$KVOBS" = 1 ]; then
    KVOBS_SRC="$HOME/git/private/nas-infra/services/vllm-kvobs/plugin"
    [ -f "$KVOBS_SRC/kvobs/middleware.py" ] || { echo "KVOBS=1 but no plugin at $KVOBS_SRC (KVOBS=0 deploys without it)" >&2; exit 1; }
    ENV_ARGS="$ENV_ARGS -e PYTHONPATH=/root/.cache/vllm/kvobs"
    KVOBS_ARGS="--middleware kvobs.middleware.KVObsMiddleware"
fi
[ "$RUST_FRONTEND" = 1 ] && ENV_ARGS="$ENV_ARGS -e VLLM_USE_RUST_FRONTEND=1"
KV_ARGS=""
[ -n "${KV_GIB:-}" ] && KV_ARGS="--kv-cache-memory-bytes ${KV_GIB}G"
SOLO_ARGS=""
if [ "$SOLO" = 1 ]; then
    SOLO_RULES="$HOME/git/agent_private/vllm_solo/rules.yaml"
    [ -f "$SOLO_RULES" ] || { echo "SOLO=1 but no $SOLO_RULES (SOLO=0 deploys without it)" >&2; exit 1; }
    ENV_ARGS="$ENV_ARGS -e VLLM_SOLO_RULES=/root/.cache/vllm/solo/rules.yaml"
    SOLO_ARGS="--middleware vllm_solo_middleware.SoloMiddleware"
fi
METRICS_ARGS=""
[ "$METRICS" = 1 ] && METRICS_ARGS="--kv-cache-metrics --cudagraph-metrics --enable-mfu-metrics \
  --enable-logging-iteration-details --enable-prompt-tokens-details"

# No --reasoning-effort-map (measured Dec 15 on spark-2): Qwen4's encoder takes efforts xhigh/high/low/off only,
# and vLLM sets enable_thinking = (effort != "none") AFTER any map, so "none" -> "off" gives the contradictory pair
# (enable_thinking=True, off) = 400. A client that wants no thinking sends chat_template_kwargs enable_thinking false;
# none/minimal/medium/max fail loudly with a 400 (Tom: never log one effort while another runs).
# draft_lm_head_quantization nvfp4 since Dec 16 (lossless: only the drafter's proposals change, the target verifies
# every token; single stream +15-30 %, c64 replay +5 %, ran 2 h in production windows W1/W5; notes/2026-12-16-qwen4-tuning.md)
SPEC_DEFAULT='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
SPEC="${SPEC_JSON:-$SPEC_DEFAULT}"   # SPEC_JSON: a production test window (Dec 16); the watchdog never sets it
# --max-num-batched-tokens 16384: with MTP the image otherwise drops the step budget to 2048 (measured Dec 9).
# --kv-cache-dtype fp8: an nvfp4 KV cache fails on SM121. Engram disk_offload: the 20.5 GB n-gram table stays in
# the checkpoint files (page cache), read per step, instead of a pinned host copy.
CMD="docker run -d --name $NAME --gpus all --ipc host --network host --shm-size 16g \
  --ulimit nofile=1048576:1048576 --log-opt max-size=100m --log-opt max-file=5 \
  -v /home/tom/.cache/huggingface:/root/.cache/huggingface -v /home/tom/.cache/vllm:/root/.cache/vllm \
  $ENV_ARGS $IMAGE $MODEL --served-model-name $MODEL \
  --host 0.0.0.0 --port $VLLM_PORT --trust-remote-code --tensor-parallel-size 1 --max-model-len $MAX_LEN \
  --gpu-memory-utilization $GPU_MEM --enable-prefix-caching --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 --disable-flashinfer-autotune \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --engram-config '{\"disk_offload\": true}' --speculative-config '$SPEC' \
  --max-num-batched-tokens 16384 --encoder-cache-size $ENCODER_CACHE --generation-config auto \
  $KV_ARGS $KVOBS_ARGS $SOLO_ARGS $METRICS_ARGS ${EXTRA_VLLM_ARGS:-}"

if [ "${1:-}" = check ]; then
    echo "preflight OK: $IMAGE and $MODEL ($(basename "$snap"), $nshards shards) on spark-2"
    echo "would run on spark-2:"; echo "$CMD"; exit 0
fi

[ "$KVOBS" = 1 ] && rsync -a --delete "$KVOBS_SRC/" spark-2:.cache/vllm/kvobs/
[ "$SOLO" = 1 ] && ssh spark-2 "mkdir -p ~/.cache/vllm/solo" && scp -q "$SOLO_RULES" spark-2:.cache/vllm/solo/rules.yaml
remove_container
ssh spark-2 "$CMD" >/dev/null
echo "$(date -Is) started $MODEL on spark-2 (gpu-mem $GPU_MEM, kvobs $KVOBS, rust frontend $RUST_FRONTEND)"
t0=$(date +%s)
until curl -sf -m 5 http://192.168.110.2:$VLLM_PORT/health >/dev/null; do
    if [ "$(ssh spark-2 "docker inspect -f '{{.State.Running}}' $NAME" 2>/dev/null)" != true ]; then
        echo "$(date -Is) $NAME DIED during startup (rollback: ./deploy.sh --no-build):" >&2
        ssh spark-2 "docker logs --tail 40 $NAME" >&2; exit 1
    fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { echo "not healthy after 1800 s" >&2; exit 1; }
    sleep 10
done
echo "$(date -Is) healthy after $(( $(date +%s) - t0 )) s"
DEPLOY_LOG="$(pwd)/qwen4-bench/prod-deploys.jsonl"
python3 - "$DEPLOY_LOG" "$t0" "${LABEL:-}" "$CMD" \
  "$(git rev-parse --short HEAD)$(git diff --quiet -- deploy-qwen4.sh || echo -dirty)" \
  "$(ssh spark-2 "docker inspect -f '{{.Image}}' $NAME")" "$(basename "$snap")" \
  "$(ssh spark-2 "docker logs $NAME 2>&1" | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1)" <<'PY'
import json, sys, datetime as dt
log, t0, label, cmd, rev, image, model_rev, kv = sys.argv[1:]
utc = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="seconds")
open(log, "a").write(json.dumps({"start": utc(int(t0)), "healthy": utc(dt.datetime.now().timestamp()),
    "label": label or "(none: watchdog or unlabelled)", "llm_rev": rev, "image": image, "model_rev": model_rev,
    "kv": kv, "cmd": " ".join(cmd.split())}) + "\n")
PY
echo "recorded in $DEPLOY_LOG"
ssh spark-2 "docker logs $NAME 2>&1" | grep -E -i "KV cache|maximum concurrency|engram|speculative" | tail -6
echo "API (clients, via llm-router): http://spark-2:8000/v1   vLLM direct: http://192.168.110.2:$VLLM_PORT/v1"
echo "Logs: ssh spark-2 'docker logs -f $NAME'"
