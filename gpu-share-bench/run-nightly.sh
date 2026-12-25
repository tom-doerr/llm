#!/bin/bash
# run-nightly.sh   (spark-3, inside a gpu-run claim) decode-step time: day-0 image, nightly, nightly + ReplaySSM
set -uo pipefail
. "$HOME/gpu-share-bench/lib.sh"
B=$HOME/gpu-share-bench Q=$HOME/qwen4-bench N=vllm/vllm-openai:nightly-82b5942db880fba1fd35c972430a595aee493556
stop() { docker stop -t 30 q4b-q4nvfp4 >/dev/null 2>&1 || true; docker rm q4b-q4nvfp4 >/dev/null 2>&1 || true; }
trap stop EXIT; stop
export EXTRA_DOCKER="-e VLLM_SERVER_DEV_MODE=1" LMHEAD_Q=nvfp4 CELLS=${CELLS:-1x500,64x6000,32x6000,64x6000}
# the context-retry patch for the nightly's own gpu_worker.py
P=$Q/patches/ctx-retry-nightly; mkdir -p "$P/vllm/v1/worker"
docker run --rm --entrypoint bash $N -c 'cat $(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").submodule_search_locations[0])")/v1/worker/gpu_worker.py' > /tmp/gw.py
python3 "$B/patch_ctx.py" "$Q/patches/ctx-retry/vllm/v1/worker/gpu_worker.py" /tmp/gw.py "$P/vllm/v1/worker/gpu_worker.py" || exit 1
for arm in ${ARMS:-nightly replayssm day0}; do
  a=(); case $arm in
    day0) export Q4_IMAGE=vllm/vllm-openai:qwen4 PATCH_DIR=$Q/patches/ctx-retry ;;
    nightly) export Q4_IMAGE=$N PATCH_DIR=$P ;;
    replayssm) export Q4_IMAGE=$N PATCH_DIR=$P; a=(--use-replayssm) ;;
  esac
  stop; echo "$(date -Is) == $arm"
  "$Q/arm.sh" q4nvfp4 0.30 --max-num-batched-tokens 16384 --kv-cache-memory-bytes 20G "${a[@]}" 2>&1 | grep -aE "healthy|KV cache size|DIED|Error" | cut -c1-260
  python3 "$B/step_probe.py" "$B/results/nightly-$arm.jsonl" none
done
echo "$(date -Is) nightly DONE"
