#!/bin/bash
# run-vllm-corun.sh MODE...   (spark-3, inside a gpu-run claim; as a systemd-run --user unit)
# Production's Qwen4 server under a replay of production requests, next to a steady diffusion load, per sharing MODE:
#   ts        vLLM and the DiT are clients of two DIFFERENT MPS servers: the driver time-slices them like plain
#             processes, but neither needs a new GPU context (impossible on fragmented memory, see mps-up.sh)
#   mps:P     both on the SAME server (concurrent kernels), vLLM limited to P % of the SMs; the DiT unlimited, at each
#             of $PCTS %, and (P = 100) at low client priority
# Needs gsb-mpsA and gsb-mpsB (mps-up.sh A B). Phases per server start: replay alone, DiT alone, both. The prefix cache
# is reset before every phase (same requests each time). One line per phase in results/vllm-corun.jsonl.
set -euo pipefail
# MPS clients must load the HOST's libcuda (580, same as the MPS server): the images put a newer forward-compat one
# first (vLLM 595, PyTorch 590), and a client with it hangs in the MPS handshake (checked Dec 25).
. "$HOME/gpu-share-bench/lib.sh"
B=$HOME/gpu-share-bench Q=$HOME/qwen4-bench R=$HOME/gpu-share-bench/results MODEL=RadixArk/Qwen4-35B-A3B-NVFP4
CONC=${CONC:-24} WARM=${WARM:-75} DUR=${DUR:-240} PCTS=${PCTS:-"60 40"} KV=${KV:-12G}
TORCH=nvcr.io/nvidia/pytorch:26.01-py3
mkdir -p "$R" "$B/mps/pipe" "$B/mps/log"
quiet_rm() { docker stop -t 60 "$1" >/dev/null 2>&1 || true; docker rm "$1" >/dev/null 2>&1 || true; }
cleanup() { quiet_rm gsb-dit; quiet_rm q4b-q4nvfp4; }
trap cleanup EXIT; cleanup
mps_args() { echo "-v $B/mps$1:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps/pipe -e CUDA_MPS_LOG_DIRECTORY=/mps/log -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"; }
start_dit() {  # start_dit SHARING [PCT] [lowprio]
  local a srv=A; [ "$1" = ts ] && srv=B; read -ra a <<<"$(mps_args $srv)"
  [ -n "${2:-}" ] && a+=(-e "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$2"); [ "${3:-}" = lowprio ] && a+=(-e CUDA_MPS_CLIENT_PRIORITY=1)
  quiet_rm gsb-dit; : > "$R/dit.jsonl"
  docker run -d --name gsb-dit --entrypoint python3 --gpus all --ipc host "${a[@]}" -v "$B:/bench" "$TORCH" \
    /bench/dit_load.py /bench/results/dit.jsonl >/dev/null
  timeout 180 bash -c 'until docker logs gsb-dit 2>&1 | grep -q "dit_load running"; do sleep 2; done' ||
    { docker logs --tail 15 gsb-dit; return 1; }
}
phase() {  # phase MODE LABEL replay|idle    (scores the DiT steps and the replay over the same window)
  curl -sf -X POST http://127.0.0.1:8100/reset_prefix_cache >/dev/null
  local t0 out="$R/replay-$1-$2.jsonl"; t0=$(date +%s)
  if [ "$3" = replay ]; then
    python3 "$Q/replay.py" "$Q/data/workload.jsonl" "$out" --url http://127.0.0.1:8100 --model "$MODEL" \
      --concurrency "$CONC" --warmup "$WARM" --duration "$DUR" >/dev/null
  else rm -f "$out"; sleep $((WARM + 60)); fi
  python3 "$B/score.py" "$1" "$2" "$t0" "$WARM" "$out" "$R/dit.jsonl" | tee -a "$R/vllm-corun.jsonl"
}
for spec in "$@"; do
  mode=${spec%%:*} vpct=${spec#*:}; name=$mode; [ "$mode" = mps ] && name="mps-vllm$vpct"
  [ "$mode" = ts ] && vpct=100
  extra="-e VLLM_SERVER_DEV_MODE=1 $(mps_args A) -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$vpct"
  echo "$(date -Is) == $name: starting the server"
  export EXTRA_DOCKER="$extra" LMHEAD_Q=nvfp4
  retry "$Q/arm.sh" q4nvfp4 0.30 --max-num-batched-tokens 16384 --kv-cache-memory-bytes "$KV"
  : > "$R/dit.jsonl"
  phase "$name" warmup replay >/dev/null
  phase "$name" vllm-alone replay
  retry start_dit "$mode"; [ "$vpct" = 100 ] && phase "$name" dit-alone idle; phase "$name" both replay; quiet_rm gsb-dit
  if [ "$mode" = mps ]; then
    for p in $PCTS; do
      retry start_dit mps "$p"; [ "$vpct" = 100 ] && phase "$name" "dit$p-alone" idle; phase "$name" "both-dit$p" replay; quiet_rm gsb-dit
    done
    if [ "$vpct" = 100 ]; then retry start_dit mps "" lowprio; phase "$name" both-ditlowprio replay; quiet_rm gsb-dit; fi
  fi
  : > "$R/dit.jsonl"; phase "$name" vllm-alone-again replay
  quiet_rm q4b-q4nvfp4   # a clean stop: killing an MPS client mid-kernel breaks its server
done
echo "$(date -Is) vllm-corun DONE"
