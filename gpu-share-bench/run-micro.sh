#!/bin/bash
# run-micro.sh   (spark-3, inside a gpu-run claim) the co-run matrix with its own MPS daemon
set -euo pipefail
B=$HOME/gpu-share-bench; mkdir -p "$B/mps/pipe" "$B/mps/log" "$B/results"
MPS_IMAGE=$(docker inspect cuda-mps --format '{{.Image}}')
cleanup() {  # "|| true": nothing to remove on a first run
  docker stop -t 60 gsb-micro >/dev/null 2>&1 || true; docker rm gsb-micro >/dev/null 2>&1 || true
  docker stop -t 30 gsb-mps >/dev/null 2>&1 || true; docker rm gsb-mps >/dev/null 2>&1 || true
}
trap cleanup EXIT; cleanup
docker run -d --name gsb-mps --entrypoint nvidia-cuda-mps-control --gpus all --ipc host -v "$B/mps:/mps" -e CUDA_MPS_PIPE_DIRECTORY=/mps/pipe \
  -e CUDA_MPS_LOG_DIRECTORY=/mps/log "$MPS_IMAGE" -f >/dev/null
sleep 3; [ "$(docker inspect -f '{{.State.Running}}' gsb-mps)" = true ] || { docker logs gsb-mps; exit 1; }
# The host's libcuda, not the image's forward-compat one (590): MPS clients with a newer libcuda than the 580 server
# hang in the handshake (vLLM's image with 595: every time; this image: the first client, 95 s).
LDP=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib
docker run --name gsb-micro --entrypoint python3 --gpus all --ipc host -v "$B:/bench" -e LD_LIBRARY_PATH="$LDP" -e MATRIX="${MATRIX:-}" -e MPS_PIPE=/bench/mps/pipe -e MPS_LOG=/bench/mps/log \
  nvcr.io/nvidia/pytorch:26.01-py3 /bench/corun.py "/bench/results/micro-$(date +%m%d-%H%M).jsonl"
