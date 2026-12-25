#!/bin/bash
# mps-up.sh A|B...   start the benchmark's own MPS servers gsb-mpsA / gsb-mpsB and wait until each holds a GPU context.
# On a fragmented GB10 only a NEW context needs a contiguous block; clients of a running server need none. Two servers:
# clients of the same one run concurrently (MPS), clients of different ones are time-sliced like plain processes.
set -uo pipefail
IMG=$(docker inspect cuda-mps --format '{{.Image}}')
for s in "$@"; do
  D=$HOME/gpu-share-bench/mps$s; mkdir -p "$D/pipe" "$D/log"
  docker rm -f "gsb-mps$s" >/dev/null 2>&1
  docker run -d --name "gsb-mps$s" --entrypoint nvidia-cuda-mps-control --gpus all --ipc host -v "$D:/mps" \
    -e CUDA_MPS_PIPE_DIRECTORY=/mps/pipe -e CUDA_MPS_LOG_DIRECTORY=/mps/log "$IMG" -f >/dev/null
  sleep 2; ok=
  for i in $(seq "${TRIES:-25}"); do
    python3 "$HOME/gpu-share-bench/compact.py" 1 &
    docker exec "gsb-mps$s" bash -c 'echo "start_server -uid 0" | nvidia-cuda-mps-control' >/dev/null 2>&1; wait; sleep 1
    if [ -n "$(docker exec "gsb-mps$s" bash -c 'echo get_server_list | nvidia-cuda-mps-control')" ]; then ok=1; break; fi
  done
  [ -n "$ok" ] && echo "gsb-mps$s up after $i tries" || { echo "gsb-mps$s: no context after $i tries"; docker logs --tail 4 "gsb-mps$s" 2>&1 | cut -c1-200; }
done
