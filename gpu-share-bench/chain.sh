#!/bin/bash
# chain.sh BLOCK...   run the blocks one after the other; a failed block does not stop the next one
B=$HOME/gpu-share-bench
for b in "$@"; do
  case $b in
    ts|mps:*) DUR=100 WARM=50 PCTS="75 50" "$B/run-vllm-corun.sh" "$b" ;;
    profile) "$B/run-profile.sh" ;;
    chunk) "$B/run-chunk.sh" ;;
    *) echo "unknown block $b"; false ;;
  esac
  echo "$(date -Is) block $b exit $?"
done
echo "$(date -Is) CHAIN DONE"
