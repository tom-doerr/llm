# lib.sh: retry CMD...   run CMD while compact.py keeps contiguous blocks available; up to 4 attempts
retry() {
  local i pid rc
  for i in 1 2 3 4; do
    python3 "$HOME/gpu-share-bench/compact.py" 6 240 & pid=$!
    rc=0; "$@" || rc=$?
    kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
    [ $rc = 0 ] && return 0
    echo "attempt $i failed: $1"; sleep 3
  done
  return 1
}
