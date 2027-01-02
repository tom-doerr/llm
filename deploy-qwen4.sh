#!/bin/bash
# Deploy RadixArk/Qwen4-35B-A3B-NVFP4 as ONE engine over spark-2 + spark-3 (NODES=2, tensor parallel 2, the default since Dec 31
# 2026) or on spark-2 alone (NODES=1), on the day-0 vllm/vllm-openai:qwen4 image.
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
#        PROMPT_PIECE=2176  a step reads at most this many tokens of ONE prompt (--long-prefill-token-threshold; Jan 2, Tom: shorter
#                       pauses for a little output). A step writes one token for everybody: while it reads 15,232 tokens of one
#                       long prompt all others wait 3.2 s, with pieces of 2,176 they wait 0.5 s. Our load, simulated: p99 wait
#                       3.0 -> 1.0 s for 1.2-1.5 % output; the test of Dec 25 measured 1.2 s and 5 % (runs of one setting
#                       differed by 3-6 %). 2,176 = one KV block of this model with these settings: recurrent states are kept
#                       only at block borders. The script compares it with the block size the started server reports.
#                       No limit for pictures: each is still encoded whole (12 MP: a step of ~3.5 s, before ~5.5) and then read
#                       in pieces, any number per prompt (checked with the real scheduler; four 12 MP photos read in pieces
#                       on the two Sparks: every number right). A limit for the whole step
#                       (--max-num-batched-tokens 2432) would let short prompts wait behind long ones (first token p95
#                       4 -> 17 s). Requests with priority -10 that run alone are read as before. 0 = off.
#        OPEN_ROUTER=0  the router keeps holding requests after the start (it does so up to 2 h), to measure the new server alone on
#                       :8001 first. Open it: docker exec llm-router python3 /app/llm-router-ctl enable spark2 (on spark-2).
#        LABEL='why'    recorded in qwen4-bench/prod-deploys.jsonl (every deploy appends one line there: times,
#                       label, ~/llm git rev, image id, model rev, KV size, full command), so production metrics can
#                       be split by configuration window. The watchdog's redeploys appear with LABEL unset.
#        NODES=2        (default) ONE engine split over spark-2 (rank 0 + API) and spark-3 (rank 1), tensor parallel 2 (Dec 31, Tom: more
#                       KV cache, faster answers; rendering only on spark-1). KV_GIB is the sum of both machines. The unit
#                       vllm-spark3-hold on spark-1 keeps the renderers off spark-3. Both parts live and die together: the
#                       watchdog starts both again, or spark-2 alone (NODES=1, with an alert) when spark-3 is gone.
#                       What the settings below come from: notes/2026-12-31-split-over-hosts.md.
# Rollback: NODES=1 ./deploy-qwen4.sh (for good: edit the default below too, or the watchdog goes back to both machines);
#           ./deploy.sh --no-build (Qwen3.6, ~3 min).
set -euo pipefail
cd "$(dirname "$0")"
# One deploy at a time. The watchdog looks at this lock: while a deploy runs, a missing server is no failure (Dec 31). The lock ends with
# this script (flock -o: no child holds it).
LOCK="$HOME/.cache/vllm-deploy.lock"
if [ "${1:-}" != check ] && [ "${DEPLOY_LOCKED:-}" != 1 ]; then
    rc=0; flock -n -o -E 75 "$LOCK" env DEPLOY_LOCKED=1 bash "$PWD/$(basename "$0")" "$@" || rc=$?
    [ $rc != 75 ] || echo "another deploy is running ($LOCK)" >&2
    exit $rc
fi
SOLO="${SOLO:-1}"
if [ "$SOLO" = 1 ]; then IMAGE=vllm/vllm-openai:qwen4-solo; else IMAGE=vllm/vllm-openai:qwen4; fi
MODEL=RadixArk/Qwen4-35B-A3B-NVFP4
MODEL_REV=b5e5f103                     # the revision benchmarked Dec 9 (snapshot dir prefix)
NODES="${NODES:-2}"
case "$NODES" in
    1) HOSTS="spark-2"; GPU_MEM="${GPU_MEM:-0.55}"; KV_GIB="${KV_GIB-36}" ;;
    # the KV size is fixed, so vLLM's fraction only decides whether it refuses to start on a full machine: 0.05 = never
    2) HOSTS="spark-2 spark-3"; GPU_MEM="${GPU_MEM:-0.05}"; KV_GIB="${KV_GIB-84}"
       [ "${KV_GIB:-0}" -gt 0 ] || { echo "NODES=2 needs KV_GIB (both machines together)" >&2; exit 1; } ;;
    *) echo "NODES=1 or 2, not $NODES" >&2; exit 1 ;;
esac
HOLD=vllm-spark3-hold.service          # user unit on spark-1: keeps the renderers off spark-3
MAX_LEN="${MAX_LEN:-1048576}"
KVOBS="${KVOBS:-1}"
RUST_FRONTEND="${RUST_FRONTEND:-0}"
METRICS="${METRICS:-1}"   # spark-3 check Dec 16: no overhead within noise (40.3 vs 40.9 tok/s single stream)
NAME=vllm_node                         # same name as deploy.sh: watchdog, monitor and crash-log tools use it
VLLM_PORT="${VLLM_PORT:-8001}"         # behind llm-router since Dec 17 2026 (it holds :8000)
DRAIN_WAIT="${DRAIN_WAIT:-300}"
OPEN_ROUTER="${OPEN_ROUTER:-1}"
ENCODER_CACHE="${ENCODER_CACHE:-262144}"
PROMPT_PIECE="${PROMPT_PIECE:-2176}"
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
    # a second half that spark-3 may still hold (gone with spark-3 itself: nothing to remove)
    ssh -o ConnectTimeout=10 spark-3 "docker rm -f $NAME 2>/dev/null" || true
    [ "$OPEN_ROUTER" != 1 ] || router enable >/dev/null
}

if [ "${1:-}" = stop ]; then
    remove_container
    systemctl --user stop $HOLD
    echo "Stopped (the router holds requests until a server is back)."; exit 0
fi
if [ "$KVOBS" = 1 ] && [ "$RUST_FRONTEND" = 1 ]; then
    echo "KVOBS=1 needs the Python API server (its middleware); use RUST_FRONTEND=1 only with KVOBS=0" >&2; exit 1
fi

if [ "$SOLO" = 1 ] && [ "$METRICS" != 1 ]; then
    echo "SOLO=1 needs METRICS=1: the share of prioritized requests is kept with vLLM's GPU time per step" >&2; exit 1
fi

# Preflight: never stop the running server for a start that cannot work.
VPKG=/usr/local/lib/python3.14/dist-packages/vllm      # in the image
PATCH=qwen4-bench/patches/ctx-retry/vllm/v1/worker/gpu_worker.py      # NODES=2: a rank waits for contiguous memory instead of dying
image_ids=""
for h in $HOSTS; do
    id=$(ssh -o ConnectTimeout=10 $h "docker image inspect -f '{{.Id}}' $IMAGE") || { echo "$h does not answer or has no $IMAGE (build it there: agent_private vllm_solo/Dockerfile)" >&2; exit 1; }
    image_ids="$image_ids $h=$id"
    snap=$(ssh $h "ls -d ~/.cache/huggingface/hub/models--${MODEL/\//--}/snapshots/${MODEL_REV}* 2>/dev/null | head -1")
    [ -n "$snap" ] || { echo "$h has no $MODEL snapshot $MODEL_REV" >&2; exit 1; }
    ssh $h "test \"\$(cat ~/.cache/huggingface/hub/models--${MODEL/\//--}/refs/main)\" = \"$(basename "$snap")\"" \
        || { echo "$h: refs/main of $MODEL does not name $(basename "$snap") (HF_HUB_OFFLINE resolves through it)" >&2; exit 1; }
    nshards=$(ssh $h "find -L $snap -name '*.safetensors' -type f -size +100M | wc -l")     # a link without its file is no shard
    [ "$nshards" = 11 ] || { echo "$h: $snap has $nshards of 11 safetensors shards" >&2; exit 1; }
done
if [ "$NODES" = 2 ]; then
    # the images are built on each machine, so their ids differ: compare what the ranks run
    code() { ssh $1 "docker run --rm --entrypoint sh $IMAGE -c 'cd $VPKG && find . -name \"*.py\" -type f | sort > /tmp/f && xargs cat < /tmp/f | sha256sum | cut -c1-16 && wc -l < /tmp/f'" | xargs; }
    c2=$(code spark-2) c3=$(code spark-3)
    [ "${c2#* }" -gt 1000 ] && [ "$c2" = "$c3" ] || { echo "$IMAGE holds different code on spark-2 and spark-3 (sha256, files): '$c2' '$c3'" >&2; exit 1; }
    [ -f "$PATCH" ] || { echo "no $PATCH" >&2; exit 1; }
    ssh spark-2 "ping -c1 -W2 -I 192.168.100.10 192.168.100.11 && ping -c1 -W2 -I 192.168.101.10 192.168.101.11" >/dev/null \
        || { echo "the direct cable between spark-2 and spark-3 does not answer on both halves" >&2; exit 1; }
fi

# NUMPY_MADVISE_HUGEPAGE=0 (Dec 28): spark-2 has no free 2 MB blocks, so every huge-page fault of a big array compacts
# memory first: preparing one 12 MP photo took 3.9 + 3.8 s, without them 0.6-2.2 + 0.1-0.3 s.
# TRITON_CACHE_DIR, and the flashinfer folder mounted below (Dec 31): kernels compiled once stay on the disk; without them every new
# container compiled them again, partly during its first requests (10-16 s for one step).
ENV_ARGS="-e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e NUMPY_MADVISE_HUGEPAGE=0 -e TRITON_CACHE_DIR=/root/.cache/vllm/triton"
KVOBS_ARGS="" FRONT_ENV=""     # FRONT_ENV: only for the part with the API and the scheduler (rank 0)
if [ "$KVOBS" = 1 ]; then
    KVOBS_SRC="$HOME/git/private/nas-infra/services/vllm-kvobs/plugin"
    [ -f "$KVOBS_SRC/kvobs/middleware.py" ] || { echo "KVOBS=1 but no plugin at $KVOBS_SRC (KVOBS=0 deploys without it)" >&2; exit 1; }
    FRONT_ENV="-e PYTHONPATH=/root/.cache/vllm/kvobs"
    KVOBS_ARGS="--middleware kvobs.middleware.KVObsMiddleware"
fi
[ "$RUST_FRONTEND" = 1 ] && FRONT_ENV="$FRONT_ENV -e VLLM_USE_RUST_FRONTEND=1"
KV_ARGS=""
[ -n "${KV_GIB:-}" ] && KV_ARGS="--kv-cache-memory-bytes $((KV_GIB / NODES))G"
SOLO_ARGS=""
if [ "$SOLO" = 1 ]; then
    SOLO_RULES="$HOME/git/agent_private/vllm_solo/rules.yaml"
    [ -f "$SOLO_RULES" ] || { echo "SOLO=1 but no $SOLO_RULES (SOLO=0 deploys without it)" >&2; exit 1; }
    FRONT_ENV="$FRONT_ENV -e VLLM_SOLO_RULES=/root/.cache/vllm/solo/rules.yaml"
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
# Drafts by load since Dec 31: the most output per number of requests in a step, measured with 1, 2 and 4 drafts at 1-100 requests
# (notes/2026-12-31-split-over-hosts.md): 4 for 1-2 requests, 1 from ~50 on. In between 2 drafts give only +4 % at 18 requests, and
# each costs 4 more KV blocks per request, so 1 from 19 on. Only with our scheduler (SOLO=1): vLLM's own reserves the deepest for all.
[ "$SOLO" = 1 ] && SPEC_DEFAULT='{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4","num_speculative_tokens_per_batch_size":[[1,2,4],[3,18,2],[19,1024,1]]}'
SPEC="${SPEC_JSON:-$SPEC_DEFAULT}"   # SPEC_JSON: a production test window (Dec 16); the watchdog never sets it
# --max-num-batched-tokens 16384: with MTP the image otherwise drops the step budget to 2048 (measured Dec 9).
# --kv-cache-dtype fp8: an nvfp4 KV cache fails on SM121. Engram disk_offload: the 20.5 GB n-gram table stays in
# the checkpoint files (page cache), read per step, instead of a pinned host copy.
part_cmd() {  # RANK: the docker command of that part (NODES=1: of the whole server)
    local net="" split="--tensor-parallel-size 1" front="--host 0.0.0.0 --port $VLLM_PORT $KVOBS_ARGS $SOLO_ARGS" env="$ENV_ARGS $FRONT_ENV"
    if [ "$NODES" = 2 ]; then
        # vLLM's own mode for several machines, no Ray. The parts add up their results with NCCL over RDMA on the direct cable, ~80 times a
        # step. GB10 has no direct path from GPU to network card, hence the GDR switches. NCCL's defaults pin 1.2 GiB per communicator
        # and are slower (all measured Dec 31). Each exchange passes a CPU thread: the 10 fast cores, a cgroup of its own.
        net="--init --ulimit memlock=-1 --cap-add IPC_LOCK --device /dev/infiniband --cgroup-parent vllm.slice --cpuset-cpus 5-9,15-19 \
  -v /home/tom/.cache/vllm/ctx-retry/gpu_worker.py:$VPKG/v1/worker/gpu_worker.py:ro \
  -e VLLM_HOST_IP=192.168.100.1$1 -e GLOO_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 \
  -e 'NCCL_IB_HCA==rocep1s0f1:1,roceP2p1s0f1:1' -e NCCL_NET_PLUGIN=none -e NCCL_DMABUF_ENABLE=0 -e NCCL_NET_GDR_LEVEL=LOC -e NCCL_NET_GDR_C2C=0 \
  -e NCCL_PROTO=LL,Simple -e NCCL_MAX_NCHANNELS=4 -e NCCL_BUFFSIZE=1048576 -e NCCL_GRAPH_REGISTER=0 \
  -e MALLOC_MMAP_THRESHOLD_=131072 -e MALLOC_TRIM_THRESHOLD_=131072"
        # each captured graph holds NCCL buffers of its own (~0.07 GiB): vLLM's sparser grids, and for writing only up to 144 requests, the
        # most that ran in the week before Dec 31. A wider step takes the reading graphs (up to 512 tokens), so nothing is lost.
        split="--tensor-parallel-size 2 --distributed-executor-backend mp --nnodes 2 --node-rank $1 --master-addr 192.168.100.10 --master-port 29501 \
  -cc.max_decode_cudagraph_capture_requests=144 -cc.max_prefill_cudagraph_capture_tokens=512"
        [ "$1" = 0 ] || { front="--headless"; env="$ENV_ARGS"; }
    fi
    echo "docker run -d --name $NAME --label nodes=$NODES --gpus all --ipc host --network host --shm-size 16g \
  --ulimit nofile=1048576:1048576 --log-opt max-size=100m --log-opt max-file=5 \
  -v /home/tom/.cache/huggingface:/root/.cache/huggingface -v /home/tom/.cache/vllm:/root/.cache/vllm \
  -v /home/tom/.cache/vllm/flashinfer:/root/.cache/flashinfer \
  $net $env $IMAGE $MODEL --served-model-name $MODEL \
  $front --trust-remote-code $split --max-model-len $MAX_LEN \
  --gpu-memory-utilization $GPU_MEM --enable-prefix-caching --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 --disable-flashinfer-autotune \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --engram-config '{\"disk_offload\": true}' --speculative-config '$SPEC' \
  --max-num-batched-tokens 16384 --long-prefill-token-threshold $PROMPT_PIECE --encoder-cache-size $ENCODER_CACHE --generation-config auto \
  $KV_ARGS $METRICS_ARGS ${EXTRA_VLLM_ARGS:-}"
}
CMD="$(part_cmd 0)"
each_part() { local rank=0 h; for h in $HOSTS; do "$@" $h $rank; rank=$((rank + 1)); done; }      # COMMAND... HOST RANK

# What a part needs. Weights and the server's own processes in RAM: measured Dec 31 (one machine: 25.4 + 10.8 GiB). Working memory of the
# GPU process: production's held 72.5 GiB with 36 of KV and the weights. Margin: what gpu-run leaves the machine's other programs.
NEED_GPU_GIB=$(( (26 + ${KV_GIB:-36}) / NODES + 11 )) NEED_RAM_GIB=11 MARGIN_GIB=8
enough_room() {  # HOST: before anything is stopped: what is available now + what the old server gives back (its GPU memory is in no process's RAM)
    ssh $1 "python3 - $NAME $NEED_GPU_GIB $((NEED_RAM_GIB + MARGIN_GIB))" <<'PY'
import glob, os, re, subprocess, sys
name, need, old = sys.argv[1], sum(int(x) for x in sys.argv[2:]), 0
out = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
now = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
cid, pids = out("docker", "inspect", "-f", "{{.Id}}", name).strip(), out("docker", "top", name, "-eo", "pid").split()[1:]
if pids:
    gpu = re.findall(r"(\d+), (\d+)", out("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"))
    old = sum(int(mib) * 2**20 for pid, mib in gpu if pid in pids)
    for f in glob.glob(f"/sys/fs/cgroup/**/docker-{cid}.scope/memory.stat", recursive=True):
        stat = dict(l.split() for l in open(f))
        old += int(stat["anon"]) + int(stat["shmem"])
line = f"{os.uname().nodename}: {now / 2**30:.1f} GiB available + {old / 2**30:.1f} from the old server = {(now + old) / 2**30:.1f}, the new one needs {need}"
sys.exit(line + ": NOT ENOUGH") if now + old < need * 2**30 else print(line)
PY
}
make_room() {  # HOST RANK: the old server's memory goes to the file cache first, and a CUDA start needs it FREE in large pieces
    ssh $1 "python3 - $NEED_GPU_GIB $((NEED_RAM_GIB + MARGIN_GIB))" <<'PY'
import mmap, os, sys
gpu, rest = (int(x) * 2**30 for x in sys.argv[1:])
mem = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
host, gib = os.uname().nodename, 2**30
if mem["MemAvailable"] < gpu + rest:
    sys.exit(f"{host}: {mem['MemAvailable'] / gib:.1f} GiB available, the server needs {gpu / gib:.0f} on the GPU + {rest / gib:.0f}")
if mem["MemFree"] < gpu:
    m, block = mmap.mmap(-1, gpu), bytes(2**26)
    m.madvise(mmap.MADV_HUGEPAGE)
    for i in range(0, gpu, len(block)):
        m[i:i + len(block)] = block
print(f"{host}: {gpu / gib:.0f} GiB free for the GPU")
PY
}
start_part() { ssh $1 "$(part_cmd $2)" >/dev/null; }
warm_table() {  # HOST: every token needs 16 rows of the n-gram table, which stays in the model files (page cache). make_room pushes it out of
                # memory and spark-3 may never have read it: the first reading steps on Dec 31 took 7-31 s instead of 3 until it was read once
    ssh $1 "python3 - '$snap'" <<'PY'
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
snap, start = sys.argv[1], time.time()
names = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
def read(f):
    n, block = 0, bytearray(2**24)
    with open(f"{snap}/{f}", "rb", buffering=0) as h:
        while got := h.readinto(block):
            n += got
    return n
with ThreadPoolExecutor() as pool:   # one thread alone reads 0.45 GB/s
    n = sum(pool.map(read, {f for name, f in names.items() if ".ngram_embedding." in name}))
print(f"{os.uname().nodename}: read the n-gram table into memory, {n / 2**30:.1f} GiB in {time.time() - start:.0f} s")
PY
}

if [ "${1:-}" = check ]; then
    echo "preflight OK: $IMAGE and $MODEL ($(basename "$snap"), $nshards shards) on $HOSTS;$image_ids"
    show_part() { echo; echo "would run on $1 (needs $NEED_GPU_GIB GiB free for the GPU):"; part_cmd $2; }
    each_part show_part; echo; for h in $HOSTS; do enough_room $h || true; done; exit 0
fi

if [ "$NODES" = 2 ]; then      # before the old server goes: a renderer may need minutes to end its picture
    echo "$(date -Is) taking spark-3 from its renderers ($HOLD)"
    systemctl --user -q enable $HOLD
    systemctl --user start $HOLD || { systemctl --user disable --now -q $HOLD; echo "spark-3 did not get free (journalctl --user -u $HOLD); nothing was stopped" >&2; exit 1; }
fi
short=""
for h in $HOSTS; do enough_room $h || short=1; done
[ -z "$short" ] || { echo "nothing was stopped" >&2; exit 1; }
for h in $HOSTS; do
    ssh $h "mkdir -p ~/.cache/vllm/ctx-retry ~/.cache/vllm/flashinfer"
    [ "$NODES" = 2 ] && rsync -a "$PATCH" $h:.cache/vllm/ctx-retry/
done
[ "$KVOBS" = 1 ] && rsync -a --delete "$KVOBS_SRC/" spark-2:.cache/vllm/kvobs/
[ "$SOLO" = 1 ] && ssh spark-2 "mkdir -p ~/.cache/vllm/solo" && scp -q "$SOLO_RULES" spark-2:.cache/vllm/solo/rules.yaml
remove_container
each_part make_room
each_part start_part
[ "$NODES" = 2 ] || systemctl --user disable --now -q $HOLD      # spark-3 goes back to its renderers
echo "$(date -Is) started $MODEL on $HOSTS (KV cache ${KV_GIB:-auto} GiB, kvobs $KVOBS, rust frontend $RUST_FRONTEND)"
runs() { [ "$(ssh -o ConnectTimeout=10 $1 "docker inspect -f '{{.State.Running}}' $NAME" 2>/dev/null)" = true ]; }
give_up() {  # a part without its other one waits for good and keeps the GPU: one gone = both go
    echo "$(date -Is) $1 (back to one machine: NODES=1 $0; Qwen3.6: ./deploy.sh --no-build)" >&2
    for h in $HOSTS; do echo "== $h" >&2; ssh -o ConnectTimeout=10 $h "docker logs --tail 40 $NAME 2>&1; docker stop -t 5 $NAME" >&2 || true; done
    exit 1
}
t0=$(date +%s) warming=""
until curl -sf -m 5 http://192.168.110.2:$VLLM_PORT/health >/dev/null; do
    for h in $HOSTS; do runs $h || { sleep 5; runs $h; } || give_up "$NAME DIED on $h during startup"; done
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && give_up "not healthy after 1800 s"
    # once the KV cache has its memory (nothing big pushes the table out again), and before the first request
    if [ -z "$warming" ] && ssh spark-2 "docker logs $NAME 2>&1 | grep -q 'GPU KV cache size'"; then
        warming=1; for h in $HOSTS; do warm_table $h & done
    fi
    sleep 5
done
wait
echo "$(date -Is) healthy after $(( $(date +%s) - t0 )) s"
block=$(curl -sf -m 10 http://192.168.110.2:$VLLM_PORT/metrics | grep '^vllm:cache_config_info' | grep -o 'effective_attention_block_size="[0-9]*"' | grep -o '[0-9]*' || true)
if [ "$PROMPT_PIECE" != 0 ] && { [ -z "$block" ] || [ $((PROMPT_PIECE % block)) != 0 ]; }; then
    echo "WARNING: PROMPT_PIECE=$PROMPT_PIECE is no multiple of this server's KV block (${block:-not reported}): set it to the block size" >&2
fi
DEPLOY_LOG="$(pwd)/qwen4-bench/prod-deploys.jsonl"
python3 - "$DEPLOY_LOG" "$t0" "${LABEL:-}" "$CMD" \
  "$(git rev-parse --short HEAD)$(git diff --quiet -- deploy-qwen4.sh || echo -dirty)" \
  "$(ssh spark-2 "docker inspect -f '{{.Image}}' $NAME")" "$(basename "$snap")" \
  "$(ssh spark-2 "docker logs $NAME 2>&1" | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1)" "$NODES" <<'PY'
import json, sys, datetime as dt
log, t0, label, cmd, rev, image, model_rev, kv, nodes = sys.argv[1:]
utc = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="seconds")
open(log, "a").write(json.dumps({"start": utc(int(t0)), "healthy": utc(dt.datetime.now().timestamp()),
    "label": label or "(none: watchdog or unlabelled)", "llm_rev": rev, "image": image, "nodes": int(nodes), "model_rev": model_rev,
    "kv": kv, "cmd": " ".join(cmd.split())}) + "\n")
PY
echo "recorded in $DEPLOY_LOG"
ssh spark-2 "docker logs $NAME 2>&1" | grep -E -i "KV cache|maximum concurrency|engram|speculative" | tail -6
[ "$OPEN_ROUTER" = 1 ] || echo "THE ROUTER IS STILL CLOSED: ssh spark-2 docker exec llm-router python3 /app/llm-router-ctl enable $ROUTER_INSTANCE"
echo "API (clients, via llm-router): http://spark-2:8000/v1   vLLM direct: http://192.168.110.2:$VLLM_PORT/v1"
for h in $HOSTS; do echo "Logs: ssh $h 'docker logs -f $NAME'"; done
