# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# DGX Spark 200G RDMA Setup

## Key Facts

- **RoCE over Ethernet** via ConnectX-7 QSFP ports (NOT InfiniBand mode)
- **GPUDirect RDMA NOT supported** on GB10 (dma-buf/nvidia-peermem don't work)
- **NCCL IB works with GDR disabled** - ~22 GB/s proven; NGC container may need plugin workarounds
- **200 Gb/s = 25 GB/s = ~23.28 GiB/s** line-rate before overheads

## Hardware Quirk: Each Port Has Two "Halves"

Each 200G QSFP port = **two logical interfaces** (need IPs on BOTH for full 200 Gb/s):
- Port 0: `enp1s0f0np0` + `enP2p1s0f0np0`
- Port 1: `enp1s0f1np1` + `enP2p1s0f1np1`

**Interface naming:** Capital P in `enP2p1s0f1np1` = different PCI domain. Not a typo.

Use `ibdev2netdev` to check status, `ethtool <iface>` to verify 200000Mb/s link.

## Cabling

- Start with **one QSFP DAC/AOC cable**
- **Same port to same port**: port 1↔1, port 2↔2 (cross-connecting fails)
- One cable achieves full bandwidth

## IP Setup (RoCE requires L3 connectivity)

### Option A: NVIDIA's netplan link-local (recommended)
```bash
sudo wget -O /etc/netplan/40-cx7.yaml \
  https://github.com/NVIDIA/dgx-spark-playbooks/raw/main/nvidia/connect-two-sparks/assets/cx7-netplan.yaml
sudo chmod 600 /etc/netplan/40-cx7.yaml
sudo netplan apply
```

### Option B: Static IPs on BOTH halves (for full 200 Gb/s)
```bash
# Node A - both halves of port 1
sudo ip addr add 192.168.177.11/24 dev enp1s0f1np1
sudo ip addr add 192.168.177.12/24 dev enP2p1s0f1np1

# Node B - both halves
sudo ip addr add 192.168.177.21/24 dev enp1s0f1np1
sudo ip addr add 192.168.177.22/24 dev enP2p1s0f1np1
```
Set MTU 9000 and disable IPv6 for stable RoCE GID indexing.

**Jumbo frames (MTU 9000):** Already enabled on all QSFP interfaces across all 3 Sparks (set in netplan `40-cx7.yaml`).

## Verification Commands

```bash
# 1. Check which interfaces are up
ibdev2netdev

# 2. Confirm link-layer is Ethernet (RoCE)
ibv_devinfo -v | grep "Link Layer"

# 3. Ping test
ping -c 3 192.168.100.11  # from spark-1
```

## RDMA Bandwidth Test

```bash
# Install tools
sudo apt-get install -y rdma-core ibverbs-utils perftest

# Server (spark-1)
sudo ib_write_bw -R --report_gbits -d rocep1s0f1 -q 4 -s 8388608 -D 10

# Client (spark-2)
sudo ib_write_bw -R --report_gbits -d rocep1s0f1 -q 4 -s 8388608 -D 10 192.168.100.10
```

Flags: `-R` (rdma_cm for RoCE), `-q 4` (4 QPs), `-s 8M` (message size), `-D 10` (10s duration)

### Full 200G Test (both interfaces in parallel)
```bash
# Server (spark-2) - run both
sudo ib_write_bw -R --report_gbits -d rocep1s0f1 -p 18515 &
sudo ib_write_bw -R --report_gbits -d roceP2p1s0f1 -p 18516 &

# Client (spark-3) - run both
sudo ib_write_bw -R --report_gbits -d rocep1s0f1 -p 18515 192.168.100.10 &
sudo ib_write_bw -R --report_gbits -d roceP2p1s0f1 -p 18516 192.168.101.10 &
```

## NCCL/MPI Environment Variables

```bash
export UCX_NET_DEVICES=enp1s0f1np1
export NCCL_SOCKET_IFNAME=enp1s0f1np1
export OMPI_MCA_btl_tcp_if_include=enp1s0f1np1
```

**NCCL IB (Jan 2026):** GPUDirect RDMA not supported on GB10 (dma-buf/nvidia-peermem don't work).
NCCL *can* run IB with GDR disabled (~22 GB/s / 176 Gb/s proven). Our NGC container crashes due to
DMABUF plugin issue. **Quick fix:** `NCCL_NET=Socket`. **Better fix:** see below.

### NCCL IB with GDR Disabled (Jan 2026)

**Key:** Set env vars via `docker run -e`, NOT later via `docker exec`. Ray workers inherit
container env but NOT driver shell env. Also need device access + memlock.

```bash
docker run ... \
  --device=/dev/infiniband --ulimit memlock=-1 --cap-add=IPC_LOCK \
  -e NCCL_NET_PLUGIN=none -e NCCL_DMABUF_ENABLE=0 \
  -e NCCL_NET_GDR_LEVEL=LOC -e NCCL_NET_GDR_C2C=0 \
  -e NCCL_IB_HCA="=rocep1s0f1:1,roceP2p1s0f1:1" \
  ray start ...
```

## Socket vs RDMA Limits (Jan 2026)

| Transport | Practical | Notes |
|-----------|-----------|-------|
| Socket | 4-6 GB/s | PCIe+CPU bound |
| RDMA (GDR off) | ~22 GB/s | Proven on Spark |

**vLLM measured:** **79% throughput gain** with RDMA over Socket (299 vs 167 tok/s at c=256).

**Latency matters:** RDMA's ~1-2μs latency (vs Socket ~1-2ms) helps tensor parallelism all-reduce ops.

**Single vs Dual-rail:** Dual-rail adds CPU staging overhead with GDR disabled.
- Single: `NCCL_IB_HCA='=rocep1s0f1:1'`
- Dual: `NCCL_IB_HCA='=rocep1s0f1:1,roceP2p1s0f1:1'`

**Current config:** Dual-rail (Jan 2026). `NCCL_IB_HCA='=rocep1s0f1:1,roceP2p1s0f1:1'`
**Benchmark (old single-rail):** Single-rail 299 tok/s, dual-rail 239 tok/s at c=256.

**Sources:** [NCCL env vars](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html), [vLLM distributed troubleshooting](https://docs.vllm.ai/en/stable/serving/distributed_troubleshooting/), [Spark 22GB/s](https://forums.developer.nvidia.com/t/dgx-spark-nccl-test-10gb-s-not-200-gbps-25-gb-s/350077)

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Link UP but ping fails | Use ONE cable, same port↔port |
| `ib_write_bw` socket error | Wrong interface/GID, use `-R -x <gid>` |
| ~100-112G per interface | Expected - use BOTH interfaces for full 200G |
| GPUDirect RDMA fails | Not supported on Spark, use host buffers |

## Current Setup: spark-2 ↔ spark-3

| Interface | spark-2 IP | spark-3 IP | RDMA device |
|-----------|------------|------------|-------------|
| enp1s0f1np1 | 192.168.100.10 | 192.168.100.11 | rocep1s0f1 |
| enP2p1s0f1np1 | 192.168.101.10 | 192.168.101.11 | roceP2p1s0f1 |

**Tested:** ~106 Gb/s per path, ~212 Gb/s aggregate (Jan 2026)

**Config:** `/etc/netplan/40-cx7.yaml` on both machines (persistent)

### RDMA Stress Test Results (Mar 2026)

spark-2 ↔ spark-3 (port 1), no GPU needed:
Single rail: **107 Gb/s**. Dual-rail: **196 Gb/s**. Bidir 120s: **153 Gb/s** (62K iters).
Latency 4KB: **3.18 µs** typical. Saturates at 2KB. Zero HW errors/discards.
26 pause frames in 120s (negligible). **RDMA fabric is healthy.**
**Caveat:** `ib_write_bw` only tests NIC/verbs — NOT NCCL+GPU+UMA path.

## 200G QSFP Links: All-to-All (Feb 2026)

3 Sparks connected all-to-all via QSFP DAC cables. Config: `/etc/netplan/40-cx7.yaml`.

| Link | Port | Subnet (half 1) | Subnet (half 2) |
|------|------|-----------------|-----------------|
| spark-1 ↔ spark-2 | port 0 | 192.168.110.0/24 (.1/.2) | 192.168.111.0/24 (.1/.2) |
| spark-1 ↔ spark-3 | spark-1 port 1, spark-3 port 0 | 192.168.120.0/24 (.1/.3) | 192.168.121.0/24 (.1/.3) |
| spark-2 ↔ spark-3 | port 1 | 192.168.100.0/24 (.10/.11) | 192.168.101.0/24 (.10/.11) |

**Cross-subnet host routes (NOT persistent, re-add after reboot):**
- spark-3: `ip route add 192.168.110.1/32 via 192.168.120.1 dev enp1s0f0np0`
- spark-3: `ip route add 192.168.110.0/24 via 192.168.100.10 dev enp1s0f1np1`
- spark-1: `ip route add 192.168.100.11/32 via 192.168.120.3 dev enp1s0f1np1`

**`/etc/hosts`:** spark-1→(110.2,120.3), spark-2→(110.1,100.11), spark-3→(120.1,100.10)

## Multi-Node Inference (Qwen3-VL-235B-AWQ)

### SGLang Multi-Node TP=2 (Jan 2026)

**STATUS: SGLang multi-node AWQ NOT WORKING** - Hangs after NCCL init, model never loads. Use vLLM instead.

Container: `nvcr.io/nvidia/sglang:25.11-py3`

**Env vars (both nodes):**
```bash
export MN_IF_NAME=enp1s0f1np1
export NCCL_SOCKET_IFNAME=$MN_IF_NAME
export GLOO_SOCKET_IFNAME=$MN_IF_NAME
export UCX_NET_DEVICES=$MN_IF_NAME
export SGLANG_VLM_CACHE_SIZE_MB=8192
```

**spark-2 (rank 0):**
```bash
python3 -m sglang.launch_server \
  --model-path QuantTrio/Qwen3-VL-235B-A22B-Instruct-AWQ \
  --tp 2 --nnodes 2 --node-rank 0 --dist-init-addr 192.168.100.10:20000 \
  --mem-fraction-static 0.75 --context-length 4096 --max-running-requests 16 \
  --attention-backend flashinfer --host 0.0.0.0 --port 30000 --trust-remote-code
```

**spark-3 (rank 1):** Same but `--node-rank 1`

**AWQ note:** Just use AWQ model path directly, no special flags needed

**Test endpoint:**
```bash
curl http://192.168.100.10:30000/generate -H "Content-Type: application/json" \
  -d '{"text":"Hello","sampling_params":{"max_new_tokens":64}}'
```

**SGLang issues (Jan 2026):**
- Hangs after NCCL init - model load never starts
- NCCL 16 channels via RDMA work, but AWQ loader hangs
- Use vLLM instead (proven working)

**Model:** `HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download QuantTrio/Qwen3-VL-235B-A22B-Instruct-AWQ` (117GB)

**Before launch (BOTH nodes):**
```bash
sudo swapoff -a
docker rm -f vllm-head vllm-worker 2>/dev/null
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'  # Recommended for unified memory
```

## Qwen3-VL-235B on 2× Spark: Key Facts

- **Must use quantized** (AWQ or NVFP4) - BF16/FP8 won't fit
- **TP=2 required** across two Sparks (one GPU each)
- **Cap context to 4K** - 16K causes NVIDIA driver OOM → hard crash
- **Drop OS caches** before launch: `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`
- KV scales linearly: 16K = 4× memory of 4K

### vLLM + Ray Multi-Node Setup (Jan 2026)

Container: `nvcr.io/nvidia/vllm:25.11-py3`

**VERIFIED WORKING (Jan 2026):** ~3 min model load, ~5s TTFT

**Startup script:** `./start-vllm-multinode.sh` (deploys Ray + vLLM v0.17.0 across spark-2/spark-3, dual-rail RDMA, mounts custom vLLM with async encoder)

Docs: https://build.nvidia.com/spark/vllm/stacked-sparks

**CRITICAL env vars (both nodes):**
```bash
export MN_IF_NAME=enp1s0f1np1
export NCCL_SOCKET_IFNAME=$MN_IF_NAME
export GLOO_SOCKET_IFNAME=$MN_IF_NAME
export UCX_NET_DEVICES=$MN_IF_NAME
export RAY_memory_monitor_refresh_ms=0
```

**Ray object store (CRITICAL on UMA):** Default ~30% of RAM (~36 GiB). With vLLM 0.70 GPU util, total ≈ 100% → swap thrashing. Fix: `ray start --object-store-memory=1073741824` (1 GiB). spark-vllm-docker `launch-cluster.sh` sets this automatically since Mar 2026 update. **CRITICAL:** Keep spark-2 repo up-to-date (`git pull`) — old versions lack this fix, causing 36 GB object store waste → 37 GB swap → 60% kernel CPU overhead.

**Socket vs RoCE:** vLLM guide uses socket transport (~100 Gb/s). For full ~200 Gb/s, need NCCL NET/IB (RoCE) with IPs on BOTH halves of the port. GPUDirect unsupported but host-staged RoCE works.

**Max throughput path:** TRT-LLM + NVFP4 (23,477 tok/s prefill, 11.73 tok/s decode). See [build.nvidia.com/spark/trt-llm/stacked-sparks](https://build.nvidia.com/spark/trt-llm/stacked-sparks)

**cuDNN (Mar 2026):** cuDNN works on GB10 sm_121a with cuDNN 9.15+ (binary compat from sm_120). Previously disabled globally — was wrong, the Conv3d bug was cuDNN < 9.15, not sm_121a. sitecustomize.py no longer disables cuDNN. Image TTFT: 3-12x faster with cuDNN (1024x1024: 1.2s vs 14.8s).

**Attention Backend:** `VLLM_ATTENTION_BACKEND` only affects the decoder, NOT the encoder. Encoder backend is controlled by `--mm-encoder-attn-backend` CLI flag. On sm_121a, auto-selects FLASH_ATTN (via FlashInfer). TRITON_ATTN also available. Large images cause slow encoder processing, not hangs — requests pile up but eventually complete.

**HF_HUB_OFFLINE=1** required when DNS is broken (common on Spark WiFi issues).

vLLM serve (auto-configured 256K context, Feb 2026):
```bash
vllm serve QuantTrio/Qwen3-VL-235B-A22B-Thinking-AWQ \
  --tensor-parallel-size 2 --trust-remote-code \
  --quantization awq --gpu-memory-utilization 0.70 --kv-cache-dtype fp8 \
  --max-num-batched-tokens 4096 \
  --scheduling-policy priority --mm-encoder-tp-mode data \
  --limit-mm-per-prompt '{"video": 0}' --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --distributed-executor-backend ray --host 0.0.0.0 --port 8000
```

**Key:** `--gpu-memory-utilization 0.70` (0.65 crashes - only 8GB KV, 0.75 crashes during capture).

**Eager mode (REQUIRED for multi-node):** `--enforce-eager` disables CUDA graphs. CUDA graphs **hurt** multi-node perf on Spark: 2x worse at c=1 (8 vs 17 tok/s), ~20% worse at c=256 (200 vs 249 tok/s). Likely due to Ray compiled DAG + piecewise graph overhead.

**Tool calling:** `--enable-auto-tool-choice --tool-call-parser hermes` enables function/tool calling.

**Video disabled:** `--limit-mm-per-prompt '{"video": 0}'` saves ~4GB KV (17GB vs 13GB per node). Encoder cache 16K tokens vs 153K with video.

**`--limit-mm-per-prompt` extended format:** Supports width/height profiling hints (affect memory reservation, not runtime caps):
`'{"image":{"count":16,"width":768,"height":768},"video":0}'`. Default limit is 999 per modality.

**`--disable-chunked-mm-input`:** Prevents multimodal items from being partially scheduled across chunked-prefill steps. Stability lever for multimodal.

**VLM encoder profiling:** ~5 min with video disabled, ~1 hour with video enabled.

**VLLM_USE_RAY_COMPILED_DAG=0:** Doesn't work - vLLM V1 forces it to 1 for multi-node.

**Auto-config (Jan 2026):** vLLM auto-detects available memory and configures 256K context with ~547K token KV cache (34K blocks × 16). No `--max-model-len` needed.

**Memory:** 97GB/119GB used. Enough for ~2 concurrent 256K requests or many shorter ones.

**Benchmark (Jan 2026 - CUDA graphs, 0.70 mem util, dual-rail RDMA, video disabled):**

| Concurrency | dec tok/s | p50 |
|-------------|-----------|-----|
| 1 | 3.3 | 9.8s |
| 64 | 117 | 14.4s |
| 256 | **157** | 28.3s |

**Single request:** ~7 tok/s streaming, **TTFT ~9s**. Script: `benchmark_vllm.py --sweep`

**Thinking variant (Feb 2026 - enforce-eager, 4096 batch tokens):** ~324 tok/s at c=14 (decode-only, ~23 steps/s).

**Instruct + async encoder (Feb 2026):**

| Concurrency | dec tok/s | p50 |
|-------------|-----------|-----|
| 1 | 17.1 | 1.87s |
| 64 | 250.1 | 7.64s |
| 256 | **248.9** | 18.95s |

**Results saved to:** `benchmark_results/<timestamp>_sweep.json`

**Prefill benchmark:** `benchmark_vllm.py --prefill`
| Tokens | Enc tok/s |
|--------|-----------|
| 1K | 1,270 |
| 8K | 1,010 |
| 32K | 525 |
| 64K | 319 |
| 128K | 177 |

**Image benchmark:** `benchmark_vllm.py --image`

| Resolution | c=32 tok/s |
|------------|------------|
| 256×256 | 371 |
| 512×512 | 862 |
| 1024×1024 | 950 |
| 2048×2048 | 1,320 |

**Note:** `--mm-encoder-tp-mode data` enabled for ~2x image throughput. Encoder profiling takes ~1 hour on first startup.

**vllm bench serve results (Feb 2026 - Instruct, enforce-eager, async encoder):**

Text-only:
| Config | Out tok/s | Peak | TTFT p50 | TPOT p50 |
|--------|----------|------|---------|---------|
| c=1, 128/128 | 10 | 22 | 120ms | 46ms |
| c=50, 128/128 | 175 | 300 | 3.6s | 254ms |
| c=100, 512/256 | 216 | 400 | 16.4s | 394ms |
| 2rps, 256/256 | 55 | 90 | ~0ms | 126ms |

Multimodal (random-mm, synthetic images):
| Config | Out tok/s | Peak | TTFT p50 | TPOT p50 |
|--------|----------|------|---------|---------|
| c=30, 256/512px | 56 | 174 | 34.7s | 247ms |
| c=20, 720p | 13 | 133 | 101s | 641ms |
| 1rps, 256/512px | 42 | 120 | 17.8s | 221ms |

**Results:** `benchmark_results/vllm-bench/*.json`

**vllm bench serve usage:** `docker exec vllm-head vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://localhost:8000 --model <model> --dataset-name random-mm --trust-remote-code` (termplotlib+gnuplot installed for plots)

**Video support:** Tested up to 541MB / 30 min (1.2GB / 1hr crashes server). Processing time ~4 min regardless of length (frame sampling). Send as base64 data URL:
```python
{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}}
```

**Encoder cache:** vLLM automatically caches image encoder outputs by content hash (blake3). No explicit ID needed - same image bytes = cache hit. Cache is in-memory on worker node.

**Async encoder (custom branch):** ViT runs on a separate CUDA stream overlapping with CPU input prep. See `vllm/` clone below.

**Metrics note:** `prompt_tokens_total` includes cache hits. Real prefill compute = queries - hits.
**Chunked prefill:** Enabled by default in vLLM V1. Tune via `--max-num-batched-tokens`.

**Priority scheduling:** Use `extra_body={"priority": N}` in API calls. Lower N = higher priority (0 = highest).

**Port:** 8000 (default). Use same port for vLLM/SGLang for consistent client code.

**Access from spark-1:** Use QSFP IP `192.168.110.2:8000` (spark-1↔spark-2 link)
```bash
curl http://192.168.110.2:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"<model-name>","messages":[{"role":"user","content":"Hi"}],"max_tokens":64}'
```

**Deps:** `pip install qwen-vl-utils==0.0.14` (required for Qwen-VL)

### Head vs Worker Node Resource Usage (Jan 2026)

**spark-2 (head)** uses more CPU/RAM than **spark-3 (worker)**:

| State | spark-2 (head) | spark-3 (worker) |
|-------|----------------|------------------|
| Idle | ~280% CPU (load avg ~3) | ~100% CPU |
| Under load | ~1000% CPU (load avg ~13) | ~350% CPU |
| RAM | 112GB used, <2GB free | 106GB used, ~6GB free |

**Why head is heavier:** EngineCore (scheduling, KV mgmt), tokenization (CPU-only), vision preprocessing (image decode/resize before GPU), Ray GCS server.

**`--mm-encoder-tp-mode data`:** GPU data parallel for vision encoder. **ENABLED** - encoder profiling takes ~1 hour on first startup but succeeds. ~2x image throughput.

**Reduce CPU load:** Resize images client-side before API calls (<100KB).

### Ray Compiled DAG CPU Overhead (Jan 2026)

**Root cause of ~1600% CPU:** EngineCore busy-polling + Ray compiled DAG channels.

**Fix:** `VLLM_SLEEP_WHEN_IDLE=1` - drops idle CPU from ~1600% to ~280% (load avg 21→4). **CRITICAL for thermals** — without it, SoC hits 97°C (near 104°C critical). Added to `deploy-122b-fp8.sh` (Apr 2026). Verified: SoC dropped 95→85°C, uncore 82→75°C, CPU idle 0%→72%.

**Multi-node limitation:** vLLM V1 forces compiled DAG on. `VLLM_USE_RAY_COMPILED_DAG=0` ignored.

**Result:** CPU idle 0%→72%, load avg 21→4. Small latency cost on wake-up (acceptable).

**Gotcha:** Stale/disconnected client connections still show as `num_requests_running` in metrics.
When all real work is done but stale requests remain, engine sleeps → 0 tok/s despite N "running".
A new request wakes the engine back up. Not a real problem, just misleading metrics.

**CPU tuning (in script):**
- `OMP_NUM_THREADS=1` - Enabled, reduces threading overhead
- `RAY_DEDUP_LOGS=1` - Optional, reduces log overhead
- `--mm-processor-cache-gb 1` - Optional, reduces image cache

### Shared CPU/GPU Power Budget

DGX Spark has a **shared power limit** for CPU and GPU. High CPU load steals power from GPU, reducing inference throughput. Minimize CPU overhead during inference.

### GPU Idle Power (NCCL Polling)

Multi-node TP causes **~96% GPU util even when idle** due to NCCL busy-polling.
Both nodes draw 60-85W idle. Inherent to keeping RDMA connection "hot".
**No fix** - accept power cost or stop vLLM when not in use.

### Stability Issues (Mar 2026)

**Root cause (confirmed):** ConnectX-7 **GID table disruption**. Single ASIC, two ports. When port 0 link flaps (spark-1 reboot/boot), kernel removes/re-adds addresses → GID table shifts on shared ASIC → active RoCE QPs on port 1 (NCCL) reference stale GIDs → allgather hangs → 600s timeout → crash. Confirmed via spark-3 syslog: port 0 `carrier-changed` at 20:25:21 = throughput → 0.

**Fix (applied Mar 2026):** `ignore-carrier: true` in netplan on port 0 interfaces of spark-2 and spark-3. Prevents address removal on carrier loss → GID table stays stable. Optional extras: `NCCL_IB_GID_INDEX`, disable IPv6 on port 0, `NCCL_IB_TIMEOUT=22`.

**Other fixes:** object-store-memory=2G, --include-dashboard=false, RAY_CGRAPH_get_timeout=3600, single-rail NCCL, --max-num-seqs 32, NCCL watchdog off, FP8 KV cache disabled.

**NCCL GID selection (Mar 2026):** Do NOT pin `NCCL_IB_GID_INDEX` on NCCL 2.21+ (auto-selects correctly). If needed, prefer `NCCL_IB_ROCE_VERSION_NUM=2` and `NCCL_IB_ADDR_FAMILY=AF_INET`.

**Hard crash (Mar 2026):** spark-2 crashed 4+ times under CUDA load — full machine unresponsive (all interfaces down, requires physical power cycle). FP8 KV cache disabled but crashes continue. Also triggered by single-node 122B at 0.85 gpu-memory-utilization (62.65 GiB model on 128 GiB UMA — too aggressive). Use 0.70 max for 122B single-node.

**Compiled DAG deadlock:** V1 forces compiled DAG on. Worker crashes after ~40 min regardless of model size (tested with 35B and 122B). Not cable/GID related — pure software issue (Ray #58426).
**Fix (Mar 2026):** `VLLM_RAY_NO_COMPILED_DAG=1` — patched `ray_executor.py` to use direct `.remote()` calls instead of compiled DAG. Keeps Ray for coordination but bypasses the deadlock-prone DAG graph. Patch applied via SCP + entrypoint copy at container start. Throughput: ~21 tok/s decode (comparable to compiled DAG). **Note:** This env var was removed in v0.17.0.
**Result:** No more DAG deadlocks. Worker still crashes at ~27-48 min (NCCL timeout / SIGSEGV).
**DP=2 also unstable:** MoE models use EP (Expert Parallel) over NCCL even in DP mode → same crash pattern (~24 min).
**Single-node 122B int4 was the stable deployment.** Multi-node TP=2 now stable with spark-vllm-docker (native sm_121a, Mar 10 2026).
**Exit 137 ≠ OOM proven:** 137=SIGKILL, could be OOM, docker kill, or failed shutdown. Need `docker inspect --format '{{json .State.OOMKilled}}'` + `journalctl -k | grep oom` to confirm.
**NCCL flight recorder:** `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`, `TORCH_NCCL_DESYNC_DEBUG=1` — forensic data on stalls.
**mp backend NOT viable for multi-node TP (Mar 2026):** Broken in v0.17.0 too — NOT just the aarch64 SHM bug (#33628). Real issue: `_init_message_queues` in `multiproc_executor.py` runs before `_INNER_DP_WORLD` is initialized in `init_device()`. mp multi-node only works for headless DP mode, not TP across nodes.
**SGLang for FP8 (Mar 2026):** Not viable — CUTLASS FP8 broken on sm_121a, no Marlin workaround equivalent.
**Health check caution:** Inference-based probes can create stale requests that trigger DAG wedges. Prefer metrics-gated checks (`/metrics`).
**Docker:** `--restart=no`. **Watchdog:** `vllm-watchdog.sh` on spark-1 (60s poll, redeploy after 3 fails). Saves crash forensics to `crash-logs/<timestamp>/` before redeploy. Systemd: `vllm-watchdog.service`.
**Swap on spark-2/spark-3:** 64GB zram (zstd, priority 100) + 256GB NVMe `/swap.img` (priority -2). Config: `/etc/systemd/zram-generator.conf`. Swappiness=200 (persistent via `/etc/sysctl.d/99-swappiness.conf`).

**Crash forensics checklist (BEFORE container cleanup):**
1. `docker inspect <c> --format '{{json .State}}'` (OOMKilled field)
2. `docker logs <c> > /tmp/<c>-$(date +%s).log 2>&1`
3. `journalctl -k --since "1 hour ago" | grep -iE "oom|killed|segfault"`
4. Copy `/tmp/nccl.*.log` from container if NCCL debug was enabled

### Head vs Worker Clock Speeds

Worker (spark-3) runs higher clocks: ~2400 MHz, 85W (pure tensor compute).
Head (spark-2) runs lower: ~2100 MHz, 60W (mixed scheduling + compute).
This is normal - pure matmul workloads boost higher.

### Verify RoCE/IB is Active (not Socket)

Check RDMA counters are incrementing during inference:
```bash
# Single rail
cat /sys/class/infiniband/rocep1s0f1/ports/1/counters/port_xmit_data
# Both rails (for dual-rail config)
cat /sys/class/infiniband/roceP2p1s0f1/ports/1/counters/port_xmit_data
```
If counters increase, IB is working. For detailed logs: `./start-vllm-multinode.sh --debug`

### Scheduler Tuning

**`max_num_batched_tokens`:** Set to 16384 (via deploy script `--` passthrough). Previously 8192; 16384 caused OOM with CUDA graphs but works with `--enforce-eager`. Needed for large images (>8192 encoder tokens) to avoid scheduler FCFS deadlock.

**`max_num_partial_prefills`:** Default 1. Hardcoded check in spark-vllm-docker build rejects >1 ("Concurrent Partial Prefill is not supported"). Cannot increase without newer vLLM.

**`--scheduling-policy priority`:** Removed (Mar 2026). Was causing zombie/ghost waiting requests from disconnected clients that never got cleaned up.

**`--gpu-memory-utilization`:** 0.70 minimum. 0.65 hangs (no KV cache room).

### TP vs PP vs DP Mode

**★ UNEVEN SPLITS: TP CANNOT, PP CAN (verified in source Aug 19 2026).**
TP is structurally uniform for TWO independent reasons: (1) vLLM asserts it —
`divide()` → `ensure_divisibility` (`distributed/utils.py:53`) is called on
every shard dim (`linear.py:451` output, `:1403` input, `:1004` heads), so a
non-divisible size raises at load; (2) deeper and unpatchable — NCCL collectives
take ONE `count` that every rank must agree on (no `allgatherv` in NCCL, unlike
MPI), so unequal shards break the collective contract even if you removed the
asserts. NB one divisibility case is handled by REPLICATION not error: if
`tp_size > total_num_kv_heads`, `linear.py:1007` sets `num_kv_head_replicas`
and copies KV heads across ranks (GQA models).
**PP takes an EXPLICIT uneven layer map: `VLLM_PP_LAYER_PARTITION="a,b"`**
(`envs.py:49`, parsed `distributed/utils.py:111-122`) — validates
`len(partitions)==pp_size` and `sum(partitions)==num_hidden_layers`, else
raises. Even the DEFAULT path is uneven when layers%pp_size≠0 (remainder goes
to all but the last partition, which carries an extra norm layer). Why the
asymmetry: TP shards WITHIN every layer (all-reduce per layer → needs uniform
buffers + huge BW); PP splits BETWEEN layers (only boundary activations cross,
point-to-point → any partition works, far less BW).
**★ This is exactly what killed the Feb PP=3 397B attempt** ("spark-1 only has
~58 GB free (needs ~75 GB/stage)") — an uneven partition giving spark-1 fewer
layers was the available fix and was not tried.
**Practical catch:** `--gpu-memory-utilization` is ONE scalar applied to every
worker (fraction of TOTAL memory, 128 GB on all sparks), so it cannot express
"spark-3 is busy, give it less" — set it low enough for the most constrained
node, or use `kv_cache_memory_bytes` (absolute, also single-valued; skips
profiling — see `gpu_worker.py:344`).
**TP (default):** `./start-vllm-multinode.sh` - Tensor parallel, splits model across GPUs
**PP mode:** `./start-vllm-multinode.sh --pp` - Pipeline parallel, layers split across GPUs
**DP mode:** `./start-vllm-multinode.sh --dp` - Data parallel, full model per node

**TP=2 stability:** Crashes ~6-57 min (compiled DAG deadlock, Ray #58426). DAG bypass delays but doesn't prevent crashes.

**PP=2 FP8 (Mar 2026, UNSTABLE):** Crashes every 2-12h. Compiled DAG stage desync → `sync_and_slice_intermediate_tensors` shape mismatch on worker. Crash was on decode-only step with `has_structured_output_requests=true` (possible crash multiplier). Tested on patched `ray_executor.py`, not clean upstream. v0.17.0 has PP fixes — retest before generalizing. Peak 211 dec/s at c=32, c=1 slow (1.6 tok/s).
**PP + DAG bypass broken:** DAG bypass passes tuples, PP expects dicts. Only TP works with bypass.
**Multi-node summary:** ALL strategies unstable — TP (minutes), PP (hours), DP+MoE EP (minutes). Single-node only stable path.

**DP local-only limitation:** `--data-parallel-size 2` without extra flags spawns both engines locally. 122B FP8 OOMs (119 GiB > 128 GiB UMA).

**DP native multi-node (Mar 2026, WORKING):** Use `--headless` on worker for true multi-node DP. Single API endpoint on head, internal LB, no Ray.
- Key flags: `--data-parallel-size 2 --data-parallel-size-local 1 --data-parallel-address <head-ip> --data-parallel-rpc-port 13345 --data-parallel-start-rank {0|1}`
- Worker adds `--headless` (no `--host`/`--port`)
- Requires: `GLOO_SOCKET_IFNAME` + NCCL RDMA env vars + `/dev/infiniband`
- Scripts: `/tmp/vllm-dp-head.sh`, `/tmp/vllm-dp-worker.sh`
- Tested: int4-AutoRound 122B (34.7 GiB/node, 45.95 GiB KV/node)

**397B on 2x Spark (community):** int4-AutoRound vLLM TP=2 ~26-30 tok/s (best), Q2_K llama.cpp ~15.6, Q4_K_XL ~11, NVFP4 broken on sm_121a, FP8 needs 4 nodes.

### Spark Arena Recipes (Mar 2026)

**Repo:** `eugr/spark-vllm-docker` — community YAML "one-click deploy" recipes for DGX Spark.
**Local clone:** `/home/tom/llm/spark-vllm-docker/` (spark-1), `~/spark-vllm-docker/` (spark-2)
**Usage:** `./run-recipe.sh recipes/<name>.yaml --setup -n <head-ip>,<worker-ip> -d`
**122B recipes:** `qwen3.5-122b-fp8.yaml` (FP8, current), `qwen3.5-122b-int4-autoround.yaml` (int4).
**Build:** Downloads prebuilt wheels from GitHub releases. Falls back to compiling from source for sm_121a. **IMPORTANT (Apr 2026):** Prebuilt wheels can break when torch nightly changes ABI (e.g. `getCurrentCUDABlasHandle` removed in torch 2.12.0.dev20260408). Fix: `--rebuild-vllm` to force source compilation (~25 min).
**IB override:** autodiscover picks all 4 ports — must override `--ib-if` to port 1 only for spark-2↔spark-3.

### Community Dual-Spark Stability (Mar 2026)

- **Build identity > NCCL tuning.** Freeze exact vLLM/FlashInfer versions.
- **FP8 has better TP=2 reports** than AWQ for 122B on dual-Spark.
- Working: persistent caches, `VLLM_USE_AOT_COMPILE=1`, `flashinfer`, `fastsafetensors`, prefix caching.
- **~50s first-request delay** (lazy DAG init). Send warmup request after launch.
- AutoRound needs `spark-vllm-docker` mods + `VLLM_MARLIN_USE_ATOMIC_ADD=1`.
- **vLLM replacing Ray executor** upstream (RFC #35848, Compiled Graph instability). v0.17.0 mp backend doesn't support multi-node TP (only headless DP).
- **v0.17.0 released Mar 7, 2026** with PP fixes, tools/response_format crash fix, MRV2 milestone (not yet feature-complete).
- **Qwen3.5 recipe still recommends `cu130-nightly`** on Spark/Blackwell, not stable tag.
- **Community 35B:** 50 tok/s, 1M context (YaRN), 60h stable on custom build with fastsafetensors.
- **v0.17.0 edge case:** `tool_choice="auto"` returns 400 with hermes parser on Spark.
- **SGLang Qwen3.5 bug tracker (Mar 7):** PP broken, concurrent crash/memory leak, AWQ/NVFP4 bugs.
- Stable paths: single-node quantized, or native headless DP (no Ray).

### Recovery (Feb 2026)

Docker `--restart=no` (auto-restart disabled — caused crash loops). Head entrypoint retries vLLM 3 times.
**Watchdog** (`vllm-watchdog.sh`) on spark-1: polls every 60s, saves crash logs from both nodes to `crash-logs/<timestamp>/`, then calls `deploy-122b-fp8.sh` after 3 fails. ~8 min total recovery.
**Entrypoints:** `vllm-head-entrypoint.sh` (Ray head + vLLM retry), `vllm-worker-entrypoint.sh` (Ray worker with retry-connect).

## LTX-2.5 video (researched Aug 26 2026) — THE FORMULA INVERTS FOR DIFFUSION

**★★ The `tok/s ≤ BW / active_bytes_per_token` law applies ONLY to memory-bound
AUTOREGRESSIVE decode. Video diffusion is COMPUTE-bound and flips every
conclusion about weight streaming.** Not cached locally as of Aug 26.

**Specs:** 22B asymmetric dual-stream DiT (video+audio joint, bidirectional
cross-attn). Distilled = **fixed 8-sigma schedule, DistilledPipeline 8 steps
stage1 + 4 stage2 = 12 forward passes** (vs 30-50 undistilled). Precisions
bf16 / fp8-cast / **NVFP4 (Blackwell-native = GB10)** / comfy int8. Separate
text encoder **gemma4-12b-with-proj** (12B, runs ONCE per gen, evictable) + video
VAE (DiffVAE heavy / Conv light) + audio VAE + duration head.
VAE downsamples **32×32×8, compression 1:192** → 128 latent channels
(8192 px × 3 / 128 = 192 ✓). `num_frames % 8 == 1`, max tested 121 (≈5 s @24 fps),
W/H divisible by 32.

**Latent tokens = (W/32)×(H/32)×((F-1)/8+1).** 1280×704×121 → 40×22×16 =
**~14,080 tokens, generated ALL AT ONCE per step, not autoregressively** — so
"tok/s" is not a meaningful unit here; use s/step and steps/video.

**Why it inverts:** weights are read ONCE PER STEP and reused across all ~14k
tokens → arithmetic intensity ≈ 2L/bytes_per_param ≈ **14,080 FLOP/byte** (bf16)
vs LLM decode's ~2. GB10 ridge point ≈ 125 TFLOPS ÷ 273 GB/s ≈ **458 FLOP/byte**
→ video DiT sits ~30x on the COMPUTE-bound side.

**Consequences:** (1) streaming weights from pooled NVMe costs ~nothing —
22 GB fp8 ÷ 30 GB/s = 0.73 s/step against ~10 s/step of compute, and a DiT has
FIXED layer order so prefetch is PERFECT (no MoE router speculation). (2) But
it's MOOT: 22B fp8 (22 GB) + encoder (12 GB) = **~34 GB, fits one spark easily**;
bf16 ~68 GB also fits. (3) **The real bottleneck is FLOPs:** ~2×22e9×14,080 ≈
620 TFLOP/step → ~10 s/step at ~50% MFU → **~2 min per 5 s clip**. The lever is
NVFP4 (Blackwell-native, ~4x bf16), NOT memory or the fabric. NB our notes
record NVFP4 breakage on sm_121a under vLLM — LTX runs via the LTX-2 package /
ComfyUI / SGLang (SGLang has an LTX2.5 cookbook page), so re-test there.

## Weight Streaming from Pooled NVMe over RDMA (analysed Aug 26 2026)

**Idea:** serve weights from all 3 sparks' NVMes over the 200G fabric into
whichever spark is running the model. **Verdict: only worth it for models that
do NOT fit in 384 GB of combined UMA. Everything currently run is ~9x faster
resident.**

**THE LAW OF DECODE: `tok/s ≤ weight_bandwidth / active_bytes_per_token`.**
Every token reads every ACTIVE weight once. Validated against our own numbers:
122B-A10B-FP8 = 10 GB active/token, GB10 UMA ≈ 273 GB/s → predicts 27 tok/s,
we measure 19-20 at c=1 (~70% eff) = textbook memory-bound. Use this to
sanity-check any streaming proposal BEFORE building it.

**Measured bandwidth tiers (Aug 19 2026 benchmarks):**
| Tier | BW |
|------|-----|
| Local UMA (RAM) | ~273 GB/s |
| Local NVMe QD32 | 9.5-11.5 GB/s |
| One RDMA link | ~12.6-14.2 GB/s (101-114 Gb/s) |
| Dual-rail to one peer | ~26 GB/s |
| **All 3 NVMes pooled into 1 spark** | **~30 GB/s** (9.5+9.0+11.5) |

So streaming is **~9x slower than local RAM**. Consequences: dense 120 GB model
= 0.25 tok/s (hopeless); 397B-A17B int4 (8.5 GB active) = 3.5 tok/s vs the
**15.6 tok/s llama.cpp already gets with weights resident on 2 sparks**;
671B-A37B FP8 (37 GB active) = 0.8 tok/s — slow, but the alternative is
"cannot run at all". Free NVMe across the fleet ≈ 3.9 TB, so capacity is never
the constraint; bandwidth is.

**Batching is the multiplier that makes it viable:** a weight read is amortised
over the whole batch, so streaming is an OFFLINE/BATCH technique, not an
interactive one. Single-stream latency stays bad no matter what.

**Prefetchability differs by architecture:** DENSE = layer L+1 is known while
computing L → perfect prefetch, latency fully hidden, pure bandwidth problem.
MoE = expert choice comes from the router AT that layer → cannot prefetch
without speculation. Mitigations: predict from the previous layer's hidden
state, or keep HOT experts resident (expert popularity is heavily skewed, so a
small LRU cache absorbs most traffic — what llama.cpp `-ot`/KTransformers do).

**Transport — all modules VERIFIED PRESENT on all 3 sparks (Aug 26 2026):**
`nvmet`, `nvmet-rdma`, `nvme-rdma`, `nvme-fabrics` (+ `rtrs-client` on spark-1),
`nvme-cli` at /usr/sbin/nvme. Recipe: `nvmet-rdma` target on the donors,
`nvme connect -t rdma` on the consumer, then md RAID0 across local+2 remote for
aggregate BW. **NVMe-oF target costs the DONOR almost nothing** (NVMe→NIC DMA,
no GPU, minimal CPU) → spark-3 can serve weights while finetuning. That is the
key property: it is the one fabric use that does not need a free GPU.
**GPUDirect Storage is NOT available** (no dma-buf/nvidia-peermem on GB10) but
this matters LESS here than on a discrete GPU: NVMe DMAs into host DRAM which
IS GPU-accessible on UMA → the usual host→device copy disappears.

**Consumer stacks:** (1) **llama.cpp mmap = the only stack that streams at
inference time TODAY, for free** — it mmaps the GGUF and the page cache
demand-pages; point it at the NVMe-oF RAID0 and add `-ot` to pin
attention/shared tensors while experts stream. (2) **vLLM has the MACHINERY but
aimed at the wrong tier** — `vllm/config/offload.py`: `PrefetchOffloadConfig`
(`offload_group_size`, `offload_prefetch_step`, `offload_params={"experts"}`,
async H2D prefetch N layers ahead) and `UVAOffloadConfig` (`cpu_offload_gb`,
zero-copy from pinned host memory). **On UMA both are capacity NO-OPS — "CPU
memory" is the same 128 GB** (same trap as sleep-mode level 1). Backing that
prefetch hook with mmap'd remote NVMe instead of host RAM is the real project.

## Model Cache (Jan 2026)

**spark-2** (~700GB): AWQ Instruct/Thinking (116+117G), NVFP4 variants (127G each), BF16 Thinking (214G), Qwen3.5-122B-A10B: FP8 (119G), AWQ-4bit (75G), NVFP4 (71G)

**spark-3**: AWQ Instruct + Thinking (116+117G), Qwen3.5-122B-A10B: FP8 (119G), AWQ-4bit (75G), NVFP4 (71G)

**SSH:** spark-2 ↔ spark-3 keys configured.

**Working (Mar 2026):** vLLM with cuDNN enabled (sitecustomize.py no longer disables it) + HF_HUB_OFFLINE=1. FP8 KV cache disabled.
**FP8 KV cache: DO NOT USE with Qwen3.5-122B.** Confirmed silent output corruption (SGLang #19603) — garbage output, no error. DeltaNet linear attention in 122B interacts poorly with FP8 KV at smaller hidden dim. 397B works fine with FP8 KV. Use BF16 KV (auto/default).

**Model load:** ~3 min (42 shards) + ~5 min encoder profiling. **TTFT:** ~5s.

**KV Cache:** 25.77 GiB per node, 256K max context, ~51GB total across TP=2

## Qwen3.5-122B-A10B-AWQ-4bit (Feb 2026)

**Status:** RUNNING on vLLM TP=2, spark-2 + spark-3.
**Model:** `cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit` | **Quant:** compressed-tensors
**Script:** `MODEL=cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit ./start-vllm-multinode.sh`
**API:** `http://192.168.110.2:8000/v1/chat/completions`
**Config fix:** `rope_theta: 10000000` in `text_config`.

**Benchmark (Feb 2026 - TP=2, enforce-eager, QSFP):**

| Concurrency | dec/s | p50 |
|-------------|-------|-----|
| 1 | 20.7 | 1.54s |
| 64 | 460.9 | 4.43s |
| 256 | **492.6** | 12.37s |

Peak: **493 dec tok/s** at c=256.

## Qwen3.5-122B-A10B-FP8 (STABLE — Apr 2026)

**Status:** RUNNING on vLLM TP=2, spark-2 (head) + spark-3 (worker). Stable since Apr 9.
**Model:** `Qwen/Qwen3.5-122B-A10B-FP8` | **Container:** `vllm-node` (spark-vllm-docker, native sm_121a)
**Deploy:** `deploy-122b-fp8.sh` → `run-recipe.py qwen3.5-122b-fp8` | **API:** `http://192.168.110.2:8000/v1`

### Exact Versions (Apr 2026)

vLLM `0.19.1rc1.dev121` (source-built Apr 9), torch `2.12.0.dev20260407+cu130`, FlashInfer `0.6.7`, Ray `2.54.1`, spark-vllm-docker `288da8e`.

**Config fix:** `rope_theta: 10000000` in `text_config`.
**MoE:** Native sm_121a — no `VLLM_TEST_FORCE_FP8_MARLIN` needed.
**Memory:** 0.65 util + 8192 batch tokens. jemalloc stabilizes at ~4-5 GiB avail. Min batch tokens = 2096.
**Key flags:** fastsafetensors, flashinfer, prefix caching, enforce-eager, dual-rail RDMA, `VLLM_SLEEP_WHEN_IDLE=1` (critical — drops idle SoC 95→85°C), jemalloc, `RAY_object_store_memory=1073741824`.
**Tool calling:** `--tool-call-parser qwen3_coder`, `--chat-template unsloth.jinja`.
**Generation defaults:** temp 0.6, top_k 20, top_p 0.95, presence_penalty 1.0 (override).
**Reasoning:** `--reasoning-parser qwen3`. Per-request: `extra_body={"chat_template_kwargs":{"enable_thinking": true}}`.
**Source build required (Apr 2026):** Prebuilt wheels broke (torch ABI change). Use `--rebuild-vllm` (~25 min).
**Stability:** Much more stable with spark-vllm-docker (native sm_121a) than stock v0.17.0 (6-57 min). Still occasional compiled DAG crashes (Ray CoreWorker GetObjects timeout → DAG teardown, ~1-4h). Auto-recovered by watchdog.
**Hard crashes — two independent causes (Mar 2026):**
1. **Thermal (uncore ≥95°C):** Uncore handles memory controllers + interconnects. Throttle stalls NCCL allreduce → crash. Correlates with sunny days (direct sunlight on Spark). Uncore ≥96°C is 0.1% of samples — only occurs on crash days. Fix: fan/airflow. Room temp 27°C + sun = crash.
2. **UMA OOM (MemAvail <1 GiB):** NVIDIA driver freezes instead of CUDA OOM (acknowledged, unresolved). Community: `swapoff -a` converts to recoverable OOM-kill.
16/19 crashes in Mar were FULL REBOOTS (system freeze), 3 were vLLM-only (compiled DAG). Distinguish via `node_boot_time_seconds` in Prometheus. DO NOT update to driver 590.x (memory not released after CUDA exit) or March 20 FE update (halves GPU clocks).
**Deploy:** `deploy-122b-fp8.sh` uses `run-recipe.py`. `--no-build` skips rebuild (watchdog). All extra flags (enforce-eager, generation overrides, VLLM_SLEEP_WHEN_IDLE) are in deploy script, not recipe.
**CUDA graphs deadlock (Mar 31):** Without `--enforce-eager`, PIECEWISE CUDA graphs cause silent scheduler deadlock after ~6h under high load (~49 concurrent). Prefills stop permanently while decode drains. GPU goes to 0%, EngineCore spins at 956% CPU. No errors logged. Triggered on v0.18.1rc1.dev196. `--enforce-eager` is both faster AND more stable on multi-node Spark.
**Sage daemon:** `~/git/agent_private/`, systemd `sage.service`. Auto-detects model from `/v1/models` at startup. Was stale from Mar 7 (old int4 model) → 404 retry flood. **DISABLED** (Mar 20).
**Benchmark (Apr 2026, vllm bench serve, 128in/128out):** c=1: 19 tok/s (212ms TTFT), c=16: 132, c=64: 247 (3.6s TTFT), c=256: **341** peak. By prompt len: 128→96, 1K→75, 8K→28, 32K→11 tok/s. 65K+ crashes (UMA OOM). Multimodal c=16: 79 tok/s.
**Memory leak (head only, Mar 2026):** EngineCore grows ~74 MiB/min under sustained prompt_logprobs load. prompt_logprobs bypass prefix cache (full recompute) + allocate [batch×152K vocab] logit tensors unbudgeted by profiler (#5907, closed "not planned"). `BlockHashToBlockMap` is a flat dict (not trie) that never shrinks internal hash table. jemalloc stabilizes at ~4-5 GiB equilibrium. On discrete GPU servers the leak is invisible (1.5 TB host RAM). On UMA it's fatal. Other sources: Request reference cycle (#28726, partially fixed PR #34183), GDN warmup (#36973), UMA profiling bug (#35313).
**Root cause (Mar 22):** prompt_logprobs requests bypass prefix cache (full recompute each request) + `BlockHashToBlockMap` (flat dict, not trie) never shrinks internal hash table. On discrete GPU servers the ~4.4 GB/hr host leak is invisible (1.5 TB free). On UMA it's fatal. vLLM tracking issue #5907 closed "not planned".
**Fix:** LRU-capped `OrderedDict` in `BlockHashToBlockMap` (`vllm/v1/core/block_pool.py`). Branch: `fix-prefix-cache-lru` in `~/llm/vllm/`. Deploy by SCP single file into container (keeps async ViT mount intact).
**Deployed mitigations:** jemalloc `LD_PRELOAD` (`ray/core/libjemalloc.so`), `UCX_MEM_MMAP_HOOK_MODE=none`, `MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000`.
**qwen3_5.py:** Use container's built-in version (our local clone imports from `transformers.models.qwen3_5` which doesn't exist in transformers 4.57.6).
**NVFP4 fix:** Default FLASHINFER_CUTLASS generates E2M1 PTX unsupported on sm_121a. Fix: `VLLM_USE_FLASHINFER_MOE_FP4=0 VLLM_NVFP4_GEMM_BACKEND=marlin VLLM_TEST_FORCE_FP8_MARLIN=1`. Confirmed working on DGX Spark (forum).

**Image benchmark (img_tok/s, 128K encoder cache, 0.70 util):**

| Resolution | c=1 | c=8 | c=16 | c=32 |
|-----------|------|------|-------|-------|
| 256×256 | 108 | 94 | 355 | 541 |
| 512×512 | 161 | 333 | 443 | 575 |
| 1024×1024 | 193 | 399 | 603 | **910** |
| 2048×2048 | 128 | crash | crash | crash |

Peak: **910 tok/s** at 1024×1024 c=32. 2048×2048 c>=8 crashes (Ray timeout).

**PP=2 benchmark (Mar 2026 - enforce-eager, native compiled DAG, single-rail RDMA):**

| Concurrency | dec/s | p50 |
|-------------|-------|-----|
| 1 | 1.6 | 20.2s |
| 4 | 54.7 | 2.3s |
| 32 | **211.2** | 4.8s |
| 64 | 187.0 | 8.2s |
| 256 | 194.1 | 23.8s |

Peak: **211 dec/s** at c=32. c=1 slow due to pipeline bubble. Stability: passed initial benchmark without crashes.

## Qwen3.5-122B-A10B Intel AutoRound int4 (Mar 2026)

**Model:** `Intel/Qwen3.5-122B-A10B-int4-AutoRound` (~67 GB, 62.65 GiB loaded)
**Status:** RUNNING single-node on spark-2 (STABLE). `inc` backend + MarlinLinearKernel.
**Container:** `vllm/vllm-openai:cu130-nightly` (v0.16.1rc1.dev111)
**Memory:** 62.65 GiB model, 19.46 GiB KV (211K tokens), 0.70 util.
**API:** `http://192.168.110.2:8000/v1/chat/completions`
**Thinking:** `--reasoning-parser qwen3`. Disable: `enable_thinking: false`.
**Multi-node UNSTABLE:** TP=2 crashes ~27-40 min, DP=2 ~24 min (MoE EP NCCL sync).
**Single-node is the stable deployment** for this model. 0.85 util → hard freeze.

## Qwen3.6-35B-A3B-FP8 on the Aug-2026 stack — CURRENT on spark-2 (since Aug 23 2026)

**Upgrade research Dec 5 2026 (SSD KV offload: not now; vLLM 0.34; NVFP4; Qwen4-35B-A3B; prod load stats; 14.5 % of requests end on `length`; MTP head unused): `notes/2026-12-05-upgrade-research.md`.**
**Qwen4 research Dec 9 2026: `notes/2026-12-09-qwen4-fp8-kv-offload-research.md`.** BF16 + FP8 are in the NAS HF
cache. FP8 needs gpu-mem >= 0.75 (or `--engram-config '{"disk_offload": true}'`), the day-0 `qwen4` image or vLLM
nightly >= 0.36, and `--kv-cache-dtype fp8` (nvfp4 KV fails on GB10). NVFP4 weights ~2x faster in community
benches. KV offload: on GB10 only the NVMe tier adds room, and hybrid+QSA offload has open corruption bugs: not in prod.
**MEASURED Dec 9 (spark-3, production replay at 0.55, same note): Qwen4 NVFP4 `RadixArk/Qwen4-35B-A3B-NVFP4` =
the candidate** (+28-35 % requests/h, +60 % output tok/s vs prod Qwen3.6, MMLU-Pro 79.7 vs 77.2, vision OK on
driver 580); Qwen4 FP8 is KV-starved under our load. Needs `--max-num-batched-tokens 16384` (MTP drops the default
to 2048). KV offload test (Qwen4 FP8, CPU + NVMe tier, external pruner): 0 leaks in 2,880 answers, cache hits 8 % -> 90 %.
Bench scripts `qwen4-bench/` (run on spark-3; the workload holds real prompts and stays OUT of this public repo).
`Qwen/Qwen3.8-Flash-Next` (BF16, 180B dense params, 360 GB) is in the NAS HF cache (done Dec 15). BF16 fits no
single Spark; `Qwen/Qwen3.8-Flash-Next-FP8` (186 GB) would need TP=2 across two Sparks; a 4-bit build fits one.
**★ Solo scheduling since Dec 18 15:16 (Tom's go): image `vllm/vllm-openai:qwen4-solo` (`SOLO=1`, the default in deploy-qwen4.sh; `SOLO=0` = plain `qwen4`; rollback = git history).** Requests with `priority` <= -10 or `vllm_xargs.solo` get steps of their own, others are paused meanwhile (keep their KV), not preempted. **Since Dec 28 (Tom) a share of the GPU's time instead of 300 s alone: 90 % at the user's message, falling to 25 % (half of the way at 114 s), one clock for all calls of an answer** (`vllm_xargs` solo_start / solo_end / solo_patience_s / solo_clock). The share is kept with vLLM's GPU time per step, so `SOLO=1` needs `METRICS=1`. Same restart: `--encoder-cache-size 262144` (was one 12 MP photo: every photo of a chat was encoded again each turn) and `NUMPY_MADVISE_HUGEPAGE=0`. Rollback: on the vLLM host `docker tag vllm/vllm-openai:qwen4-solo-20261218 vllm/vllm-openai:qwen4-solo` + deploy-qwen4.sh of 9215b8f + the patch's `rules.yaml` of ece8c2d9. Control API `GET/POST spark-2:8000/solo` (list, pause, priority, clear); rules (e.g. Open WebUI = solo) in agent_private `vllm_solo/rules.yaml`, copied by the deploy, re-read live. voice_api sends priority -10. Everything: agent_private `vllm_solo/results.md`.
**PRODUCTION since Dec 15 2026 19:03 (Tom's go): `./deploy-qwen4.sh [check|stop]`** = RadixArk NVFP4 on
`vllm/vllm-openai:qwen4` as container `vllm_node`, GPU_MEM 0.55 (KV 30.85 GiB = 2,492,214 tokens, 9.51x @262K; Qwen3.6
had 4.27M at 0.65: raise GPU_MEM if `kv_cache_usage_perc` runs high), startup 293 s, spark-2 MemAvailable 8 -> 32 GB.
**Served ONLY as `RadixArk/Qwen4-35B-A3B-NVFP4` (Tom: no alias for the old id, logs must name the model that really
answered; clients ask `/v1/models`, the public package `served-model` = github.com/tom-doerr/served-model).** No
`--reasoning-effort-map`: vLLM sets enable_thinking=(effort != "none") AFTER mapping, so none->off = 400 conflict;
Qwen4 takes efforts low/high/xhigh only; thinking off = `chat_template_kwargs.enable_thinking=false`. kvobs on (needs
the Python API server: `RUST_FRONTEND=1` only with `KVOBS=0`; nas-infra 8c17b29 fixed it for the new `KVCacheGroup`).
`vllm-watchdog.sh` redeploys `deploy-qwen4.sh`; rollback = `./deploy.sh --no-build` (Qwen3.6). Smoke test Dec 15:
thinking on/off, tools, image, DSPy, /kvobs OK. **Single stream: 28-29 tok/s, TTFT 0.17-0.19 s with spark-2's LTX
video renderer idle; 15 tok/s, TTFT 0.3-0.5 s while it renders (GPU time-slicing, vLLM gets ~44 %).**
**KV offload, Dec 15 (NVFP4 0.55, replay c64, off/on interleaved, GPU tenants logged in `qwen4-bench/results/
repeat-offload/`): ON was FASTER, 492/536 vs 228/360 req/h, 227/256 vs 126/186 generated tok/s at the same ~63
running, prefix hits not higher.** (The first "332 vs 492, worse" compared against the Dec 9 baseline: days aren't
comparable, repeat interleaved.) Suspect: the connector forces KV layout BLNHC (default LBHNC);
`VLLM_KV_CACHE_LAYOUT=BLNHC` alone: single stream unchanged (48.3 vs 49.1 tok/s); under load maybe +10-20 %
(r3-BLNHC 191 vs 155-186 tok/s), NOT proven: KV size is set at startup from free memory, so neighbours' memory
(MiniCPM 21.5 GB) shrank r5's KV to 1.76M and gave 38 preemptions. Fix KV size before testing again.
**Dec 25: GPU sharing + step profile (`notes/2026-12-25-gpu-sharing-and-step-profile.md`, scripts `gpu-share-bench/`):** at 64
requests 33 % of a decode step is the fp32 recurrent state, 27 % the experts; with one request two thirds are BF16 matmuls (a
checkpoint with FP8 dense layers is the next thing to test). `--use-replayssm` is SLOWER on GB10 (+15-30 % step time).
`--long-prefill-token-threshold 4224 | 2112`: token gap p99 2.8 -> 2.0 | 1.2 s for ~5 % output; not in production. Two busy
jobs time-sliced on one GPU lose 11-27 % against taking turns. **This vLLM image cannot be a CUDA MPS client on driver 580**
(hangs: its own libcuda 595). `qwen4-bench/patches/ctx-retry`: the engine waits for contiguous memory instead of dying.
**Dec 16-17 tuning (`notes/2026-12-16-qwen4-tuning.md`, every production window in `qwen4-bench/prod-deploys.jsonl`,
compare with `qwen4-bench/prod_window_stats.py`):** production default = MTP1 + `draft_lm_head_quantization: nvfp4`
(lossless; single stream +15-30 %). **vLLM on :8001 behind `llm-router` (:8000) since Dec 17 04:11Z**; `deploy-qwen4.sh`
drains it in the router first (DRAIN_WAIT), `SPEC_JSON=` sets a test window's speculative config, `LABEL=` records why.
MTP k>=2 starves KV under batch load (each request holds 2+k SSM state blocks per Mamba group: TTFT 6 -> 108 s at c64);
`--mamba-ssm-cache-dtype bfloat16` halved the hybrid block (2112 -> ~1056 tokens): 0 preemptions, prefix hits 7 -> 30 %,
TTFT p90 68 -> 5.5 s, MMLU-Pro equal; long-context quality check pending before production. Single stream best =
MTP k4 + lm_head nvfp4 (prose ~55, code ~80, json ~97 tok/s; k>=5 needs the QSA ring fix and gains nothing):
the interactive-instance setting. DFlash2 runs with our port (`qwen4-bench/patches/dflash2/`, arm.sh `PATCH_DIR`):
single stream ~= MTP k4, but at c64 acceptance collapses (0.14) and MMLU-Pro fell 0.81 -> 0.775: not usable.
ReplaySSM rejects speculative decoding on GDN. **Public write-up (configs + numbers only):
https://gist.github.com/tom-doerr/a3893c7ad2ddfa6f631feca363580143** (Dec 17). spark-3 bench programs: `qwen4-bench/tune*-blocks.sh` via
`gated-blocks2.sh` (now waits for a quiet GPU: other MPS clients halved single-stream numbers).
**Single stream, spark-3 bench (Dec 15, `prod-gap.sh`, renderers off): MTP 49 vs 26 tok/s without (keep it);
Rust 50.5, Python 45.8, Python+kvobs (= prod) 47.3, slow cores 49.4, fast cores 49.6, 2100 MHz 47.8, n-gram
table in memory 48.9 (noise +-2-3).** spark-2 production gives 28.8 with the renderer "idle" (15 while it
renders): frontend, CPU, clock, driver (same 580.159.03), kernel, image are ruled out; suspect was time-slicing
against spark-2's MPS server (9-14 % SM even when idle): `mps-interference.sh` (Dec 15) was INCONCLUSIVE (its MPS
load clients never ran, nothing verified they did; soarm-vision3d at 13-42 % SM cost ~32 %, roughly in proportion).
**Dec 16: spark-2's video renderer STOPPED (user) → vLLM ~144 → ~300 tok/s generated at 62-70 running (10 min
each; log `~/qwen4-bench-data/vllm-watch-20261216.txt`).** Its per-clip model staging also starved spark-2's RAM (0.6 GiB
at 09:22, vLLM down 09:21-09:47; the watchdog's first redeploy hit "name already in use"). **Engram `disk_offload`
is NOT the bottleneck:** prod reads its rows per step from the model files (`ngram_embedding.py` `_read_rows`: fadvise
+ serial preadv); the 19.1 GiB table was ~0 % in page cache and vLLM did ~3.7k SSD reads/s (205 µs), but pinning it
(`qwen4-bench/engram_pin.py`, mlock, 10 min) gave 0 reads/s and ~270 vs ~309 tok/s (noise). Page-cache warming alone
doesn't hold (98 % → 35 % in 5 min). The quiet probe never ran (no quiet minute before 08:00). Next, if wanted: a
load generator that verifies its SM share. spark-1 runs Timeslice
SHORT; spark-2/3 Default (the short slice is a sudo one-liner, only worth staging once interference is shown).
**spark-3 bench neighbours not paused by gpu-run: `qwen-metric-api` (69 % SM while scoring: stop it, gated-blocks2
does), MiniCPM (voice app, 19-21.5 GB; since Dec 15 it unloads within ~15 s of a gpu-run/gpu-claim:spark-3
claim, and after 30 min idle), depth3d, soarm-vision3d (socket-activated, 13-42 % SM when woken).** Driver for gated blocks: `gated-blocks2.sh UNIT 'CMD'...`
(yields to idea-rank input, releases the claim). systemd-run expands a leading `$WORD`: use absolute paths.
Pipeline-parallel over spark-2+3 assessed and NOT recommended (GPU time-slicing with renderers, slowest stage sets the
pace, coupled failure); two independent replicas behind a prefix-affine router is the scale-out option.
**opencode on spark-1 (Dec 17 2026):** `~/.config/opencode/opencode.json` (legacy `provider`/`npm` form, opencode
1.18.32) points at **vllm-hold-proxy** (`127.0.0.1:8013` -> `http://spark-2:8000`; nas-infra
`services/vllm-hold-proxy`: holds requests while vLLM restarts, so opencode agents survive crashes/redeploys).
opencode defaults custom models to **text-only input** — pasted/read images are refused with "this model does not
support image input" unless the model entry declares them: `modalities` (`input: ["text","image"]`, `output:
["text"]`), `tool_call`, `attachment`, `reasoning`, `limit {context 262144, output 65536}`. The schema REQUIRES
`limit.output` whenever `limit` is set; keep it far below context (vLLM 400s when prompt+max_tokens > 262144 —
never set output to the full 262144). Image input verified end-to-end Dec 17 (read tool + 64x64 PNG -> "Red");
the model card carries `vision_config` (`Qwen4MoeForConditionalGeneration`), thinking streams in the OpenAI
 response's `reasoning` field (qwen4 parser). Config backup: `opencode.json.bak-20261217-image-input`.
 OTel telemetry (spans -> Arize Phoenix, Dec 17 2026): see the **Arize Phoenix** section below — config flag
 `experimental.openTelemetry: true` + `otel-phoenix-proxy` on :6007 (OTel JS exports JSON; Phoenix takes
 protobuf only).
**opencode reasoning effort = xhigh since Dec 17 2026 (Tom's call):** model-entry
`options: {"reasoningEffort": "xhigh"}` — opencode 1.18.32 merges the model's `options` record into the request
body (camelCase -> snake_case), so it becomes the top-level `reasoning_effort` the qwen4 encoder reads. Verified
by body capture (throwaway proxy :8015 -> :8013): main AND title/small-model requests both carry xhigh (small_model
shares the entry). Provider-namespaced keys (`openai-compatible`/`openai`/`openaiCompatible`) do NOT map — they
pass through as junk body fields; use the bare camelCase key only. The 1.18.32 model schema has no `variants`/
`settings` fields; `options` is the only always-on lever (built-in openai-compatible variants would send
reasoningEffort high/max anyway, and `max` 400s here). Backup: `opencode.json.bak-20261217-xhigh`.
**opencode "thinking loops" (Dec 24 2026; research, numbers, sources: `notes/2026-12-24-qwen4-thinking-loops.md`):** Qwen4
finishes its plan, then repeats "Let me write." / "OK." until opencode's 32,000-token output cap (up to 84 min, no tool call).
Known problem of the model on every engine: it copies the short filler lines that ended its PREVIOUS thinking block (our data:
next block loops 78 % of the time after 8+ such lines, 0.4 % after none). Not caused by xhigh.
**Never set `preserve_thinking: false` against it (user; tried and removed Dec 24):** Qwen4 is meant to see its earlier thinking,
and the empty blocks make it skip thinking. **Running in `vllm-hold-proxy` (user's go, Dec 24):**
(1) it drops the REPEATED lines from the earlier thinking opencode sends back and keeps everything else (not the published
loop-guard rule, which cuts everything after the 2nd repeat: on our data 34k characters of real thinking in healthy blocks);
(2) at the 34th repeated line in a block (or no new text at all) it resends with `thinking_token_budget`, so vLLM closes the
thinking and the model acts; (3) it caps every request's thinking at the output limit - `ANSWER_TOKENS` (the longest answer so
far), since a step can also deliberate WITHOUT repeating itself until the limit and end with nothing. Limits come from our
traces (`fit-loop-threshold`; re-run it now and then, ANSWER_TOKENS is a record that moves). **Restart the proxy only with its
`restart-when-idle`** (a plain restart loses the running step). Log: `journalctl --user -u vllm-hold-proxy |
grep -E "thinking (loop|cap)|repeated lines"`. Other clients (idea-rank, Open WebUI) are not covered. **`/tokenize` ignores `reasoning_content` (send
`reasoning`), `/v1/chat/completions` takes both.**
**Qwen4 effort semantics (Dec 17 2026, read from the checkpoint + measured):** no Jinja template anywhere —
`Qwen4Renderer` (vllm/renderers/qwen4.py) requires the snapshot's NATIVE encoder (`encoding_qwen4.py`); an
effort level is literally one inserted system message, "Reasoning effort is set to <level>."
(`REASONING_INSTRUCTIONS`), "off" additionally renders assistant turns with thinking off. The encoder's
`THINKING_MAPPING` is deterministic: **(None, None) -> "high"**, so any client sending neither
enable_thinking nor reasoning_effort (opencode does) runs at exactly **high**, every request carrying that
system line; conflict pairs ((False, low/high/xhigh), (True, off)) raise "conflict thinking settings" = the
Dec 15 400s. Pipe-probe at prod sampling (temp 1.0): reasoning_tokens default 93/253 vs low 49, high 86,
xhigh 223 — spread is sampling noise, the mapping is exact.
**Online effort-level performance (researched Dec 17 2026):** AA Intelligence Index (Alibaba Cloud API):
xhigh 25 / high 23 / low 23 / off 14; time per task 31.8/23.6/28.6/13.5 min; first answer token
53.2/45.1/24.7/2.6 s; output tokens per task 205k/153k/183k/75.7k. **low is a trap for agentic work:**
same index as high but MORE tokens/task and slower wall time (Qwen's card warns retries/failures eat
the savings; only first-token latency improves). Kaitchup Dec 17 2026 (BF16, 2x RTX PRO 6000, vLLM+MTP):
high matches xhigh on non-agentic (LiveCodeBench v6, SciCode, AIME 24-26, GPQA, MMLU-Pro) for ~same
tokens; xhigh only pulls ahead on agentic tasks (more completed); off could not finish an agentic run
(looping) and is far worse everywhere. Unsloth field report Dec 4 (GGUF Q4_K on RTX 4090, 20 traps,
temp 0): low 95 % pass / 346 tok per pass vs high = xhigh 100 % / ~580-592. RadixArk NVFP4 card
validated AT effort=high (GSM8K 98.5 vs BF16 99.0, AIME 2025 88.33 = BF16, TB 2.1 66.57 avg@4) —
prod's default (high) is the vendor-validated point; xhigh only an opt-in for the hardest agentic work.
Effort select per request: top-level `reasoning_effort` or `chat_template_kwargs.reasoning_effort`
(vLLM/SGLang both accept).

**REPLACED Dec 15 2026 19:03 by Qwen4 NVFP4 (`deploy-qwen4.sh`, block "Qwen4 rollout" above); this section is
history.** **Status until then: RUNNING single-node (solo, TP=1), `http://spark-2:8000/v1`, model id
`Qwen/Qwen3.6-35B-A3B-FP8`.** **gpu-mem 0.65 since Dec 10 2026 21:58Z** (user call: more KV cache; room made by STOPPING spark-2's `rospider-room`,
~18 GiB: keep it stopped at 0.65): **KV 42.98 GiB = 4,267,783 tokens = 2,148 blocks** (16.28x @262K; at 0.55: 928
blocks). Restart needed ~79 GiB FREE (not available): touch 92 GiB anonymous memory first. Before that, 0.55 from
Oct 17 2026 20:27Z (user call: spark-2 also ran the
idea-rank FLUX renderer on :8910, ~23 GiB GPU at 2048²). At 0.55: KV 19.89 GiB = 1,976,009 tokens (7.54x @262K);
the engine holds 73 GiB GPU under load (6 GiB above 0.55 x 121.7, before at 0.70: 91.3 GiB) + ~8 GiB host RSS;
spark-2 MemAvailable 7.3-7.7 GiB. 0.70 (Aug 28 - Oct 17) gave KV 37.33 GiB = 3.71M tokens, used Oct 10-17 at
p99 65 % / max 86 %, 0 preemptions. Stop BOTH the renderer and vLLM before raising it again.
Switched BACK from Qwen3.8-27B on Aug 23 (user call) after
the measured comparison below: the dense 27B was 3.4x slower per token and completed 46%
fewer requests/hour on the same workload.
**Deploy: `~/llm/deploy-qwen3.6-35b-a3b-fp8.sh` (= `deploy.sh`, the watchdog target).**
It keeps the two wins from the Qwen3.8 era: the **`vllm-node-aug` image** (vLLM
0.26.1rc1.dev1105, transformers 5.15, torch 2.13, clone `spark-2:~/spark-vllm-docker-aug`)
and **gpu-mem 0.80** — recipe is upstream's `qwen3.6-35b-a3b-fp8` (`-t vllm-node-aug`,
`--solo --tp 1`, `--max-num-batched-tokens 65536`; the int32 overflow of vllm#53390 cannot
trigger on this MoE, its per-expert intermediate is tiny).
**Result vs the old 0.50 deployment of the same model: weights 34.5 GiB, KV 49.08 GiB =
4,875,481 tokens, 18.6x concurrency @262K — 30x the token capacity it had at gpu-mem 0.50
(12.6 GiB / 164K).** First measurements after the switch: TTFT 0.24 s, 9.2 tok/s single
stream on a busy engine, 264 tok/s aggregate generation + 2,800 tok/s prefill at 40
concurrent, KV usage 10%, zero waiting. spark-2 MemAvailable ~7 GB under load.
The old pre-Aug-22 path (`deploy-qwen3.6-35b-fp8.sh`, image `vllm-node:20260409`,
gpu-mem 0.50) still exists as a fallback if the new image ever misbehaves.

## Qwen3.8-27B-FP8 (Aug 22 2026) — tried for ~15 h, reverted Aug 23

**Status: NOT RUNNING (reverted Aug 23 2026 — too slow, see the comparison below; the
29 GB model stays in spark-2's HF cache and `deploy-qwen3.8-27b-fp8.sh` still works).**
Was: single-node (solo, TP=1) on spark-2, clients `http://spark-2:8000/v1`
(Tailscale Service name `vllm.tail620cfa.ts.net:8000` once approved — see ~/CLAUDE.md
"Service endpoints").** Model `Qwen/Qwen3.8-27B-FP8` (dense 27B, Qwen3.5 hybrid-GDN
arch, native VLM, MTP head, 262K ctx; 29 GB in spark-2's HF cache).
**Deploy:** `~/llm/deploy-qwen3.8-27b-fp8.sh [stop|--no-build]` (= `deploy.sh`, the
watchdog target); recipe `~/llm/qwen3.8-27b-fp8.yaml` (source of truth, scp'd to
`spark-2:~/spark-vllm-docker-aug/recipes/` on every deploy). **Needs the Aug-2026
image `vllm-node-aug`** (vLLM 0.26.1rc1.dev1105 nightly of Aug 22, transformers
5.15, torch 2.13, built from a FRESH upstream clone `~/spark-vllm-docker-aug` with
`build-and-copy.sh -t vllm-node-aug --use-wheels`, 58 min on spark-2's 8.7 MB/s WAN) —
Qwen3.8 needs transformers ≥5.8, so the Apr-9 `vllm-node` image (kept as
`vllm-node:20260409`, old checkout `~/spark-vllm-docker` with the user's local mods
left untouched) cannot load it. One user mod replicated in the new clone:
launch-cluster.sh `--rm` → `--restart unless-stopped`.
**Flags:** gpu-mem **0.60** → weights 28.9 GiB, **KV 33.6 GiB = 494K tokens (vs 12.6 GiB /
164K on Qwen3.6)**, 1.89x concurrency @262K; `--max-num-batched-tokens` **32768** — this is only the PREFILL CHUNK per scheduler
step, NOT the context: `--max-model-len` stays 262144 and a **237,018-token prompt was
served correctly** (441 tok/s prefill, right answer retrieved; 106,850 tokens @500 tok/s).
**★ 65536 is an int32 OVERFLOW BUG, root-caused Aug 22:** vLLM's `act_quant` fusion pass
replaces SiluAndMul+block-quant with the CUDA op `silu_and_mul_per_block_quant`
(`csrc/libtorch_stable/quantization/fused_kernels/fused_silu_mul_block_quant.cu`) whose
token offsets are 32-bit: `token_idx * (hidden_size*2)` with stride 2×17408 = 34816
overflows at token **61,681** (2^31-1 / 34816) → wrapped negative read → Xid 31
`FAULT_PTE ACCESS_TYPE_VIRT_READ` during the profiling dummy run (the inductor
autotune frame in the traceback is only the sync point, not the culprit). Sibling
kernels (`activation_kernels.cu`, `fused_layernorm_dynamic_per_token_quant.cu`) already
use int64. **Proven by A/B on this box:** 65536 + default fusions = crash; 65536 +
`-cc.pass_config.fuse_act_quant=false` = **starts and serves** (KV 27.9 GiB, act_quant
fusion lost); 32768 + both fusions = starts and serves (KV 33.6 GiB). So the ceiling is
per-model — any model with 2×intermediate ≥ 32768 crosses it at 65536 tokens. 32768 chosen
= keeps both fusions AND the larger KV, and matches the Spark-community Qwen3.8 recipe;
61440 would also be safe but leaves no margin. **FILED upstream: https://github.com/vllm-project/vllm/issues/53390;
FIXED there by PR #53409 (merged Aug 28 2026, first release v0.29.0). The `vllm-node-aug` image
(0.26.1rc1.dev1105 of Aug 22, what spark-2 serves, read back Oct 2) predates the fix, so the ceiling
holds for dense models until that image is rebuilt from ≥ v0.29.0** (write-up
`~/llm/upstream-report-fused-silu-mul-int32.md`, standalone repro
`~/llm/repro_int32_silu_mul_block_quant.py` — boundary confirmed on hardware: 61,681
tokens OK, 61,682 = illegal access; a faulting kernel in a separate CUDA context does
NOT disturb the running vLLM server). Override per-deploy without editing the
recipe: `EXTRA_VLLM_ARGS='--max-num-batched-tokens 61440 -cc.pass_config.fuse_act_quant=false'
./deploy-qwen3.8-27b-fp8.sh --no-build` (vLLM takes the LAST occurrence of a repeated flag);
NB `--compilation-config '{...}'` cannot be passed through run-recipe (its str.format
templating mangles the JSON) — use the `-cc.x.y=z` dotted form.
MTP `{"method":"mtp","num_speculative_tokens":3}` (acceptance 52-72% measured);
`--tool-call-parser qwen3_xml --reasoning-parser qwen3`, flashinfer, fastsafetensors,
prefix caching (mamba cache mode auto=`align` → **attention block = 800 tokens →
prompts shorter than 800 tokens NEVER hit**, repeats of a 4.9K prompt hit 4000
tokens, TTFT 4.1 → 0.87 s; hits also show up only from the 2nd repeat), chunked
prefill, async scheduling, bf16 KV (fp8 KV deliberately NOT used: Qwen3.5-122B
corruption precedent), jemalloc LD_PRELOAD auto-detected, `VLLM_SLEEP_WHEN_IDLE=1`,
presence_penalty 1.0 override kept from the 3.6 deploy. Recipe JSON needs `{{ }}`
(run-recipe uses str.format). NO chat-template mod (the repo template carries
enable_thinking / preserve_thinking / reasoning_effort).
**Measured (Aug 22, production load, 21-36 concurrent):** aggregate gen 28-63 tok/s
avg, peaks 173 tok/s, prompt 500-1860 tok/s; a cold engine JIT-compiles Triton
kernels (eagle/rotary/FLA gating) on the FIRST requests → TTFT 56-230 s for ~2 min
after every (re)deploy. ⚠ This dense 27B is far slower per token than the 35B-A3B
MoE it replaced (Qwen3.6 peaked 341 tok/s @c=256) — the throughput drop is the model
choice, not a bug; NVFP4 (+30 % per forum) or DFlash draft are the known levers.
spark-2 memory: MemAvailable 35 GB right after start → 22 GB after 15 min of load
(allocator growth) at gpu-mem 0.60 — raise to 0.65-0.70 only with that in mind.
**Watchdog gotcha:** `vllm-watchdog` redeploys `deploy.sh --no-build` after 3 fails —
during an experiment's 4-5 min downtime it WILL overwrite the experiment with the
default recipe (it did, Aug 22 17:02). `systemctl --user stop vllm-watchdog` first.
**kvobs (Dec 10 2026):** `deploy.sh` loads a plugin + middleware that report which request, from which client,
holds how many KV blocks (`GET :8000/kvobs`; `kvtop` on spark-1; `KVOBS=0` deploys without it). Source and rules:
nas-infra `services/vllm-kvobs/README.md`. **Restart gotcha (Dec 10):** right after the old engine exits, the new
one can fail at CUDA init (OOM in `init_device`, or "Free memory ... less than desired GPU memory utilization"):
page cache took the freed memory. Touch ~32 GiB of anonymous memory on spark-2 (python mmap), free it, redeploy.
**Hard-coded model ids rewritten** (dotfiles `scripts/served-model-name`): soarm
dspy_arm/tools_*, x_twitter insight scripts, aichat, llm-cli yaml, opencode.json;
long-running clients that cached the old id (x_twitter `dspy-post-pipeline-worker`,
interactive `idea-tui`s) 404 until restarted — vast.ai defaults stay Qwen3.6.
**★★ BEFORE/AFTER vs the Qwen3.6-35B-A3B MoE it replaced — MEASURED from Prometheus
(same production workload, LOAD-MATCHED buckets, Aug 22-23 2026).** Windows: 3.6 @0.50
Aug 22 00:00-16:20 (16.3 h) vs 3.8 @0.80 Aug 22 20:10 - Aug 23 07:50 (11.7 h); rows below
are the concurrency-32-39 bucket (n=37 vs 25 fifteen-minute samples), which removes the
"was it just busier?" confounder — every other bucket (24-31, 40-47, 48-55) shows the
same ratios.

| metric (concurrency 32-39) | Qwen3.6-35B-A3B | Qwen3.8-27B | change |
|---|---|---|---|
| inter-token latency p50 | 136 ms | 468 ms | **3.4x slower** |
| per-stream decode | 7.4 tok/s | 2.1 tok/s | −71% |
| aggregate output | 185 tok/s | 114 tok/s | −38% |
| prefill | 1515 tok/s | 758 tok/s | −50% |
| TTFT p50 | 2.3 s | 8.7 s | 3.8x |
| E2E p50 | 80 s | 152 s | 1.9x |
| requests completed | 851/h | 463/h | **−46%** |
| prompt tokens/request | 5633 | 4370 | (workload, −22%) |

**Mechanism: decode is memory-bandwidth-bound and a dense 27B reads ~8x more weight bytes
per token than a 3B-active MoE** (~27 GB vs ~3.5 GB at FP8; GB10 has ~273 GB/s → ~10 tok/s
single-stream ceiling for the dense model, measured 5.8 tok/s while also serving
production). MTP recovers some of it (52-57% acceptance measured) and is already on.
Levers if the speed matters more than the model: NVFP4 weights (+~30% per NVIDIA forum),
the DFlash draft recipe (`z-lab/Qwen3.8-27B-DFlash2`, 8 spec tokens, in eugr's README),
or going back to an A3B-class MoE. Prefill is also 2x slower, so long-context work costs
double.
**The gpu-mem 0.60 -> 0.80 raise (Aug 22 19:47) was a clear win WITHIN the new model:**
preemptions 55/h -> 0, waiting queue 5.7 -> 0.1 reqs, prefix-cache hit rate 8% -> 33%,
E2E p50 190 s -> 103 s. ITL p50 got marginally worse (441 -> 490 ms) because more requests
now run concurrently — the right trade. Cost: spark-2 MemAvailable ~5 GB under load
(was 22-35 GB at 0.60); 0.85 hard-froze this box historically, so 0.80 is the ceiling.

**★ KV cache on NVMe — MEASURED Aug 22, NOT ENABLED (opt-in `KV_NVME=1 [KV_NVME_MTP=1]
./deploy-qwen3.8-27b-fp8.sh`, recipes `qwen3.8-27b-fp8-kvnvme[-mtp].yaml`, validator
`kv_nvme_validate.py`).** vLLM-native `OffloadingConnector` + `TieringOffloadingSpec`
(8 GiB CPU tier = /dev/shm mmap, fs tier `~/.cache/vllm/kv_nvme` on spark-2's NVMe),
needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` (recipe env; launcher sets
True) and `PYTHONHASHSEED=0`. Works WITH MTP on this nightly (scheduler excludes the
draft groups' trailing chunk). Findings: overhead negligible (1.2 GB/min written,
0.06 s/min offload time, lookup delay ~0), temperature-0 text identical across 3
repeats and across a restart, BUT (1) **the fs tier has NO capacity control — 30 GB in
~25 min under load (~1.7 TB/day)**, needs an external pruner; (2) production prompts
are <800 tokens → 0 hits either way; (3) cross-restart serve from disk could not be
shown (post-restart TTFT 230 s = JIT storm + 36 queued requests). LMCache rejected
for now: hybrid+disk silent-corruption bugs open (#4247/#4674/#4701). Revisit when a
pruner exists and long-prefix agent traffic dominates. Files are root-owned → delete via
`docker run --rm --entrypoint sh -v ~/.cache/vllm:/x vllm-node-aug -c 'rm -rf /x/kv_nvme'`.

## Qwen3.6-35B-A3B-FP8 (Apr 2026)

**Status:** SUPERSEDED Aug 22 2026 by Qwen3.8-27B-FP8 (section above); was RUNNING single-node (`--solo --tp 1`) on spark-2.
**Model:** `Qwen/Qwen3.6-35B-A3B-FP8` (35B total, 3B active per token)
**Deploy:** `deploy-qwen3.6-35b-fp8.sh` | **Recipe:** `qwen3.6-35b-a3b-fp8.yaml`
**API:** `http://192.168.110.2:8000/v1`
**Key diffs from 122B:** 0.50 gpu-mem (vs 0.65), no FP8 KV cache, reasoning-parser qwen3.
**gpu-mem (Jun 2026):** 0.50 in deploy script (had drifted to 0.70 → ~90 GiB → spark-2 at OOM
edge / 0 free; restored to 0.50 → ~64 GiB used, ~34 GiB available, KV 12.6 GiB / 164K tokens,
2.46x concurrency @ 262K ctx). Recipe default is also 0.7 but the `--gpu-mem` CLI flag overrides it.
**Redeploy (no race):** can't kill the spark-1 watchdog (`vllm-watchdog.sh`, policy-blocked), so to
redeploy with new settings: edit the script, then `ssh spark-2 'docker rm -f vllm_node'` — the
watchdog detects 3 fails (~3 min) and redeploys via `deploy.sh --no-build` (single deployer, no
collision on the `vllm_node` name). ~5-6 min to healthy.
**Cached on:** spark-1, spark-2, spark-3 (35G each, copied from NAS).

## Qwen3.5-35B-A3B-FP8 (Feb 2026)

**Status:** NOT running.
**Model:** `Qwen/Qwen3.5-35B-A3B-FP8` (35B total, 3B active per token)
**Container:** `vllm/vllm-openai:cu130-nightly` (v0.16.1rc1.dev111)
**Script:** `./start-vllm-fast.sh` | **Memory:** 34.71 GiB, 0.70 util (default), KV cache 816K tokens.
**Benchmark (single-node):** Peak 631.7 dec/s at c=256. TP=2: 657.2 dec/s.
**Stability:** Single-node ran 2+ hours stable. TP=2 crashed after ~42 min (compiled DAG).
**FLA warning:** First request slow (~30s warmup). `fla/ops/utils.py` shape mismatch warning — cosmetic.

## Qwen3.5-27B-FP8 on spark-3 (Mar 2026)

**Status:** RUNNING single-node on spark-3, port 8000.
**Model:** `Qwen/Qwen3.5-27B-FP8` (27B dense) | **Container:** `cu130-nightly`
**Memory:** 28.51 GiB model, 51.94 GiB KV cache (212K tokens), 0.70 util.
**API:** `http://192.168.120.3:8000/v1/chat/completions`
**Reasoning:** `--reasoning-parser qwen3`, `--enforce-eager`.
**Benchmark (single-node, Mar 2026):** Peak **253 dec/s** at c=256, p50 23.9s.
Wins at high concurrency vs 122B int4 (1.4x at c=64+), loses at low c (dense vs MoE).

## Qwen3.5-0.8B on spark-1 (Mar 2026)

**Status:** RUNNING single-node on spark-1, port 8000.
**Model:** `Qwen/Qwen3.5-0.8B` (0.8B dense) | **Container:** `vllm/vllm-openai:cu130-nightly`
**Memory:** 1.72 GiB model, 0.1 util, 4K context, enforce-eager.
**API:** `http://localhost:8000/v1/chat/completions`
**Grafana:** http://localhost:3000/d/vllm-spark1 | **Prometheus job:** `vllm-spark1` (scrape job REMOVED from the NAS Prometheus on Oct 2 2026: the target had been down for weeks; re-add it to `/pool/services/prometheus/config/prometheus.yml` if a model is served on spark-1:8000 again)
**Benchmark (single-node, Mar 2026):** Peak **655 dec/s** at c=64.

## Qwen3.5-397B-A17B-NVFP4 (Feb 2026)

**Model:** `nvidia/Qwen3.5-397B-A17B-NVFP4` (~224 GB). On all 3 sparks.
**Script:** `./start-vllm-pp3.sh` | **Container:** `vllm/vllm-openai:qwen3_5-cu130`
**Env:** `VLLM_USE_FLASHINFER_MOE_FP4=0 VLLM_NVFP4_GEMM_BACKEND=marlin VLLM_TEST_FORCE_FP8_MARLIN=1`
**Topology:** spark-2 (head) + spark-1 (worker1) + spark-3 (worker2), PP=3
**Status:** ABANDONED. spark-1 only has ~58 GB free (needs ~75 GB/stage). NCCL IB cross-cable QPs also fail in triangle topology (use NCCL_NET=Socket for PP).

## Qwen3.5-397B-A17B llama.cpp Deployment (Feb 2026)

**Status:** RUNNING. Q2_K via llama.cpp RPC across spark-2 + spark-3.

**Script:** `./start-llamacpp-multinode.sh [model_path]`
**Env vars:** `NP=16` (parallel slots), `CTX_SIZE=` (auto-fit), `MMPROJ=<path>` (vision)
**Containers:** `llamacpp-head` (spark-2), `llamacpp-rpc` (spark-3)
**Image:** NGC vllm:26.01-py3 base + mounted `~/llama.cpp/build/bin/`
**API:** `http://192.168.110.2:8000/v1/chat/completions`
**Open WebUI:** http://localhost:7070 (model auto-discovered via OpenAI API)
**Metrics:** `--metrics` flag, Prometheus scrapes `:8000/metrics` (`llamacpp:` prefix)
**Build:** `CMAKE_CUDA_ARCHITECTURES=native` → sm_121a (GB10)

**Performance (single):** ~43 tok/s prefill, ~15.6 tok/s decode (64.7ms/tok)
**Model split:** 67 GB spark-2 (CUDA0) + 71 GB spark-3 (RPC0)
**Architecture:** Layer-split (pipeline parallel via RPC), NOT tensor parallel

**Parallel (np=16):** Text 33.5 tok/s at c=16. Image+decode 13.8 tok/s at c=16.

**Vision:** mmproj-BF16.gguf for image input. Max tokens: 4,113 (>=2048px).
Encoding: 512px=2s, 1024px=5.4s, 2048px=24s. Not parallelized across requests.
Video: not supported natively — send frames as multi-image.

**Slot sizing:** np=128→2K/slot (too small for images). np=16→~16K/slot (good).

## Embeddings Server (spark-3, Feb 2026)

BGE embeddings running alongside vLLM worker on spark-3.

**Script:** `./start-embeddings-spark3.sh`
**Model:** BAAI/bge-base-en-v1.5 (768 dim)
**Port:** 8001 | **API:** http://spark-3:8001/v1/embeddings

**Settings:** `--gpu-memory-utilization 0.02 --max-num-seqs 1 --enforce-eager` (minimal footprint)

**Note:** ModernBERT not compatible with vLLM `--task embed`.

## Multi-Model on Dual Spark (Mar 2026)

**★ CORRECTED Aug 19 2026 — "Two TP=2 instances on same GPU pair: NOT
POSSIBLE" was WRONG in one of its three reasons.** No MIG on GB10: TRUE.
"Ray can't share GPUs between TP groups": **FALSE** — `VLLM_RAY_PER_WORKER_GPUS`
(default 1.0, `vllm/envs.py:130`, consumed at `v1/executor/ray_executor.py:161`)
sets the fractional GPU each Ray worker requests; `=0.5` lets two TP=2 groups
place on the same physical GPU pair. "NCCL requires exclusive GPU access":
overstated — separate communicators coexist, but NCCL collective kernels
SPIN on the SMs, so two TP groups time-slicing one GPU can livelock (a
collective can't finish while the peer's kernel is descheduled). That is the
real hazard, not a placement rule.
**The ACTUAL blocker on GB10 is UMA memory, not software.** Both instances'
weights+KV+activations must fit the same 128 GB on BOTH nodes. Measured Aug 19:
spark-2 serving 35B-A3B-FP8 solo at 0.50 util had **1.9 GB MemAvailable** —
zero room for a second anything. Budget rule: `--gpu-memory-utilization` must
SUM to <~0.85 across all instances on a node.
**Mitigations if attempted:** `VLLM_SLEEP_WHEN_IDLE=1` (already in the deploy)
is REQUIRED, not optional — without it each TP group busy-polls at ~96% util
(documented above) and two pollers fight forever. **CUDA MPS is available on
GB10** (`/usr/bin/nvidia-cuda-mps-control` present, compute mode Default,
verified Aug 19, UNTESTED here): MPS runs kernels from multiple processes in
one context instead of time-slicing, which is the specific defence against the
NCCL spin-wait livelock. Each instance also needs its own port + its own Ray
cluster (distinct ports) or shared-cluster placement groups.
**One vLLM instance, two models: NOT SUPPORTED.** Each vLLM process loads exactly one model.
**★ SLEEP MODE IS NEARLY USELESS FOR MEMORY ON UMA (verified in source Aug 19,
`v1/worker/gpu_worker.py:157`).** Level 1 = `allocator.sleep(offload_tags=
("weights",))` → copies weights to a HOST tensor, frees the GPU-side physical
handles. On a discrete GPU that frees VRAM; on GB10 host RAM IS the same
128 GB, so **net physical RAM freed ≈ 0**. Only gain: the host copy is
pageable, so a sleeping model can be pushed to zswap/swap (waking then pays a
swap-in). Level 2 = `offload_tags=()` → discards weights entirely, genuinely
frees RAM, but wake reloads from disk. So on this box, time-sharing = level 2
+ reload cost, NOT the "~0.3-2.5s switch" that discrete-GPU docs advertise.
**Alternatives:** Two single-node TP=1 (one model per Spark), sleep mode level-2
time-sharing, LoRA adapters (same base model only), LiteLLM proxy for routing.
**A tiny model (e.g., 0.8B) CAN coexist** alongside TP=2 as a separate single-node vLLM instance on one of the Sparks — uses minimal memory/compute, no NCCL conflict.

## Instruct vs Thinking Variants

**Current (Feb 2026):** `cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit` on vLLM TP=2

**Qwen3.5-397B-A17B (Feb 2026):** Q2_K GGUF via llama.cpp (working).
vLLM GGUF had GemmaRMSNorm + MXFP4 nibble bugs → garbage output.
Chat template includes `<think>` block (thinking model).

**Qwen3.5 thinking (Feb 2026):** Controlled via `enable_thinking` parameter (not `/think`/`/no_think` like Qwen3).
- **Default ON:** Model generates `<think>...</think>` before responding.
- **Per-request toggle:** `extra_body={"chat_template_kwargs":{"enable_thinking": false}}`
- **vLLM `--reasoning-parser qwen3`:** Separates thinking into `reasoning_content` field. Without it, thinking is inline in `content`.
- **Recommended temps:** 0.6 (thinking), 0.7 (non-thinking). TopP=0.95, TopK=20.
- **Multi-turn:** Chat template auto-strips thinking from history.

## Model Loading on Spark (Slow mmap Issue)

Default vLLM uses mmap (lazy) which is **pathologically slow on Spark** (~8-9 min).

**Fix 1 - Disable mmap (recommended):**
```bash
--safetensors-load-strategy eager
```
Reduces load to ~1-2 min. Uses +20GB RAM.

**Fix 2 - GPU Direct Storage:**
```bash
pip install -U fastsafetensors
--load-format fastsafetensors
```
Can be dramatically faster. May OOM in TP scenarios.

**Fix 3 - Ensure NVMe not overlay:** `df -Th ~/.cache/huggingface` should show ext4.

**Fix 4 - Increase read-ahead:** `echo 8192 > /sys/block/nvme0n1/queue/read_ahead_kb`

**Why slow:** mmap causes page faults, Spark has 50x slowdown for small H2D copies.

## Grafana Dashboard

**Dashboard:** `grafana/vllm-dashboard.json` (UID: `vllm-spark`)
**URL:** http://localhost:3000/d/vllm-spark
**Title:** "Inference Server (spark-2/spark-3)" — unified for vLLM + llama.cpp

**Metrics:** All vLLM queries filter `{job="vllm"}` to exclude spark-1 (0.8B) data. Queries use `or` for `llamacpp:` prefixes. Prometheus jobs: `vllm` (spark-2:8000); `vllm-spark1` was removed Oct 2 2026.

**Exporters:** :8000 (vLLM or llama.cpp), node_exporter :9100 (spark-1/2/3). GPU metrics via `gpu-metrics.sh` → textfile collector (no DCGM on ARM64). Includes throttle counters, SoC thermal zones, P-state, zram backing, RDMA errors.
**Retention:** `--storage.tsdb.retention.time=0d` was believed to be unlimited but means "not set" = 15 days; everything older was deleted until Oct 2 2026, when the NAS instance was set to `100y`. `~/.local/share/prometheus` is the FROZEN old local database (Jul 12-27; never start Prometheus on it).

**RDMA panel:** Uses `node_infiniband_port_data_*` (RDMA verbs counters), not `node_network_*` (Ethernet). Dual-rail aggregate per node.

**Config files:** `~/.config/prometheus/prometheus.yml` (actual), `prometheus.yml` (repo copy). `systemd/node-exporter.service`, `systemd/gpu-metrics.service`

**Thermal zones (ACPI):** TSOC (SoC/temp0-1), TS0E/TS0P (CPU cluster 0 E/P, temp2/3), TS1E/TS1P (cluster 1, temp4/7), TGPU (temp5), TUNC (uncore, temp6). Critical trip: 104°C. **Uncore (temp6) is crash predictor** — ≥95°C correlates with full system freezes (0.1% of samples, only on crash days). Avg 86°C, max 97°C. Head (spark-2) runs ~11°C hotter than worker. GPU throttle counters: `node_gpu_throttle_sw_power_us`, `_sw_thermal_us`, `_hw_thermal_us`. GPU clocks: `node_gpu_clock_mhz` (max 3003 MHz, typically 2385 MHz under load = power-capped).

**Export:** `curl -s -u admin:admin123 http://localhost:3000/api/dashboards/uid/vllm-spark | jq '.dashboard' > grafana/vllm-dashboard.json`

**Import:** See `grafana/README.md`

## NAS Metrics (Jun 2026)

`node-nas` job scrapes `nas.tail620cfa.ts.net:9100` (containerized
`prom/node-exporter`, host-net, `/:/host:ro`) → md/RAID, hwmon temps, fs, NFS,
btrfs, disk IO, cpu/mem/net.

**Custom dm-cache** metrics (node_exporter can't see lvmcache) via textfile
collector: `nas-dmcache-exporter --loop` (5s) writes
`/var/lib/node_exporter/textfile_collector/nas_dmcache.prom`. Source/unit/run-script
in **NAS** `~/git/private/nas/`, symlinked to `/usr/local/sbin` +
`/etc/systemd/system`; svc `nas-dmcache-exporter.service`. Container recreated w/
`--collector.textfile.directory=/host/var/lib/node_exporter/textfile_collector`
(run-script `nas-node-exporter-run.sh`).

Metrics: `nas_dmcache_{dirty_ratio,dirty_blocks,total_blocks,read_hits_total,
read_misses_total,write_hits_total,write_misses_total,promotions_total,
demotions_total,migration_threshold_sectors}`.

**Dashboard:** `grafana/provisioned/nas-dashboard.json` (UID `nas-cache`,
file-provisioned via `~/.local/share/grafana/conf/provisioning/dashboards/nas.yaml`
→ path `~/llm/grafana/provisioned`). http://localhost:3000/d/nas-cache

**SMART** (per-disk health): `nas-smart-exporter --loop` (300s) → `nas_smart.prom`.
Metrics `nas_smart_{healthy,reallocated_sectors,pending_sectors,udma_crc_errors,
power_on_hours,temperature_celsius,nvme_percentage_used_pct,nvme_available_spare_pct,
nvme_media_errors}`. Same deploy (NAS `~/git/private/nas/` + symlinks, svc
`nas-smart-exporter.service`). Dashboard panels 5-6.

**Alerts:** `prometheus-nas-alerts.yml` (6 rules: disk SMART failed, reallocated /
pending sectors, UDMA CRC errors, cache dirty >=99% for 1h, dm-cache exporter stale).
Referenced from live `~/.config/prometheus/prometheus.yml` `rule_files:`. Visible in
Prometheus Alerts tab + dashboard panel 7 (firing-alert count). **Push:** `nas-alert-bridge`
(systemd --user on spark-1, polls firing alerts every 60s) → self-hosted **ntfy**
(Docker `ntfy` on spark-1 `:8090`, topic `nas-alerts`, 24h cache). Subscribe in the ntfy
app: server `http://spark-1.tail620cfa.ts.net:8090`, topic `nas-alerts`. Bridge + unit: moved to a
private infra repo on Oct 28 2026 (unit still symlinked into `~/.config/systemd/user/`).

## Notes

**OOM killers:** Inactive on spark-2/spark-3 (unlike spark-1). Only kernel OOM kicks in.

**SGLang vs vLLM (Jan 2026):** vLLM is more stable for multi-node AWQ. SGLang hangs after NCCL init.

**`--async-scheduling` (Jan 2026):** NOT compatible with multi-node - forces mp executor which expects multiple local GPUs.

**Cost vs OpenRouter:** ~$0.53/hour savings ($382/month). Break-even ~31 months at current load.

## Helicone (Jan 2026)

**Status:** Dashboard works, ai-gateway missing (no ARM64 build).

**Container:** `helicone/helicone-all-in-one:latest`
**Ports:** Web :3001, Jawn API :8585, Kong :8100
**Config:** `helicone/docker/.env`

**Workaround:** Use header-based logging instead of proxy since ai-gateway not available on ARM64.

## Arize Phoenix (runs on NAS; opencode telemetry wired Dec 17 2026)

**Phoenix itself runs on the NAS:** `arizephoenix/phoenix:12.31.2`, compose `/pool/services/phoenix/compose.yml`,
Postgres = consolidated `nas-postgres`. UI `http://localhost:6006` (also `100.85.146.21:6006`).
spark-1 `~/.config/systemd/user/phoenix.service` is only a **socat forward** (drop-in `20-forward-nas.conf`
-> `nas.tail620cfa.ts.net:6006`); `phoenix-grpc.service` forwards :4317. `systemctl --user {status|restart} phoenix`.

**Ingestion constraints:** `/v1/traces` accepts **protobuf only** (`application/x-protobuf`); JSON -> `415
Unsupported content type` (still true on Phoenix main). There is **no `/v1/logs` endpoint**. Projects are
NOT auto-created per service.name: traces land in the project named by the resource attribute
**`openinference.project.name`** or the `x-project-name` header, else `default`
(`phoenix/utilities/project.py::get_project_name`).

**opencode telemetry chain (all verified end-to-end Dec 17 2026):**
opencode config `experimental.openTelemetry: true` + env `OTEL_EXPORTER_OTLP_ENDPOINT` (read once at module
load; unset -> `Layer.empty`, no spans at all) -> OTel JS `OTLPTraceExporter@0.214.0`, which **hardcodes
OTLP/JSON** (`JsonTraceSerializer`, no protobuf option; upstream still JSON on 1.18.33/35) -> incompatible
with protobuf-only Phoenix -> **`otel-phoenix-proxy`** (`~/llm/otel-phoenix-proxy/server.mjs`, systemd user
service `otel-phoenix-proxy.service`, listens `127.0.0.1:6007`, forwards `http://127.0.0.1:6006`): converts
JSON->protobuf with protobufjs + vendored OTLP protos (`protos/opentelemetry/...`, entry
`collector/trace/v1/trace_service.proto`); gotchas handled: trace/span ids arrive as **hex** strings (->
Buffer), nanosecond timestamps as **strings** (-> `protobuf.util.Long`, exceeds Number.MAX_SAFE_INTEGER);
protobufjs v8 `resolvePath` ignores include paths (overridden); `/v1/logs` accepted-and-dropped (logged,
Phoenix has no logs endpoint). Env in `~/.zshrc` (opencode section):
`OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6007` +
`OTEL_RESOURCE_ATTRIBUTES=openinference.project.name=opencode`.

**What lands in Phoenix (project `opencode`), verified per mode Dec 17 2026:**
| opencode mode | Effect spans | AI SDK spans (`ai.streamText`/`.doStream`) |
|---|---|---|
| TUI (`opencode`) | yes | **yes** |
| headless (`opencode serve` + HTTP API) | yes | **yes** |
| one-shot (`opencode run`) | yes | **no — upstream quirk** (in-process `Server.Default()` path; LLM call runs in a context where the `OtelTracer` service lookup fails -> AI SDK falls back to the global NoopTracerProvider; full 689-span window scan, zero `ai.*`) |

AI SDK span attributes: `ai.model.id`, `ai.model.provider`, `ai.usage` (**incl. `reasoningTokens`** + token
details), `ai.prompt` (full message array), `session.id`. **No `reasoning_effort` attribute** — effort
verification stays with request-body capture (xhigh verified Dec 17, see opencode block above).
Phoenix GraphQL gotcha: `spans` paginates at 100/page with `timeRange` (`pageInfo.endCursor` + `after`);
`first: N` without `timeRange` is capped too — scan windows with cursors or you will falsely conclude
spans are missing.

**Failure modes (no silent fallbacks):** proxy logs every request to the journal and answers 502 on
conversion failure; but OTel `BatchSpanProcessor` drops batches on export failure (diag logger is not
wired into opencode logs) — a dead proxy/socat = silently missing spans. opencode instances started
**before** the env vars existed emit nothing until restarted. opencode 1.18.32 = anomalyco/opencode tag
`v1.18.32` (TS line; v2.x is the Rust rewrite, which exports logs only, no spans — parity doc
`packages/cli-rs/parity/deviations/G11-telemetry.md`).

## Langfuse (Jan 2026)

**Dir:** `~/llm/langfuse/`
**Port:** 3100
**Services:** langfuse-web, langfuse-worker, postgres, clickhouse, redis

`docker compose -f ~/llm/langfuse/docker-compose.yml {ps|up -d|down}`

## vLLM Local Clone (Feb 2026)

**Dir:** `~/llm/vllm/` | **Branch:** `custom` (based on `main` at `05339a7b2`)

**Async ViT encoder patch:** Overlaps image encoding with CPU input preparation using a separate CUDA stream.

Files changed:
- `vllm/v1/worker/gpu_model_runner.py` — async launch before `_prepare_inputs`, sync before `_preprocess`
- `vllm/v1/worker/gpu/mm/encoder_runner.py` — cache-check optimization

**Deploy:** Mount into NGC container: `-v ~/llm/vllm/vllm:/usr/lib/python3/dist-packages/vllm`

**CRITICAL:** This mount is REQUIRED. NGC 25.11 ships transformers 5.3.0.dev0 which removed
`all_special_tokens_extended` attribute. The bundled vLLM 0.11.0 references it in
`transformers_utils/tokenizer.py:99`. The local clone fixes this. Without the mount, vLLM
crashes with `AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`.

**Guards:** Skips async for LoRA, encoder-decoder, mm_processor_stats. Falls back to sync on error.

**Status:** Deployed and tested on spark-2/spark-3 (Feb 2026). No errors under concurrent image load.
