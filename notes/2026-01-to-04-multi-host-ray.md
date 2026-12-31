# One model over several hosts with Ray and SGLang, Jan to Apr 2026

Moved verbatim from CLAUDE.md on 2026-12-31. Superseded for new work by vLLM's own multi-host mode without Ray:
`2026-12-31-split-over-hosts.md`. Kept for the commands, the crash causes and the benchmarks.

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

