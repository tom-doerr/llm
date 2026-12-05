# LLM service upgrade research (Dec 5 2026)

Asked: how to make the spark-2 service faster or better (SSD KV offload, newer vLLM,
quantization, newer model). Nothing was changed on spark-2.

## Production load, last 7 days (Prometheus job `vllm`)

- ~88 requests in flight on average (p95 131); GPU 96 % busy; ~1,900 prompt tok/s + ~230 output tok/s;
  ~135k requests a week.
- Prompts: median 5.0k tokens, p90 15.9k. Output: median 650. Prefix-cache hit rate 58 %.
- Per-token latency p50 322 ms (about 3 tok/s per stream). First token p50 1.8 s, p90 6.8 s.
- KV cache 73 % full on average, 97 % at p99; 407 preemptions. idea-rank holds back its calls at >= 75 %,
  so KV space is its ceiling.
- **14.5 % of requests end on `length` (19.6k of 135k):** the cheapest lever, and not yet traced to a client.
- The model has an MTP head (`mtp_num_hidden_layers: 1`), but the deploy does not enable it.
- The live command runs `--kv-cache-dtype fp8` (from upstream's recipe). No output corruption has been reported.

## KV offload to SSD: not now

- On GB10, "CPU memory" is the same unified pool as the GPU, so only the disk (`fs`) tier adds room.
- vLLM's native `TieringOffloadingSpec` fs tier still has **no size limit or eviction** (docs, Dec 3).
  We measured 1.7 TB/day on Aug 22.
- Hybrid (GDN) Qwen with offload: HMA support was merged May 1 (#41445). Reports say Qwen 3.5-3.8 offload
  is still broken on Aug 20. MTP + external connector raises `External KV connector is not verified yet`.
  PR #38261 (the MultiConnector planner) is unmerged.
- What it would buy: hits on prefixes evicted from the in-memory cache. Shrinking the weights (NVFP4)
  gives more in-memory KV with no disk wear.

## Newer vLLM: worth it

- We run 0.26.1 nightly (Aug 22). The latest release is v0.34.0 (Nov 16).
- What matters for us:
  - fused GDN prefill: 1.16-1.5x for Qwen3.5-family prefill (#66064). Prefill is most of our work.
  - breakable CUDA graphs: 3-9 % lower decode ITL (#51012).
  - the DGX Spark KV-sizing fix: "up to 84 % undersized" (#65413).
  - MTP lookahead prefix hashes (v0.33).
  - NVFP4 KV on SM12x (v0.32).
  - `--max-num-active-seqs` (v0.31).
- **Gotchas:**
  - v0.34 defaults `gpu_memory_utilization` to 1.0 (extensible KV cache). Our deploy must keep passing
    `--gpu-memory-utilization` explicitly (or `--no-enable-extensible-kv-cache`), because spark-2 is shared.
  - `--block-size` now defaults to 64. Check the prefix-cache hit rate after upgrading.
  - Model Runner V1 is gone.
- eugr's spark-vllm-docker origin is at 0238e50 (Dec 4), 40 commits past our Aug 19 checkout.
  It adds recipes: `qwen3.6-35b-a3b-nvfp4`, `qwen3.6-35b-a3b-fp8-dflash`, `qwen4-35b-nvfp4` (with the
  `mods/qwen4` runtime patch), `qwen3.8-flash-next-nvfp4-solo`, `glm-5.3-flash` (dual Spark).

## Quantization: NVFP4

- Qwen3.6-35B-A3B NVFP4: weights 35.0 -> 21.9 GiB. One single-stream benchmark: ~1.6x decode vs FP8
  (MTP=3: FP8 37-40 vs NVFP4 ~63 tok/s). The b12x MoE kernels add only ~3 % over Marlin.
- At our batch size, decode reads nearly all experts every step, so fewer bytes should help.
  Prefill gains are unknown: Marlin is W4A16.
- The 13 GiB saved goes to KV (+65 % at the same GPU_MEM) or back to spark-2's RAM.
- Quality: the checkpoint card says 99-101 % of BF16 on GPQA/LCB. Vision answers were "vaguer" in one test.
  Must be checked on our own prompts.

## Newer model: Qwen4-35B-A3B (released Dec 4)

- 3B active per token, 256 experts, hybrid GDN + "Qwen Sparse Attention" (10 of 40 layers hold KV,
  ~14 KiB/token at FP8 KV, similar to 3.6). 1M native context. MTP head.
- 20 GB n-gram ("Engram") table: `--engram-config '{"disk_offload": true}'` keeps it on NVMe.
  Cost: -1.5 % decode (one report) to -25 % cold prefill (another).
- Weights: FP8 ~60 GB incl. the table; NVFP4 ~43-47 GB, ~25 GiB resident with the table on disk.
- Benchmarks: vs Qwen3.8-27B, DeepSWE 61.8 vs 42.2; Artificial Analysis index 25. Verbose under AA's suite.
  No head-to-head vs Qwen3.6 was found.
- Needs the day-0 image or eugr's mod. No released vLLM supports it yet (PR #71659).
- Measured only up to 8 streams: 253 tok/s aggregate (NVFP4, MTP=2, FP8 draft head). MTP=1 beats MTP=3 on GB10.
- **Client breakers:**
  - `reasoning_effort` accepts only xhigh/high/low/off (or none). `medium` returns 400.
  - logit_bias with more than 1024 entries kills the engine permanently.
  - It needs a new tokenizer (trust_remote_code).
  - The model id changes: `served-model-name`.
- NVFP4 KV fails on GB10 for its sparse attention: keep `--kv-cache-dtype fp8`.

## Proposed path (not started; needs Tom's go)

Benchmark on spark-3 under `gpu-run` (pauses its video renderers), with no production downtime.
Replay a sample of real production requests from Phoenix at c=64-128.
Arms:
1. current Qwen3.6 FP8 on the new image
2. arm 1 + MTP=1
3. Qwen3.6 NVFP4 + MTP=1
4. Qwen4 NVFP4 + Engram on disk + MTP=1

Compare throughput, ITL, TTFT, output length and answer quality.

Sources: vllm.ai/blog/2026-09-10-tiered-kv-offloading, docs.vllm.ai kv_offloading_usage, vLLM v0.34.0 release
notes, vllm#38230/#38261/#41445, github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark,
github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark, allsmartllm.com Qwen4 on DGX Spark,
huggingface.co/Qwen/Qwen4-35B-A3B, github.com/yuyuyUuuuuuuuuuuu/dgx-spark-gb10-vllm-qwen3.6-benchmarks.
