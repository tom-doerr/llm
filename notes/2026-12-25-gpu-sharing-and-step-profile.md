# GPU sharing on GB10 and where a Qwen4 decode step goes (measured 2026-12-25, spark-3)

Scripts and raw numbers: `gpu-share-bench/` (synthetic loads; the replay outputs hold real prompts and were deleted).
Clock ~2090 MHz, driver 580.159.03. One run per cell unless noted, on a machine with other small tenants.

## 1. Do a memory-bound and a compute-bound job fit on one GPU at the same time?

Alone: `mem` (sum over 4 GiB) 209 GB/s, `gemm` (8192^3 bf16) 82 TFLOP/s, `dit` (video-DiT block, 14,080 tokens) 13.3
blocks/s, `alu` (lgamma in L2) 104 Gelem/s. Table = sum of (rate shared / rate alone); 1.0 = as good as taking turns.

| pair | time slicing (default) | MPS, no limits | MPS with SM limits |
|---|---|---|---|
| mem + alu | 0.89 | 0.74 | **1.58** (25 % / 75 %) |
| mem + dit | 0.86 | 0.99 | **1.17** (25 / 75), 1.04 (50 / 50) |
| mem + gemm | 0.73 | 0.94 | 0.97 (25 / 75), 0.90 (50 / 50) |
| mem + mem | 0.85 | - | 0.99 (50 / 50) |
| gemm + gemm | 0.50 (one run, not repeated) | - | 0.78 (50 / 50) |

- **A memory-bound kernel reaches full bandwidth with 25 % of the SMs** (204 of 209 GB/s; 145 at 15 %): most SMs do wait.
- But big matmuls and diffusion need bandwidth too, so only pure arithmetic overlaps freely. Memory bandwidth is the
  scarce resource, not compute.
- **Default time slicing loses 11-27 % whenever two jobs are both busy.** Taking turns loses nothing. MPS without limits is
  unfair (small kernels fell to 2 %), its "low priority" cost more than it gave (total 0.64).
- **vLLM's image cannot be an MPS client here:** it loads its own forward-compat libcuda (595) and hangs in the handshake
  with the host's 580 MPS server; with the host's libcuda it connects but its CUDA 13.2 PTX is refused
  (`cudaErrorUnsupportedPtxVersion`). It needs a host driver >= 595. Upstream also reports two vLLMs under one MPS
  server hanging on GB10 (vllm#73898).

## 2. Where a decode step goes (production flags, MTP1, kernel trace of 8 steps)

| | 1 request | 64 requests, 6k context |
|---|---|---|
| kernel time per step | 39 ms (GPU busy 81 %) | 182 ms (GPU busy 95 %) |
| recurrent (Gated DeltaNet) state, fp32 | 0.6 ms | **61 ms (33 %)** |
| NVFP4 experts | 6 ms | 50 ms (27 %) |
| sparse attention | 0.3 ms | 20 ms (11 %) |
| BF16 dense matmuls | **~26 ms (two thirds)** | 18 ms (10 %) + part of 28 ms "other" |

Production log (792k steps, 37 h): decode-only steps = 74 % of the time; ms by batch 1: 35, 9-16: 81, 33-48: 163, 65-80: 219.
Host activity matters little: only the 5 % of minutes with the highest memory pressure are ~1.5x slower.

## 3. Settings tried

- **`--long-prefill-token-threshold`** (replay at 48 concurrent, 7 min each, KV 24 GiB): off (2 runs) 221 tok/s, token gap
  p95 / p99 1.30 / 2.82 s; 4224 (2 runs) 210, 1.01 / 2.05 s; 2112 (1 run) 208, 0.92 / 1.21 s. Smoother streams for ~5 %
  output (runs of one setting differ by 3-6 %). A simulation had promised 1.1 s at 4224: several long prompts still share a step.
- **`--use-replayssm`** (nightly-82b5942, fp32 state, works with MTP now): **slower on GB10**, step 235 vs 191-204 ms at 64
  requests, 164 vs 126 at 32, 44 vs 34 at 1; KV use -19 %. One server start each. Upstream's gains are from H200.
- **Nightly vs day-0 image:** 64 requests 191-204 vs 188 ms (no gain), 1 request 34 vs 38 ms.

## 4. GPU contexts on fragmented memory

At 38 GiB "free" only 6 of 3,072 huge pages could be made; vLLM died more than ten times in a row in `cuDevicePrimaryCtxRetain`.
**`qwen4-bench/patches/ctx-retry`** (arm.sh `PATCH_DIR`) makes the engine compact and ask again instead of dying: context after
27 retries / 58 s the first time (a spare MPS server's context was released meanwhile), then after 1. Candidate for
`deploy-qwen4.sh` (the "restart fails right after the old engine exits" problem); not in production.
Clients of a running MPS server need no new context.
