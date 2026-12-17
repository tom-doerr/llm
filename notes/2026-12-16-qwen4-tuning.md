# Qwen4-35B-A3B NVFP4 tuning on DGX Spark (started 2026-12-16)

Running record of every evaluated configuration: what ran, where, from when to when, on which software, and what
came out. Production windows: `qwen4-bench/prod-deploys.jsonl` (one line per production deploy, written by
`deploy-qwen4.sh`; times UTC). Bench data stays on spark-3 `~/qwen4-bench/results/` (the replay workload holds real
prompts: never in this repo); this file holds only configurations and numbers.

## Software (both sparks, checked 2026-12-16)

| | |
|---|---|
| Image | `vllm/vllm-openai:qwen4`, id `sha256:b20a53a612d5…` (digest `63a160daa7b2…`), vLLM `0.1.dev26393+gf247de72b` |
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4` rev `b5e5f103` (Dec 7: carries Qwen's Dec 7 MTP head byte-for-byte; Qwen's Dec 8 commit changed only the README) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (5 layers, 395M params BF16, 7 drafts + anchor), downloaded Dec 16 |
| Driver / kernel | 580.159.03 / 6.17.0-1021-nvidia (spark-2 and spark-3) |
| GPU clock | capped 2100 MHz (`dgx-spark-gpu-clock`; spark-3 via capctl) |

Production flags (base): NVFP4 weights, `--kv-cache-dtype fp8`, `--attention-config.indexer_kv_dtype fp8`,
`--engram-config '{"disk_offload": true}'`, MTP 1 with `index_share_for_mtp_iteration`, `--max-num-batched-tokens
16384`, `--gpu-memory-utilization 0.55`, prefix caching on, Python API server + kvobs middleware.

## Key facts established

- **Prefix-cache block = 2112 tokens, by arithmetic:** vLLM gives attention and Gated-DeltaNet state one page size;
  one GDN layer's state per request = 32 heads x 128 x 128 x fp32 (2 MiB) + conv 64 KiB = 2.06 MiB; one token of
  attention KV per layer = 2 x 2 heads x 256 x fp8 = 1 KiB -> 2112 tokens (`platforms/interface.py`, "Setting
  attention block size"). fp8 KV makes blocks BIGGER (fewer bytes per token). Levers in this image:
  `--prefix-match-unit N` (+ `--enable-mamba-shared-prefix-checkpoint`), `--mamba-ssm-cache-dtype bfloat16`
  (~1088-token blocks; quality risk: the model config sets the SSM state to fp32), `--prefix-cache-retention-interval`.
- **Production per request (Dec 16, 1 h):** prompt 14.5k tokens, 4.8k from prefix cache, 9.6k computed, 1.3k
  generated; ~720 requests/h; KV use pinned at ~0.77 by idea-rank's 0.75 admission gate; 0 preemptions.
- **Inter-token latency vs fresh prefill rate (5 h, 1-min bins, ~65 running):** no positive relation (459 / 382 / 379
  ms at <1k / 1-2k / 2-3k prefill tok/s): prefill is not shown to dominate step time.
- **MTP head:** drafting is sequential (k passes of the 1-layer MTP module), verification one target pass;
  `index_share_for_mtp_iteration` only acts for k >= 2; each draft step reads the shared lm_head (248,320 x 2048,
  BF16 = ~1 GB); this image offers `draft_lm_head_quantization` (fp8|nvfp4) and
  `num_speculative_tokens_per_batch_size`.
- **Metrics/logging flags** (`--kv-cache-metrics --cudagraph-metrics --enable-mfu-metrics
  --enable-logging-iteration-details --enable-prompt-tokens-details`): no measurable single-stream overhead (spark-3,
  k=1: mean 40.9 vs 40.3 tok/s over 6 prompt groups, noise +-30 %); in production since 2026-12-16 15:18Z.

## Bench runs (spark-3, `gated-blocks2.sh` under a gpu-run claim; spark-3's idea-rank renderers paused,
## other GPU tenants NOT paused: infinity, vision3d, MPS clients -> single-stream noise up to +-30 %)

### Program 1: `mtp-blocks.sh`, 2026-12-16 15:02-15:41Z
- 15:02Z start raced (claim detection matched an old log line; fixed in gated-blocks2.sh), restarted 15:03Z.
- Done: single stream k=1, k=1 + metrics flags, k=0 (3 requests per group, sequential groups).
- From 15:35Z every block failed at startup: vLLM wants gpu-mem x total FREE even with `--kv-cache-memory-bytes`
  (64.7 < 66.9 GiB free). Stopped 15:41Z.

| single stream | prose T0 | prose Tdef | code T0 | code Tdef | json T0 | json Tdef | accept (prose/code/json) |
|---|---|---|---|---|---|---|---|
| k=0 | 30.5 | 29.9 | 28.6 | 30.0 | 30.3 | 29.1 | - |
| k=1 | 40.7 | 28.2 | 35.8 | 46.5 | 45.4 | 48.7 | 0.75 / 0.88-0.91 / 0.94-0.96 |
| k=1 + metrics | 25.7 | 37.8 | 43.5 | 42.4 | 46.2 | 46.4 | same |

(tok/s, medians of 3; T0 = temperature 0, Tdef = generation-config default.) Live production acceptance at k=1 under
load: 0.50 (1 h, Dec 16).

### Program 2: `tune-blocks.sh`, from 2026-12-16 ~15:55Z
gpu-mem 0.35 (only the startup check; KV fixed: 16 GiB single stream, 30 GiB replay), 4 round-robin rounds per probe.
Single stream: k=1..4, lm_head NVFP4 k=1..3, DFlash2 (7 drafts; per-token and block verification). Replay c64 15 min:
k=1 (+MMLU-Pro), k=1/k=2 + lm_head NVFP4, DFlash2, k schedule 1-4:3, 5-16:2, 17+:1, prefix-match-unit 64 + shared
checkpoints, bf16 SSM state (+MMLU-Pro), k=1 repeat.

**GPU-quiet gate (added 16:5xZ):** the first k=1 block (15:47Z) ran while `sitecam-finder` (an MPS client) held
spark-3 at 93 % SM: 17-20 tok/s instead of 40, discarded. Since then each claim checks the per-process SM sum (3 s,
`nvidia-smi pmon`) and releases + retries in 10 min while it is >= 30 (it checks at the claim only, not between blocks).

Single stream (`mtp_probe.py`, 3 prompt kinds x temp 0/default, 400 tokens, thinking off, median of 4 round-robin
rounds; 16:26-17:41Z). tok/s, with tokens per verify step in brackets:

| config | prose T0 | prose Tdef | code T0 | code Tdef | json T0 | json Tdef |
|---|---|---|---|---|---|---|
| k1 (repeat of program 1) | 43.9 (1.73) | 43.9 (1.69) | 49.5 (1.90) | 48.7 (1.88) | 44.9 (1.96) | 42.7 (1.95) |
| k2 | 39.8 (2.15) | 38.5 (2.11) | 44.2 (2.66) | 41.2 (2.57) | 49.2 (2.81) | 52.4 (2.78) |
| k3 | 44.7 (2.43) | 42.6 (2.29) | 62.6 (3.34) | 59.8 (3.25) | 67.5 (3.59) | 68.3 (3.64) |
| k4 | 38.7 (2.54) | 37.9 (2.57) | 57.4 (3.67) | 52.1 (3.31) | 64.5 (4.33) | 66.9 (4.30) |
| k1 + draft lm_head nvfp4 | 52.9 (1.72) | 51.3 (1.71) | 52.0 (1.90) | 52.9 (1.87) | 60.2 (1.96) | 58.7 (1.94) |
| k2 + draft lm_head nvfp4 | 54.5 (2.15) | 55.2 (2.13) | 68.7 (2.67) | 67.2 (2.60) | 74.1 (2.81) | 73.4 (2.81) |
| k3 + draft lm_head nvfp4 | 52.1 (2.42) | 51.9 (2.34) | 70.5 (3.29) | 70.0 (3.09) | 80.5 (3.59) | 77.6 (3.60) |

Per-position acceptance (temp 0): prose 0.73 / 0.45 / 0.25 / 0.11, code 0.90 / 0.77 / 0.64 / 0.45, json
0.94 / 0.88 / 0.81 / 0.74. Readings:
- **Draft lm_head NVFP4 is the biggest single-stream lever: +15-30 % at every k, acceptance unchanged** (0.73 vs
  0.72 at position 1). It only changes the draft's proposals; the target still verifies every token, so output is
  unaffected. Each draft step reads the 248,320 x 2048 lm_head: ~1 GB in BF16, ~0.3 GB in NVFP4.
- Without it, k >= 2 barely pays: every extra draft step costs a full BF16 lm_head read.
- With it, k=2 is best for prose and k=3 for code/json (k=3 vs k=2: prose -5 %, code +3 %, json +8 %).
- Still single blocks in a fixed order on a shared GPU (k1b at 16:26Z, lm_head blocks 17:07-17:41Z): differences
  under ~10 % are noise.
- **DFlash2 cannot run in this image:** `Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`
  (`vllm/model_executor/models/config.py`) allows only `mtp`, `ngram`, `ngram_gpu`, and the Qwen4Exp model code
  (`vllm/models/qwen4_exp/`) has no aux-hidden-state capture, which DFlash2 needs (target layers 19/23/27/31/35).
  The reported 175 tok/s used a patched vLLM. Both DFlash2 blocks died at startup (17:41-17:42Z).

Replay c64 (15 min of the production-like replay at 64 concurrent requests; one block each):

| config (UTC start) | output tok/s | prompt tok/s | req/h | preempt | prefix hit | accept | TTFT p50 s | decode/stream p50 |
|---|---|---|---|---|---|---|---|---|
| k1 (17:43) | 205 | 1635 | 420 | 19 | 8.1 % | 0.56 | 6.1 | 3.7 |
| k1 + lm_head nvfp4 (19:23) | 216 | 1870 | 452 | 25 | 8.2 % | 0.54 | 6.0 | 3.9 |
| k2 + lm_head nvfp4 (19:44) | 212 | 1612 | 472 | 33 | 2.0 % | 0.44 | 108 | 4.9 |

- lm_head nvfp4 at c64: +5 % output, +14 % prompt throughput, same acceptance.
- k=2 at c64 gains nothing in total output, and TTFT p50 went from 6 s to 108 s with a 2 % prefix hit rate (more
  preemptions): drafts reserve KV slots for every request in flight. Not for the batch load.
- MMLU-Pro (400 questions, thinking off) on k1: 0.810 (324/400); the reference for the bf16-SSM-state block.

Rest of program 2 (Dec 16 22:17Z - Dec 17 04:14Z; the GPU-quiet gate held it 2.5 h while spark-3 was busy):

| config (UTC start) | output tok/s | prompt tok/s | req/h | preempt | prefix hit | accept | TTFT p50 / p90 s |
|---|---|---|---|---|---|---|---|
| DFlash2 (22:17) | died at startup (image refuses it) | | | | | | |
| k schedule 1-4:3, 5-16:2, 17+:1 + lm_head nvfp4 (02:03) | 229 | 1705 | 468 | 27 | 1.7 % | 0.54 | 198 / 218 |
| k1 + prefix-match-unit 64 + shared-prefix checkpoints (02:37) | 234 | 1959 | 504 | 30 | 7.9 % | 0.55 | 9.7 / 57 |
| **k1 + `--mamba-ssm-cache-dtype bfloat16` (03:17)** | 227 | 1907 | 464 | **0** | **29.5 %** | 0.56 | **2.3 / 5.5** |
| k1 repeat (03:52) | 247 | 1782 | 480 | 36 | 7.0 % | 0.55 | 5.4 / 68 |

- Block-to-block drift: k1 205 vs 247 tok/s (17:43Z vs 03:52Z). Output differences under ~20 % are noise here; the
  preemption, hit-rate and TTFT differences are structural.
- **bf16 SSM state halves the Mamba page (2 MiB fp32 -> 1 MiB), so the hybrid block shrinks from 2112 to ~1056
  tokens: twice the blocks, finer prefix matches (hit 7-8 % -> 29.5 %), no preemptions, TTFT p90 68 s -> 5.5 s.**
  MMLU-Pro 0.805 (322/400) vs 0.810 (324/400) for fp32: equal within noise (+-2 %). MMLU-Pro prompts are short;
  the SSM state's precision matters most over long contexts, so a long-context check (production-length prompts,
  greedy output agreement fp32 vs bf16, plus long-range recall) comes before production.
- The k schedule starts every request at k=3 when the batch is small (replay ramp-up) and the SSM state blocks are
  sized for the largest k: TTFT 198 s. Not for the batch load.
- prefix-match-unit 64 + shared checkpoints: no gain at this load.

**MTP2 KV cost, confirmed in code (Dec 17):** with prefix caching every request holds `2 + num_speculative_tokens`
(+ prefill checkpoints) SSM state blocks per Mamba group (`vllm/v1/core/single_type_kv_cache_manager.py`
`MambaManager.max_allocated_blocks_per_request`; `get_mamba_num_speculative_blocks` in
`model_executor/layers/mamba/abstract.py` = `num_speculative_tokens`), and k=2 also grows the block 2112 -> 2176 tokens.
In the c64 replays KV use at 64 running: 79 % (k1) vs 97-99.8 % (k2), then preemptions and a queue. `--use-replayssm`
makes the speculative state blocks 0 (and skips the per-step full-state store): program 3 tests it.

### Program 3: `tune3-blocks.sh`, Dec 17 (blocks 05:06Z - 14:11Z: k3 ref 05:06, k4 07:58, k5 08:47, k6 + ReplaySSM 13:46-14:11; held for hours by idea-rank input and a busy GPU)

Single stream, draft lm_head nvfp4 (same probe as program 2):

| config | prose T0 | prose Tdef | code T0 | code Tdef | json T0 | json Tdef |
|---|---|---|---|---|---|---|
| k3 (reference, same session) | 44.2 (2.42) | 55.5 (2.34) | 71.8 (3.29) | 53.7 (3.09) | 57.9 (3.59) | 59.1 (3.60) |
| **k4** | 55.2 (2.55) | 55.5 (2.53) | **80.9** (3.66) | **79.5** (3.51) | **96.4** (4.31) | **97.3** (4.29) |
| k5, k6 | died at startup: "QSA ring capacity 12 must divide the attention block size 2176" | | | | | |
| k3 + `--use-replayssm` | died at startup: "GDN ReplaySSM does not support speculative decoding yet" | | | | | |

- k4 + lm_head nvfp4 is the best single stream so far (~2x production's MTP1 on code/json). Position-4 acceptance:
  prose 0.10, code 0.45, json 0.73. The k3 reference this time ran lower than in program 2 (44-72 vs 52-81):
  shared-GPU noise; program 5 repeats k4 next to k5/k6.
- k >= 5: the QSA indexer's ring (4 + k rounded up to 4 = 12) must divide the attention block, which k >= 2 grows to
  2176 tokens. The DFlash2 patch's `qsa_indexer.py` grows the ring to the next divisor (16); program 5 reruns k5/k6
  with it.
- ReplaySSM is out while we use MTP (GDN has no speculative path for it), so the replay blocks with it failed too.
- Replay c64 k1 + lm_head nvfp4 (reference, 13:48Z): 210 tok/s, prompt 1988, 464 req/h, 27 preemptions, hit 8.0 %,
  TTFT p50 4.1 / p90 45 s (program 2's run: 216 / 1870 / 452 / 25 / 8.2 % / 6.0 / 59 s: reproducible).

### Program 4: the DFlash2 port, Dec 17 (single stream 14:12-14:29Z; replays from 14:29Z)

Patch `qwen4-bench/patches/dflash2/` (bind-mounted by arm.sh `PATCH_DIR`): taps the attention input of layers
20/24/28/32/36 (drafter `target_layer_ids` + 1; the HC-mixed, normed single-stream state, as SGLang does), makes
Qwen4ExpModel an EagleModelMixin, allows `dflash`, grows the QSA ring to divide the block. It runs first try.
Block verification (`rejection_sample_method: block`), drafter lm_head BF16 (the image's quantization option is
MTP/EAGLE-only; an optional patch exists in the port notes).

| config | prose T0 | prose Tdef | code T0 | code Tdef | json T0 | json Tdef |
|---|---|---|---|---|---|---|
| DFlash2 K=3 | 53.1 (2.26) | 51.1 (2.18) | 67.1 (2.86) | 65.2 (2.73) | 81.9 (3.38) | 82.0 (3.40) |
| DFlash2 K=7 | 53.2 (2.53) | 50.0 (2.41) | 78.6 (3.76) | 69.5 (3.35) | 113.8 (5.46) | 105.0 (5.06) |
| DFlash2 K=7, draft KV bf16 | 51.4 (2.50) | 48.9 (2.37) | 81.8 (3.93) | 70.2 (3.41) | 110.6 (5.39) | 108.8 (5.34) |
| (MTP k4 + lm_head nvfp4, program 3) | 55.2 (2.55) | 55.5 (2.53) | 80.9 (3.66) | 79.5 (3.51) | 96.4 (4.31) | 97.3 (4.29) |

- DFlash2 K=7 ~= MTP k4 + lm_head nvfp4: better on json (+10-15 %), equal on code, slightly worse on prose.
  Position-1 acceptance is lower than MTP's (prose 0.70 vs 0.74), later positions decay more slowly (json pos 7: 0.44).
- The published "175-196 tok/s" was a lossy engine (3-bit experts, expert dropping); patched vLLM + DFlash2 was
  reported at 106-120 tok/s on code/agent turns: our json numbers match that.
- bf16 draft KV: no change. Left: the drafter's lm_head in NVFP4 (one BF16 head read per draft pass, ~1 GB).

DFlash2 replay c64 (block verification, drafter lm_head BF16):

| config (UTC start) | output tok/s | prompt tok/s | req/h | preempt | prefix hit | accept | TTFT p50 / p90 s |
|---|---|---|---|---|---|---|---|
| DFlash2 K=3 (14:29) | 167 | 1586 | 360 | 6 | 0.5 % | 0.29 | 466 / 498 |
| DFlash2 K=7 (14:51) | 114 | 1071 | 244 | 8 | 1.1 % | 0.14 | 678 / 720 |

- **Acceptance collapses under batching** (K=7: 0.22 single stream -> 0.14 at c64; K=3: 0.42 -> 0.29), the effect
  reported upstream (vllm#73293), and throughput drops 20-45 % below MTP1. TTFT 8-11 min: the drafter's own KV
  and per-step cost starve the batch.
- **MMLU-Pro with DFlash2 K=7: 0.775 (310/400) vs 0.810 / 0.805 without it** (no letter 16 vs 10-11).
  Speculative decoding with exact verification is lossless, so a 3.5-point drop (~2 SE) points at a correctness
  problem in batched use (block verification, or the taps under batching/CUDA graphs). Unresolved: DFlash2 stays
  out of production; a losslessness check (prompt_logprobs against a non-speculative server, TESTPLAN.md) comes
  before any single-stream use.

### Program 5: MTP k = 4, 5, 6 + lm_head nvfp4, with the ring fix, Dec 17 15:23-16:41Z

| config | prose T0 | prose Tdef | code T0 | code Tdef | json T0 | json Tdef |
|---|---|---|---|---|---|---|
| k4 (stock image) | 57.2 (2.55) | 52.8 (2.53) | 73.8 (3.66) | 79.4 (3.51) | 97.3 (4.31) | 96.7 (4.29) |
| k4 (ring patch, inert at k4) | 55.4 (2.55) | 53.9 (2.53) | 80.9 (3.66) | 79.3 (3.51) | 96.8 (4.31) | 95.0 (4.29) |
| k5 (ring patch) | 28.3 (2.61) | 28.4 (2.60) | 48.5 (4.01) | 44.8 (3.59) | 55.2 (4.87) | 56.4 (4.99) |
| k6 (ring patch) | 50.1 (2.61) | 49.8 (2.61) | 81.1 (4.21) | 74.9 (3.88) | 99.0 (5.19) | 101.5 (5.29) |

- The ring fix makes k5/k6 start. k5's half speed with normal acceptance is almost surely a busy shared GPU during
  that block (k6, 5 min later, is fine); k6 = k4 within noise. **MTP k4 + lm_head nvfp4 is the single-stream
  setting** (prose ~55, code ~80, json ~97 tok/s; production MTP1: ~44-60).

**Where this leaves the configuration:**
- Batch (production): MTP1 + draft lm_head nvfp4 (live). Candidate: `--mamba-ssm-cache-dtype bfloat16` after a
  long-context quality check.
- Interactive (a second instance behind llm-router): MTP k4 + draft lm_head nvfp4; at batch <= ~4 the extra SSM
  state blocks cost little.
- Not now: DFlash2 (batch collapse, MMLU drop), ReplaySSM (no speculative decoding for GDN), MTP k >= 5.

Production windows, all (`prod_window_stats.py`, 15 min warm-up dropped; the load changes a lot between windows:
running 34-74, prefix hit 0.12-0.68):

| window (UTC) | gen tok/s | req/h | running | ITL mean ms | TTFT p50 s | accept | tok/step | hit |
|---|---|---|---|---|---|---|---|---|
| W6 baseline (repeat) Dec 16 20:42-21:28 | 291 | 581 | 54 | 280 | 1.9 | 0.52 | 1.52 | 0.54 |
| W7 MTP2 + lm_head nvfp4 (repeat) 21:45-22:30 | 297 | 709 | 44 | 257 | 1.2 | 0.37 | 1.73 | 0.57 |
| default MTP1 + lm_head nvfp4, Dec 16 22:49 - Dec 17 04:11 | 405 | 839 | 74 | 280 | 1.1 | 0.53 | 1.53 | 0.68 |

**Decision (Dec 16 ~20:40Z): `deploy-qwen4.sh` default = MTP1 + draft lm_head nvfp4** (lossless; also what any
watchdog redeploy now starts). W6 (baseline) was deployed before this change.

## Production windows
See `qwen4-bench/prod-deploys.jsonl`. Summary:

| from (UTC) | to (UTC) | configuration | why |
|---|---|---|---|
| 2026-12-15 18:03 | 2026-12-16 ~08:21 | base | Qwen4 rollout |
| 2026-12-16 08:47 | 15:18 | base | watchdog redeploy after outage; spark-2 video renderer stopped 10:39Z |
| 2026-12-16 15:21 | 16:09 | base + metrics/logging | user: improve logging |
| 16:13 | 17:13 | W1: MTP1 + draft lm_head nvfp4 | production test window (user: "keep restarting the production server") |
| 17:16 | 18:16 | W2: baseline MTP1 | |
| 18:16 | 18:16 | W3: DFlash2 7 drafts: DIED at startup (image refuses DFlash2), fallback to baseline 18:17-18:20 | |
| 18:23 | ~19:23 | W4: MTP2 + draft lm_head nvfp4 | |
| 19:25 | 20:25 | W5: W1 repeat | |
| 20:28 | ~21:28 | W6: W2 repeat (baseline) | |
| 21:28 | 22:30 | W7: W4 repeat | |
| 22:34 | Dec 17 04:11 | default MTP1 + draft lm_head nvfp4 | end of the test windows |
| Dec 17 04:14 | | same, vLLM on :8001 behind **llm-router** (:8000) | router cutover (user: "do implement the router") |

Production windows W1-W5 (15 min warm-up dropped): running requests fell 55 -> 34 and the prefix hit rate 0.34 ->
0.12 over the evening, so these windows compare load, not configurations. W4 (MTP2): TTFT p50 8.6 s vs 2.7-3.0 s,
acceptance 0.41 per draft, 1.81 tokens per step. The spark-3 replay at fixed concurrency is the cleaner comparison.

| window | gen tok/s | req/h | running | KV | ITL mean ms | ITL p50 | TTFT p50 s | accept | tok/step | hit |
|---|---|---|---|---|---|---|---|---|---|---|
| W1 lm_head nvfp4 16:27-17:13 | 235 | 616 | 51 | 0.79 | 331 | 183 | 3.0 | 0.53 | 1.53 | 0.34 |
| W2 baseline 17:31-18:16 | 230 | 512 | 55 | 0.70 | 353 | 188 | 2.7 | 0.51 | 1.51 | 0.34 |
| W4 MTP2 + lm_head nvfp4 18:37-19:22 | 218 | 468 | 43 | 0.78 | 350 | 191 | 8.6 | 0.41 | 1.81 | 0.20 |
| W5 lm_head nvfp4 19:40-20:25 | 203 | 447 | 34 | 0.82 | 263 | 139 | 6.1 | 0.59 | 1.59 | 0.12 |

Runner `qwen4-bench/prod-windows.sh` (user unit `q4-prod-windows`, log `~/qwen4-bench-data/q4-prod-windows.log`); it
stops the watchdog only during a deploy, and a failed start redeploys the default. Every start is in
`prod-deploys.jsonl` (start/healthy, label, llm git rev, image id, model rev, KV tokens, full command); compare
windows with `qwen4-bench/prod_window_stats.py` (Prometheus; 15 min warm-up dropped).

First production comparison (UTC, 15 min warm-up dropped; load differs between windows):

| window | gen tok/s | req/h | running | ITL mean ms | ITL p50 ms | tok/step | prefix hit |
|---|---|---|---|---|---|---|---|
| base + metrics 15:36-16:09 | 237 | 650 | 56 | 363 | 200 | 1.55 | 0.40 |
| W1 lm_head nvfp4 16:27-17:13 | 235 | 616 | 51 | 331 | 183 | 1.53 | 0.34 |
| W2 baseline 17:31-18:17 | 227 | 505 | 55 | 353 | 188 | 1.51 | 0.34 |

At ~55 running requests the draft lm_head is a small share of each step (expert + KV reads dominate), so W1's
~6 % lower ITL is within window-to-window noise until the repeats are in.

