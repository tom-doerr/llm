# Qwen4-35B-A3B on one DGX Spark: FP8 or NVFP4, and KV offload (research Dec 9 2026)

Asked: how best to run the FP8 Qwen4 on a Spark, whether FP8 is the right format, and KV cache offloading.
Nothing was deployed. Follows `2026-12-05-upgrade-research.md` (production load numbers are there).

## Downloads (NAS HF cache, `nas:/pool/recovered-oldmain/huggingface-cache/huggingface/hub`)

- `Qwen/Qwen4-35B-A3B` BF16, rev c93e56b8, 113.7 GB: does not fit one Spark for serving (72.7 GB GPU + 41 GB
  n-gram table). Useful only as a quality reference or the source for our own quantization.
- `Qwen/Qwen4-35B-A3B-FP8`, rev 96ea0a85, 60.2 GB (the HF card was updated Dec 7: new MTP module, main weights
  unchanged; community benches used rev 4d35041 = before that).
- NAS tooling: `nas:~/venvs/hf` (huggingface_hub 2.6.0, bootstrapped via pip.pyz: the NAS has no ensurepip);
  units `hf-dl-qwen4-35b-a3b[-fp8]` (systemd-run --user, MemoryMax 2G, HF_HUB_DISABLE_XET=1, --max-workers 1).

## How to run the official FP8 on GB10

Upstream recipe (recipes.vllm.ai `?hardware=dgx_spark_gb10`): needs vLLM >= 0.36.0 = NOT RELEASED (nightly
wheel / `vllm/vllm-openai:nightly`); the day-0 image `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b) is
what every community Spark run used. Our `vllm-node-aug` (0.26.1 nightly) cannot run it; eugr's
spark-vllm-docker has `mods/qwen4` + `recipes/qwen4-35b-nvfp4.yaml` (Dec, origin bd86df8).

Working FP8 command on the day-0 image (GPUwerk / smfworks / OrcaRouter agree):
```
VLLM_USE_RUST_FRONTEND=1 VLLM_ENGINE_READY_TIMEOUT_S=1800
vllm serve Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code --tensor-parallel-size 1 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --gpu-memory-utilization 0.75 --max-model-len <cap> --enable-prefix-caching \
  --disable-flashinfer-autotune --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```
- **`--kv-cache-dtype nvfp4` (the upstream Spark command) FAILS on GB10:** "QSA NVFP4 on SM12x requires
  cake_qsa_nvfp4 kernel sources" (built for sm_120a, not 12.1). Use fp8 KV. Reported by 4 independent sources.
- Memory: weights 39.7 GB + the 20.5 GB n-gram ("Engram") table in PINNED HOST memory by default (~32 GiB
  pinned mapping). **At gpu-mem 0.5 there is no KV room (19 GiB short); 0.75 is the floor for FP8.** KV pool at
  0.75 reported 8.2 GiB (OrcaRouter) to 19.1 GiB (smfworks), unexplained.
  `--engram-config '{"disk_offload": true}'` moves the table to NVMe: frees ~20-32 GiB, -1.5..-4 % decode,
  -20..-25 % cold prefill (weights must be on local SSD).
- Vision: the encoder's FlashAttention has no GB10 build below driver R595 (CUDA 13.2); else `--language-model-only`.
- First start reads 57 GB and can pass the 600 s ready timeout (hence the env var); cached start 3-12 min.
- Client breakers (unchanged from Dec 5): `reasoning_effort` only xhigh/high/low/off|none (`medium` = 400;
  `enable_thinking:false` + `reasoning_effort:"high"` = 400); logit_bias > 1024 entries kills the engine;
  new tokenizer; new model id. Card sampling: thinking T=1.0 top_p .95 top_k 20 presence 0; non-thinking
  T=0.7 top_p .8 presence 1.5.

## FP8 vs NVFP4 (self-reported single-Spark numbers, decode tok/s aggregate)

| | c1 | c8 | c16 | c32 | cold prefill |
|---|---|---|---|---|---|
| FP8 official, MTP3 (GPUwerk) | 38 | ~134 (OrcaRouter, no MTP) | 169 | 262 | ~3.6-3.7k tok/s (smfworks) |
| FP8 official, marlin MoE, MTP3 (LowKey88) | 28 | 133 | | | |
| NVFP4 (HisyamN), dyn. MTP (LowKey88 v1.4) | 74 | 281 | 412 | | 6.4-7.0k tok/s |
| NVFP4 (RadixArk) + DFlash2 (prestonlogan) | 103 | 288 | | | |

- NVFP4 is ~2x decode and ~2x prefill at c8-c16, with ~15 GB smaller weights (more KV). Nobody measured c60-130.
- Quality: no eval exists for the official FP8 (it is Qwen's own release: the safe reference). NVFP4 checkpoints
  are third-party requants (local-inference-lab = eugr's recipe, HisyamN, RadixArk); LowKey88 measured
  perplexity +0-1.5 % and an ambiguous 54-59/100 exact-answer set (run-to-run noise as large as the gap).
- `flashinfer_cutlass` MoE rejects the official FP8's 128x128 block scales: marlin MoE (+45 % at c4 in LowKey88).
- MTP: still positive at c16-32 on vLLM; ALLSmartLLM found MTP=1 > MTP=2 single-stream; LowKey88 uses
  K=2 for 1-4 streams, K=1 above.

**Verdict for our workload (88 in flight avg, 5k-token prompts, prefill-dominated, KV-bound):** NVFP4 weights +
FP8 KV is the likely production format; FP8 is the correctness baseline and the fallback. Decide by a
replay benchmark + quality check on our own prompts, not by these numbers.

## KV offload

- **vLLM offload = an extended PREFIX CACHE, not more room for running requests.** Offloaded blocks are reused
  only by a later request with the same prefix. Our ceiling (KV 73 % avg / 97 % p99, idea-rank throttles at
  75 %) is running sequences: offload does not lift it. Smaller weights, Engram on disk and gpu-mem do.
- **On GB10 the CPU tier adds no memory** (pinned host = the same 128 GB pool). Only an `fs` (NVMe) tier adds
  capacity: `OffloadingConnector` + `TieringOffloadingSpec` (`secondary_tiers: [{"type":"fs","root_dir":...}]`).
  The fs tier STILL has no size cap or eviction (docs Nov 30): needs our own pruner (Aug 22: ~1.7 TB/day written).
- **Hybrid + QSA is exactly where the open bugs are:** local-inference-lab PR #870 (port of upstream draft
  vllm#46960, issue #46951, still open): stale boundary capture + an untransported padded QSA tail ->
  cross-request KV corruption (answers mixing conversations). Also open: vllm#69024 (hybrid tail chunk never
  stored after a CPU-tier load); fixed upstream: #57216 (no hits on hybrids), #52771 (MTP zeroed hits).
  MiaAI-Lab issue #57 (GB10, GLM hybrid): unbounded dirty pages livelocked the host (bound `vm.dirty_bytes`),
  `expandable_segments:False` fatal on GB10 for them (they use True + `--enable-cumem-allocator`), and they
  say NOT to set PYTHONHASHSEED (Triton cache keys) - our Aug setup did set it.
- LMCache MP mode supports GDN hybrids (Qwen3.5-3.8, `--mamba-cache-mode align`), Qwen4 not listed; its FS L2
  has no size limit either; not bit-exact on GDN.
- **Verdict: not in production yet.** If wanted: a test instance only, fs tier with a pruner + write budget,
  `vm.dirty_bytes` bounded, and a corruption test (many concurrent conversations sharing long prefixes,
  temperature 0, compare with offload off) before any client sees it.

## Context at the time

- spark-2 MemAvailable was 3 GB (Dec 9 06:50, vLLM at 0.55 + idea-rank LTX renderer since Dec 6): Qwen4 FP8 at
  0.75 does not fit there beside the renderer. spark-3 is the place for the benchmark (`gpu-run`).

Sources: recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=dgx_spark_gb10, vllm.ai/blog/2026-12-04-qwen4-35b-a3b,
huggingface.co/Qwen/Qwen4-35B-A3B-FP8, orcarouter.ai/blog/qwen4-35b-a3b-dgx-spark-fp8,
gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark, allsmartllm.com/en/engineering/qwen4-35b-a3b-dgx-spark,
github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark, github.com/smfworks/qwen4-dgx-spark,
github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark, docs.vllm.ai/en/stable/features/kv_offloading_usage,
vllm.ai/blog/2026-09-10-tiered-kv-offloading, github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/issues/57,
github.com/local-inference-lab/vllm/pull/870, github.com/vllm-project/vllm/issues/69024,
github.com/vllm-project/vllm/pull/57216, github.com/vllm-project/vllm/pull/52771, docs.lmcache.ai/mp/hybrid_models.html,
eugr spark-vllm-docker origin bd86df8 (recipes/qwen4-35b-nvfp4.yaml, mods/qwen4).

## MEASURED Dec 9 on spark-3 (replay of real production requests, same 0.55 budget for every arm)

Setup: spark-3 with its renderers paused (`gpu-run`), soarm-vision3d + qwen-metric-api stopped for the run (user OK).
Workload: 1,922 real requests from Phoenix (idea-rank + react-sentinel 24 h, twitter pipeline 2 h; 241 with 2 images,
285 thinking): text p50 ~10k tokens, so heavier than production's 5k median. Closed loop at 64 and 128 in flight,
3 min warm-up + 15 min window, server counters from /metrics. Quality: 400 fixed MMLU-Pro questions, thinking off,
greedy, max 2048 tokens. Scripts: `~/llm/qwen4-bench/` (data stays on spark-1 `~/qwen4-bench-data/`, spark-3
`~/qwen4-bench/`: real prompts, never in this public repo).

| | Qwen3.6 FP8 (prod image + flags) | Qwen4 FP8 (official) | Qwen4 NVFP4 (RadixArk) |
|---|---|---|---|
| weights in memory | 34.5 GiB | 37.4 GiB | 25.1 GiB |
| GPU KV at 0.55 | 1.68M tokens | 2.45M | 2.89M |
| MMLU-Pro | 77.2 % | **80.0 %** | 79.7 % |
| answers cut at 2048 tokens | 61 | 4 | 7 |
| c64: output / prompt tok/s | 155 / 1,501 | 196 / 1,300 | **251 / 2,180** |
| c64: requests/h | 384 | 376 | **492** |
| c64: TTFT p50 | 3.6 s | 165 s | **2.9 s** |
| c64: preemptions / prefix-cache hits | 43 / 20 % | 35 / 0.7 % | **0 / 20 %** |
| c128: output / prompt tok/s | 160 / 1,228 | 188 / 1,481 | **243 / 2,050** |
| c128: requests/h | 384 | 416 | **520** |
| DSPy output field missing (c64) | 3/47 | 5/46 | 7/74 |
| image requests | 23 ok | 26 ok | 44 ok, 0 errors |

- **Qwen4 NVFP4 (RadixArk) = the production candidate:** +28-35 % requests/h, +60 % output tok/s, +45 % prefill,
  TTFT at c64 no worse, no preemptions, +2.5 points MMLU-Pro. Qwen4 FP8 is as smart but KV-starved under our load
  (KV 99 % at ~50 running, prefix cache evicted, minutes-long queueing).
- **Vision works on driver 580.178.04** with the day-0 image (the recipe's R595 warning did not apply here).
- Qwen4 cache block = **2112 tokens** (`cache_hit_alignment_tokens`): a prefix hit needs >= 2112 identical tokens.
- Image: `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b). With MTP its default step budget is 2048 tokens:
  pass `--max-num-batched-tokens 16384` (we did). `local-inference-lab/Qwen4-35B-A3B-NVFP4` does NOT load on it
  (`lm_head.weight_scale`; needs eugr's mods/qwen4 + vllm-node), RadixArk does.
- Caveats: one 15-min window per point; Qwen3.6 ran its own production stack (vLLM 0.26, no MTP, 65536 batched),
  Qwen4 the day-0 image with MTP 1 and 16384 batched; the DSPy-field numbers are small samples.

### KV offload test (Qwen4 FP8, GPU KV capped at 4 GiB so 64 x 9k-token dossiers must be evicted)

`offload_check.py`: 5 numeric facts per dossier, 960 questions per pass, a wrong answer equal to another dossier's
fact counts as a LEAK. OffloadingConnector + TieringOffloadingSpec, 8 GB CPU tier + fs tier on spark-3's NVMe.

| pass | correct | leaks | prompt tokens from cache | time |
|---|---|---|---|---|
| offload off | 959/960 | 0 | 8-12 % | 26 min |
| offload on | 960/960 | 0 | 72-90 % (6.4M tokens restored, 61 GB read from NVMe) | ~8 min |
| on + pruner (fs capped 2 GB, files deleted every 10 s) | 959/960 | 0 | 55 % | ~15 min |

- No corruption seen, no server errors; deleted fs files are simply recomputed, so an external pruner
  (`qwen4-bench/kv-prune.sh`) is a workable cap. NVMe writes: 12.5 GB in one 8-min pass.
- Not yet measured: offload under the production replay (only the synthetic test), and NVFP4 + offload.
