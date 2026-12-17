# DFlash2 port: risks and test plan

Nothing here has been run. All runs below need a GPU on spark-3 and the user's go.

Run them through the existing gate on spark-3:
- `services/resource-control/gpu-run spark-3 NAME REASON -- …` or `gated-blocks2.sh`
- the bench harness `~/qwen4-bench/arm.sh` (spark-3 copy of `~/llm/qwen4-bench/arm.sh`)

Never run them on spark-2.

## Risks (ordered by how likely they are to bite)

1. **Acceptance collapse under concurrency and prefix caching** [E, upstream report]. One report on vllm#73293
   (mnthnx64) has AL ≈ 1.1 at c64, staying broken with prefix caching on. Root cause unknown.
   - Production is c≈60 with prefix caching, so this decides whether DFlash2 has any value for us.
   - Likely suspects [I]: the context-K/V precompute for prefix-cache hits (the drafter's context K/V
     is not recomputed for cached prefix tokens?), and the `DFlashSlidingWindowManager` tail on prefix hits.
2. **Startup failures at K=7.**
   - (a) The QSA ring is fixed by our patch, but the fix is only reasoned, not run.
   - (b) Page-size unification with a BF16 draft group next to the FP8 target groups.
   - (c) Draft attention backend / CUDA graph capture on SM121. SGLang's FP4 draft KV failed capture there.
3. **Target numerics differ with speculation** (verify width 8 vs 1). prestonlogan saw T=0 drift with and
   without the drafter, and "one verified proposal changed target ranks".
   - So bit-identical greedy output is not an achievable pass criterion.
   - Use the near-tie analysis below instead.
4. **Throughput loss at high concurrency even if acceptance is fine.** At c64 the GPU is compute- and
   bandwidth-bound; 8-token verification multiplies target FLOPs. Expect a gain at c1-c8 and possibly a loss at c64.
   - `num_speculative_tokens_per_batch_size` (arm.sh `KSCHED`) can lower K with batch size, if dflash
     accepts it [I: check `supported_options`].
5. **Revision mismatch.** The card evaluated target rev `7d83fac3`; we serve `b5e5f103`. prestonlogan pins
   drafter rev `cb9d9b21`; our cache has `162f0a55` (HF main). Lower acceptance is possible if the weights differ [I].
6. **Memory.** Draft weights add 0.8 GB, plus selector compile and graphs. The draft KV tail is
   ~23 MB/request at BF16. At gpu-mem 0.55 this costs some KV tokens; compare the `GPU KV cache size`
   log line against the baseline (2.49M).
7. **Multimodal requests.** `supports_mm_inputs=False` on the drafter. Check that image requests neither
   crash nor produce garbage drafts.
8. **Patch drift.** The patch is pinned to image `b20a53a612d5`. Any image update needs a re-diff; the files
   are full-file bind mounts, so they would silently override a newer image's versions.
   - Fix: check `sha256sum` of the 3 originals at container start, as prestonlogan does.

## Run recipe (spark-3)

Copy the files to spark-3:
- `rsync -a <this dir>/patched/ spark-3:qwen4-bench/dflash2-patch/`
- for the optional patch: also `rsync -a <this dir>/patched-opt/ spark-3:qwen4-bench/dflash2-patch/`

Then mount each file over the image's copy. Suggested arm.sh addition:

```bash
# PATCH_DIR=$B/dflash2-patch: bind-mount the DFlash2 port files over the image's
if [ -n "${PATCH_DIR:-}" ]; then
  SITE=/usr/local/lib/python3.14/dist-packages
  while IFS= read -r f; do q4env+=(-v "$PATCH_DIR/$f:$SITE/$f:ro"); done < <(cd "$PATCH_DIR" && find vllm -name '*.py')
fi
```

Spec configs to try, in this order. arm.sh builds them from `SPEC=dflash DFLASH_K=… DFLASH_BLOCK=1 LMHEAD_Q=…`; add a
`DFLASH_KV` option to append `,"kv_cache_dtype":"auto"`.
- **A (known good upstream config):** `{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":3,"rejection_sample_method":"block"}`. Draft KV is inherited as FP8. This proves the taps.
- **B:** A with `num_speculative_tokens` 7. This exercises the ring fix (log: QSA ring 16, block size 2240).
- **C:** B with `"kv_cache_dtype":"auto"`, a BF16 draft KV as trained.
- **D:** best of B and C, with `"draft_lm_head_quantization":"nvfp4"` (needs `patched-opt`).
- Each config also with `rejection_sample_method` `standard`, for sampled traffic.

Do not carry `index_share_for_mtp_iteration` over from the MTP config.

## Checks

### 0. Startup log (each arm)

The log should contain:
- `Using Eagle3 auxiliary layers from config: (20, 24, 28, 32, 36)`
- the draft attention backend line, and no `running the draft eagerly` warning
- `GPU KV cache size`, compared against the MTP baseline
- no `Add N padding layers` lines for target groups

The process must not raise `Qwen4Exp captured … aux hidden states` (our count check).

### 1. Tap correctness = acceptance per position (the decisive test)

Inputs:
- 50 GSM8K + 20 HumanEval + 20 MT-Bench prompts
- thinking on (as the card measured) and off
- temperature 0 and T=1/top_p .95/top_k 20
- c=1

Read the counters before and after:
- `vllm:spec_decode_num_drafts`
- `vllm:spec_decode_num_accepted_tokens`
- `vllm:spec_decode_num_accepted_tokens_per_pos` (one series per position)

Then `AL = 1 + accepted/drafts`, and per-position rate = `accepted_per_pos[i] / drafts`.

Expected for a correct tap [E]:

| Config | Greedy AL (GSM8K) | Pooled AL | Comparable source |
|---|---|---|---|
| K=7 | ~5-6 | ~4.5 | card 5.80 / 4.66; PR #72364: 5.9 |
| K=3 | — | — | prestonlogan agent turns: 2.66 tokens/round, 55 % per draft |

The position-0 rate should be ≥ 0.8 on GSM8K.

Failure signatures:
- AL ≈ 1.0-1.3 with a flat profile: the tap is wrong, the layer is off by one, or the embed/lm_head are not shared.
- AL ≈ 1.8-3: looks like an `hc_mean`-style tap.

Optional negative control: start once with `--speculative-config` plus
`"hf_overrides":{"dflash_config":{"target_layer_ids":[18,22,26,30,34]}}`, if that key path works [I].
AL should drop sharply. That proves the measured AL depends on the tap.

### 2. Losslessness (output is the target's)

Greedy identity alone cannot be the criterion (risk 3). Instead, for each spec-on output at T=0
(20 prompts, 512 tokens, thinking off):
- Score the full prompt+output on a spec-OFF arm (same image, same patch, NO_MTP=1) with
  `prompt_logprobs=5`, `max_tokens=1`.
- **Pass:** at every generated position the token is the target's argmax, or within 0.02 nats of it (near tie).
- **Fail:** any token whose target log-probability gap to the argmax exceeds that margin, unless it follows a near-tie fork.
- Also compare against the spec-on arm's own scoring, and diff the spec-on and spec-off outputs.
  At the first divergence, report the top-2 gap (expected: tiny).
- Run the same check for the MTP-1 baseline. Its drift rate is the noise floor the DFlash run must not exceed.

Also:
- `VLLM_BATCH_INVARIANT=1` on both arms, where the kernels honour it (HC kernels check it), to shrink drift.
- Rerun the quality gate `quality_mmlupro.py` (MMLU-Pro subset) and compare with 79.7.

### 3. Performance

- Single stream: `mtp_probe.py` (3 prompt kinds × T0/default, 400 tokens, median of 4 rounds), arms A-D vs MTP1 + nvfp4 head (production).
- Replay c64, 15 min, `replay.py`: output tok/s, req/h, TTFT, preemptions, prefix hit rate, and **AL per position over time** (risk 1). Run with prefix caching on, then off for one block.
- c8 / c16 points, to find the crossover and decide whether a K schedule by batch size is needed.

### 4. Edge cases

- An image request (vision smoke test from the Dec 15 rollout).
- A 100k-token prompt then decode: the draft window is 2048, so the context-K/V tail must survive long prefills.
- Chunked prefill with `--max-num-batched-tokens 16384`.
- Abort and preemption under load: watch for engine errors.
- A restart with the warm compile cache (`~/.cache/vllm-q4`): the selector compiles once.

## Go / no-go for a production window

Go when all of these hold:
- §1 AL ≥ 4 at K=7 greedy (or ≥ 2.5 at K=3)
- §2 passes at the MTP baseline's drift rate
- c64 replay throughput ≥ MTP1 + nvfp4 head, with AL not collapsing over 15 min

Then a labelled production window through `deploy-qwen4.sh`:
- `SPEC_JSON='…' LABEL='dflash2 K=…'`
- plus the bind mounts. **deploy-qwen4.sh has no PATCH_DIR yet: add it the same way as above, user's go first.**
