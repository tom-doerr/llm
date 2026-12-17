# DFlash2 drafter for Qwen4-35B-A3B-NVFP4 in `vllm/vllm-openai:qwen4`: port notes

Date: 2026-12-17. No GPU was used for this work.

Source was read from the image on spark-3 with `docker run --rm --entrypoint bash … tar`:
- image id `sha256:b20a53a612d5…`
- RepoDigest `vllm/vllm-openai@sha256:63a160daa7b2…`
- vLLM `0.1.dev26393+gf247de72b`

Paths below are relative to `/usr/local/lib/python3.14/dist-packages/vllm/`. Line numbers refer to the unpatched image.

Legend:
- **[V]** verified by reading code or config
- **[E]** read in an external source
- **[I]** inferred, not tested

## 0. Verdict

**Feasible, and the patch is small:** 3 files, about 60 changed lines.
- The image already ships the whole DFlash2 stack: drafter model, speculator, KV manager and hybrid-allocator support.
- The Qwen4 target lacks only two things: (a) `dflash` in its spec-method allowlist, (b) aux hidden-state taps.
- A public patch for exactly this image exists (prestonlogan, §6). It is hash-pinned to 7 files, and the sha256 of each one matches our image [V].
- That patch captures the same tensor SGLang captures [E].

Main unknowns. All are runtime questions that need a GPU run:
- K=7 with the FP8 target KV cache (this patch adds a ring-capacity fix for it)
- a BF16 drafter KV cache next to the FP8 target KV cache
- draft CUDA graphs on SM121
- acceptance under concurrency with prefix caching, which is reported to collapse upstream (§7)

## 1. How the dflash proposer gets target hidden states in this image [V]

1. **Method and config resolution.**
   - Spec config: `{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2",…}`.
   - The draft architecture `DFlash2DraftModel` resolves to `qwen3_dflash2.DFlash2Qwen3ForCausalLM` (`model_executor/models/registry.py:691`).
   - That class declares `speculator_config_class = DFlash2SpeculatorConfig` (`qwen3_dflash2.py:549-551`), so the speculator is `DFlash2Speculator`, which subclasses `DFlashSpeculator` (`v1/worker/gpu/spec_decode/dflash2/speculator.py:196`).
   - The Ricursive rename (`config/speculative.py:803-807`) needs `no_rope_layers`, which our config does not have.
2. **Speculator config.** `DFlashSpeculatorConfig` (`v1/worker/gpu/spec_decode/dflash/config.py`):
   - `uses_target_hidden_states=True`, `uses_aux_hidden_states=True`, `parallel_drafting=True`
   - `num_query_tokens = num_speculative_tokens + 1`
   - `sample_from_anchor=False`, the fill-in layout: the anchor (bonus token) plus K mask queries.
3. **Target taps.** `model_runner.py:327` sets `use_aux_hidden_state_outputs`. After model load, `:436-442` calls `set_eagle3_aux_hidden_state_layers(model, spec_config)` (`v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:19-38`). That function:
   - requires `supports_eagle3(model)`;
   - reads the layer list from `get_eagle3_aux_layers_from_config`, which returns `[i + 1 for i in dflash_config.target_layer_ids]` (`eagle3_utils.py:87-88`), here `[20,24,28,32,36]`;
   - calls `model.set_aux_hidden_state_layers(...)`. The protocol default (`interfaces.py:1846-1858`) asserts that `get_eagle_decoder(model)` finds an `EagleModelMixin` (`interfaces.py:1685`). It looks at `model.get_language_model().model`.
   - **Why this fails for Qwen4 today:** `Qwen4ExpForConditionalGeneration` inherits `SupportsEagle3` through `Qwen3_5ForConditionalGeneration` → `Qwen3VLForConditionalGeneration` (`qwen3_vl.py:1927`). But `Qwen4ExpModel` (`models/qwen4_exp/nvidia/model.py:493`) is not an `EagleModelMixin`, so the assert would trip. The allowlist check (`model_executor/models/config.py:1632-1641`) raises earlier, which is the Dec 16 startup death.
4. **Forward contract.** With aux outputs on, forward must return `(hidden, [aux [T, H], …])`.
   - Consumers: `model_runner.py:2225-2235`; CUDA-graph path `v1/worker/gpu/cudagraph_utils.py:714-732`, which copies each aux tensor into a persistent buffer, and `:884-886`.
   - Each aux tensor's width must be `model_config.get_hidden_size()` = 2048. The FULL-graph staging buffer is `len(aux) * hidden_size` wide (`dflash/speculator.py:100-104`).
5. **Draft side.**
   - `_store_hidden_states` (`dflash/speculator.py:440-466`) concatenates the aux tensors in layer order, giving [T, 10240].
   - `combine_hidden_states` (`qwen3_dflash.py:981-1001`) applies `fc` (10240→2048, no bias) and raises if the width is wrong.
   - `precompute_and_store_context_kv` applies `hidden_norm` and writes each draft layer's context K/V.
   - Query pass: `[anchor, <|MASK|>×K]` (id 248077) is embedded with the **target's** `embed_tokens` (`maybe_share_target_embed`, `dflash/utils.py:60`).
   - Candidates are scored with the **target's** `lm_head` (`dflash/utils.py:62-73`). The draft checkpoint has no embed or lm_head tensors (`has_embed_tokens: false`).
   - DFlash2 extras (`qwen3_dflash2.py:146-294`, `:461-571`): 2-tap grouped convs around attention and around the MLP, and a rank-256 candidate selector that walks a top-16 lattice.
   - The checkpoint's 81 tensors map 1:1 onto these modules [V, safetensors header].
   - **Conv position period = `num_query_tokens`** (`qwen3_dflash2.py:262`). That equals the trained `block_size` 8 only when K=7. For K<7 the first K+1 positions keep their meaning, so it is a truncation, not a mismatch [I].

## 2. Drafter config (`RadixArk/Qwen4-35B-A3B-Dflash2`, cached rev `162f0a55` on spark-2/3) [V]

- `DFlash2DraftModel`, model_type `qwen3`.
- 5 layers, hidden size 2048, 16 query heads / 2 KV heads, head_dim 128, intermediate size 6144.
- BF16, 395.2M parameters (0.8 GB).
- `is_causal: true`. Every layer is `sliding_attention` with window 2048, which maps to `DFlashSlidingWindowManager` (`v1/core/single_type_kv_cache_manager.py:1352`).
- `dflash_config`:
  - `block_size 8` (anchor + 7)
  - `target_layer_ids [19,23,27,31,35]`
  - `mask_token_id 248077`
  - conv kernel 2, conv group 16
  - selector rank 256, selector top-k 16
  - `output_multiplier 1.0`, no softcap
- 5 layers are concatenated: `fc.weight [2048, 10240]`.
- Card [E]: greedy acceptance length (AL) 4.66, pooled (GSM8K 5.80, MT-Bench 3.01). Conditions:
  - GB300, block verification, BF16 draft KV
  - target rev `7d83fac3`; we serve rev `b5e5f103` (Dec 7). Whether they differ beyond the README is not checked [I].
- Card: the SGLang draft must keep a BF16 KV cache; an FP4 KV cache fails CUDA-graph capture.

Target (`RadixArk/Qwen4-35B-A3B-NVFP4`, rev `b5e5f103`) [V]:
- 40 layers, hidden size 2048, `hc_count 4`, `hc_lowrank 256`.
- `full_attention` (QSA in vLLM) at layers 3,7,…,39; GDN (`linear_attention`) everywhere else.
- **The tap layers 20/24/28/32/36 are GDN layers.**
- PLE on 0-based layer 1. MTP: 1 layer.

## 3. What exactly to capture in Qwen4Exp

How the residual works (`models/qwen4_exp/nvidia/hyperconnection.py`, `model.py:367-441`, `:626-759`) [V]:
- The residual is 4 streams, `[T, 4*2048]`. It starts as the embedding repeated 4× (`model.py:656`).
- Each layer's attention input `block_input [T, 2048]` comes from `attn_hyper_connection.mix` or `combine_and_mix` (`hyperconnection.py:242-283`; called at `model.py:401/405`). The steps:
  1. per-stream Gemma RMSNorm
  2. low-rank down projection → SiLU → up projection → sigmoid gate
  3. gated mean over the 4 streams
- There is no separate `input_layernorm`.
- Combines are delayed: a layer returns `BlockOutput` + injection logits instead of the combined residual.

**Tap = `block_input` of layer L = t+1.** It is captured right after the attention-stage mix (after PLE, after the SP gather) and before the GDN/attention call.

Evidence:
- **SGLang** [E] (`python/sglang/srt/models/qwen4_exp.py`, `_prepare_attn_stage`) runs `hidden_states = self.attn_boundary.prepare(...)` and then `captured.capture(hidden_states)`.
  - `prepare` is "the normalized, gated mix of the streams" (`layer_boundary/residual/gated.py`).
  - Layer ids come from `set_dflash_layers_to_capture([val + 1 for val in layer_ids])` (`qwen3_vl.py`).
  - An id equal to `num_hidden_layers` would capture the final mixer output; that cannot happen here (the largest id is 36).
- **prestonlogan's vLLM patch:** the identical tensor at the identical point (§6).
- **NOT the mean of the 4 materialized streams after layer t.**
  - DeepSeek-V4's draft does use that mean (`models/deepseek_v4/nvidia/model.py:1045-1053`) [V].
  - For this checkpoint it measured AL 1.8-1.9 vs 4.3 (vllm#73293) and 3.08 vs 4.43 on XPU (vllm#72364) [E].
  - prestonlogan's T41 measured 20.6 % vs 29.9 % acceptance [E].

So:
- post-mix, single stream: not one raw stream and not a stream sum;
- after the norm, which is inside the mix;
- the input of layer t+1.

Cost: no extra HC compute, plus a clone of 5 × [T, 2048] BF16. The fused `combine_and_mix` main path is untouched, so target numerics are unchanged.

## 4. CUDA graph / torch.compile [V]

- The NVIDIA `Qwen4ExpModel` has no `@support_torch_compile` (only the AMD variant has one, `amd/model.py:400`), so there is no Dynamo tracing.
- The Python check `layer_idx in aux_hidden_state_layers` is fixed before warmup (`model_runner.py:436`).
- The runner already copies tuple outputs into persistent aux buffers in both FULL and piecewise graphs (`cudagraph_utils.py:714-732`). `clone()` and list appends are graph-safe.
- The draft uses FULL_DECODE_ONLY graphs only if its attention backend supports uniform batches; otherwise it runs eagerly with a warning (`dflash/speculator.py:140-167`). Which backend SM121 picks for a head_dim-128 causal SWA draft, and whether it captures, is **unknown [I]**.
- `CandidateSelector` is `@support_torch_compile` with its own tag (`qwen3_dflash2.py:457,535`). Expect a longer first start.
- Verify batches are 8 tokens per request and use the configured capture sizes. The target already warms up the HC CuTe kernels for those sizes (`model.py:861-871`) [I].

## 5. KV cache / hybrid allocator

- Target cache groups [V]:
  - 30 GDN layers (mamba-type)
  - 10 QSA layers: main KV + indexer compressed cache + raw-key ring
  - PLE conv state, also mamba-type (`model.py:901-1024`)
- Draft: 5 SWA layers [V].
  - Draft-only SWA buckets are excluded from group sizing, so they add no padding to target layers (`v1/core/kv_cache_planning.py:362-372`).
  - The DFlash SWA manager keeps only window + K × (steps in flight) tokens (`single_type_kv_cache_manager.py:1352-1420`).
- Generic in K [V]:
  - GDN multi-token verify (`v1/worker/gpu/model_states/mamba_hybrid.py:274-301`)
  - QSA decode width `1 + K` (`nvidia/qsa.py:232,788`)
- Run history: MTP with k=1..4 has run on this image (Dec 16). A verify width of 8 never has [I].
- **Blocker at K≥5 with FP8 KV (fixed in this patch):** the QSA raw-key ring capacity `round_up(4+K, 4)` must divide the attention block size (`models/qwen4_exp/common/qsa_indexer.py:903-908`).
  - For K=5..8 the capacity is 12.
  - The hybrid block size is 2240 with FP8 KV (prestonlogan and upstream threads), or 1088 in another setup (prestonlogan T43b). It is set in `platforms/interface.py:1137-1191`: attention page ≥ mamba page, rounded to the kernel and checkpoint alignment.
  - Fix: grow the ring by 4 until it divides the block size (12 → 16 for 2240). The same fix is posted in the vllm#72364 thread.
  - It is safe because every reader takes the ring size from the spec's `block_size` (`qsa_indexer.py:737-738, 774-775`; slot mapping `:112-140`, `:289-304`). Verified by reading [V], not by running [I].
  - Without the fix, the options are K≤4 (capacity 8), a BF16 target KV, or `--block-size` set to a multiple of 48 [I].
- **Draft KV dtype.** `speculative_config.kv_cache_dtype` (`config/speculative.py:512-515`) defaults to the target's, i.e. FP8 in production. The drafter was trained and evaluated with BF16.
  - Use `"kv_cache_dtype":"auto"` (= BF16).
  - Whether the page unification accepts a BF16 draft group next to the FP8/QSA/mamba groups is **unknown [I]**. prestonlogan ran with the inherited FP8.
- Draft KV size: 5 layers × 2 heads × 128 × 2 × 2 B = 5,120 B/token (the card agrees). With ~2 blocks of 2240 tokens per request, that is ~23 MB per request [I].

## 6. The external patch [E], checked against our image [V]

**https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark** `tools/apply_dflash2_taps.py`, applied at container start.

**It fits our image byte for byte.** It checks the sha256 of 7 files before patching (e.g. config.py `307e3633…`, model.py `7231086c…`). I hashed the same 7 files in our image: all match [V].

What it changes:
1. Adds `"dflash"` to the allowlist.
2. Adds `EagleModelMixin` to `Qwen4ExpModel` and `SupportsEagle3` to `Qwen4ExpForCausalLM`.
3. The tap: `aux_hidden_states.append(block_input.clone())` when `layer_idx in aux_hidden_state_layers`.
4. Performance options:
   - draft lm_head in FP8 or NVFP4. **Its FP8 branch also swaps the TARGET verifier's lm_head to the FP8 copy (lossy).**
   - draft vocabulary trimmed to 98,304
   - a new `quantization_config` field for online NVFP4 of the drafter's MLP and fc

Their spec config:
- K=3
- `rejection_sample_method: block`
- `draft_sample_method: probabilistic`
- target KV inherited as FP8

Their results:
- 55.3 % acceptance per draft, 2.66 tokens per round (T43a).
- "Standard mode" (patched vLLM + DFlash2 + target online quantization): 106.5 tok/s on agent turns, 120 tok/s on code at T=0.
- **The 175-196 tok/s headline is "fast mode": their Hibana engine with 3-bit GPTQ experts and expert dropping. It is lossy and it is not vLLM.**

Their observations:
- T=0 output drifts both with and without the drafter (non-batch-invariant kernels, e.g. Marlin atomics).
- T22: "adding one verified proposal changed target ranks despite zero accepted tokens".

Upstream vLLM:
- main still rejects DFlash for Qwen4Exp.
- PR **#72364** offers a selectable tap (`aux_hidden_state: hc_mix|hc_mean`). `hc_mix` is the same `block_input` tap, plus SP gather and AMD support. The author reports AL 5.9 on GSM8K at K=7.
- PRs #73293 and #66787 use `hc_mean`, which the comments show is wrong.
- PR #72096 stops a DFlash draft from inheriting the target's NVFP4 KV and fixes hybrid block alignment.

SGLang:
- The SGLang build named on the card (`radixark/sglang-day0-qwen4@e5465283`) is not public.
- The tap reading in §3 comes from sgl-project/sglang main and the day-0 copies in Alssndr0/qwen4-35b-a3b-spark.

Copies of these files are in `ext/` next to this file. They are untrusted downloads: read only.

## 7. Other blockers / gotchas

- **`index_share_for_mtp_iteration`** works only with MTP. Drop it from the DFlash spec JSON; `mtp/config.py:105-115` raises otherwise.
- **Engram / PLE.** The PLE layer is layer 1, before all taps. Engram disk_offload stages its rows outside the forward. Neither touches the taps [V]. A K=7 verify reads n-gram rows for 8 tokens per request instead of 2; the cost of that is unmeasured [I].
- **MTP head.** It is built only for `mtp`. `_mtp_hidden_buffer` is None otherwise (`model.py:579-592`), and its weights are skipped [V].
- **Multimodal.** `DFlashSpeculator.supports_mm_inputs=False` (`dflash/speculator.py:64`). Whether image requests skip drafting or get drafted over placeholder ids is unknown [I]. Test it.
- **HC/MoE sequence parallelism, pipeline parallelism, non-CUDA platforms:** rejected by the patched config. None is needed at TP=1.
- **Concurrency collapse [E]:** upstream (mnthnx64 on vllm#73293) reports acceptance falling to about 1.1 at concurrency 64, staying broken with prefix caching on; root cause unknown. Our production load is c64 with prefix caching. **This is the largest risk to production value.**
- **Watermarking:** not supported with DFlash2 (`config/vllm.py:1458-1463`). We don't use it.
- **`draft_lm_head_quantization`:** the stock image rejects it for dflash. The optional patch below enables it losslessly (only the drafter's copy is quantized), following the EAGLE/DSpark pattern (`dspark/utils.py:152`). The BF16 head is 1.0 GB read per draft step, about 4 ms at about 250 GB/s [I].

## 8. Files (all in this directory)

Main patch:
- `patched/vllm/model_executor/models/config.py`: allowlist entry, plus guards for DFlash (CUDA only, no HC-SP, PP=1).
- `patched/vllm/models/qwen4_exp/nvidia/model.py`: EagleModelMixin + SupportsEagle3, the block_input tap, and the tuple return with a count check.
- `patched/vllm/models/qwen4_exp/common/qsa_indexer.py`: ring-capacity fix for K≥5 with FP8 KV.
- `dflash2-port.diff`: unified diff of the 3 files against `orig/`.

Optional patch (lossless):
- `patched-opt/vllm/v1/worker/gpu/spec_decode/dflash/{config,utils}.py`
- `dflash2-port-optional-draft-lm-head.diff`

Other:
- `TESTPLAN.md`: risks, run recipe, tests.
- `orig/`, `orig-opt/`: the unpatched originals.

All patched files pass Python `compile()`. Nothing has been imported against torch or run.
