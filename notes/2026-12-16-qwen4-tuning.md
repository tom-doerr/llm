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

(results pending)

## Production windows
See `qwen4-bench/prod-deploys.jsonl`. Summary:

| from (UTC) | to (UTC) | configuration | why |
|---|---|---|---|
| 2026-12-15 18:03 | 2026-12-16 ~08:21 | base | Qwen4 rollout |
| 2026-12-16 08:47 | 15:18 | base | watchdog redeploy after outage; spark-2 video renderer stopped 10:39Z |
| 2026-12-16 15:21 | | base + metrics/logging | user: improve logging |
