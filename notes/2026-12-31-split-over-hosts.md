# One model over two and three DGX Sparks without Ray, draft depth, reading speed (Dec 31 2026)

Qwen4-35B-A3B-NVFP4, image `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b), driver 580, GPU at 2100 MHz, FP8 KV cache, captured
graphs, Engram (n-gram) table on disk, no image part. Host A: only small services beside it. Host B: a desktop, its CPU 80-98 % busy
with other work, 27-30 GB free. Host C (three-host run only): a production server of the same model, running.

How it was measured: made-up stories, prompts of 2,500 tokens, N answers written at the same time, 12 s windows; step times from
vLLM's own log, seconds in which another job used host A's GPU left out. Repeated cells agreed within 0-8 %.

**Added in the evening: hosts A and C as a pair (section below). Without a desktop on either side TP=2 does pay: +38 to +43 % output and 2.3 times the
KV cache; reading is not faster. In production since then.**

## Answers

1. **TP=2 over A + B works (no Ray, no crash in ~2 h of runs of 5-10 min each) and is no faster than A alone.** Median step -12 to
   +9 %, the fastest tenth of the steps 0 to +17 %. Reading is 19-34 % slower. Two copies of the model give up to +100 % output.
   Reason: both halves wait for each other ~80 times per step, and the same work took host B 1.5x as long (12.5-13.6 against 8.7-8.8 ms).
2. **TP=3 does not start**: 16 attention heads (and 2 key/value heads, 256 experts, 2048 hidden) do not divide by 3; vLLM refuses. Uneven
   parts (6/6/4) would work but need a patch. A pipeline over three hosts runs: 17 % faster at reading in bulk, 23 % slower at writing
   with 4 requests.
3. **A second GPU program is expensive even when it does little:** a stage with 4 of the 40 layers halved the speed of the production
   server beside it (writing steps 190 -> 353 ms, reading 205 -> 422 ms per 1,000 tokens). Time slices go per program.
4. **Best draft depth depends on the load** (table below): 4 for one or two requests, 2 up to ~50, 1 above. Deeper drafts cost KV cache.
5. **Writing with many requests reaches ~45 % of what reading speed allows** (100 requests: 232 ms per step, reading as many tokens
   takes 103).
6. **The biggest lever found needs no second host: recurrent states in bf16 instead of fp32** (`--mamba-ssm-cache-dtype bfloat16`): +14 %
   output at 60 requests, +22 % at 100 (step 232 -> 190 ms), and half the KV cache for states. Answer quality over long contexts is not
   checked yet.

## One host against two (undisturbed steps, ms, median / fastest tenth)

| MTP depth, requests | one host | TP=2 | TP=2 against one host |
|---|---|---|---|
| 0, 1 | 31.0 / 30.4 | 33.4 / 29.3 | -7 % / +4 % |
| 0, 4 | 35.8 / 35.2 | 37.0 / 32.8 | -3 % / +7 % |
| 0, 10 | 47.0 / 45.9 | 49.5 / 44.8 | -5 % / +3 % |
| 0, 18 | 62.5 / 61.0 | 61.6 / 55.4 | +1 % / +10 % |
| 1, 1 | 32.2 / 31.4 | 34.7 / 30.5 | -7 % / +3 % |
| 1, 10 | 66.7 / 65.3 | 64.2 / 56.5 | +4 % / +16 % |
| 2, 1 | 36.3 / 35.5 | 41.3 / 35.5 | -12 % / 0 % |
| 2, 10 | 82.2 / 75.6 | 75.4 / 64.8 | +9 % / +17 % |
| 4, 1 | 43.8 / 42.0 | 45.0 / 37.7 | -3 % / +12 % |

Published for two FREE Sparks (arXiv 2611.20289, Qwen3.6-35B-A3B NVFP4, vLLM 0.29): 244 -> 368 tok/s with TP=2 (+51 %); at 64
requests two copies still beat TP=2 on 11 of 13 models there.

Single answers, tok/s (prose / code / JSON):

| MTP depth | one host | TP=2 | three-host pipeline |
|---|---|---|---|
| 0 | 32 / 31 / 32 | 29 / - / - | |
| 1 | 52 / 56 / 58 | 50 / 53 / 55 | 42 / 46 / 48 |
| 2 | 59 / 73 / 74 | 50 / 62 / 67 | |
| 4 | 55 / 80 / 99 | - / - / 92 | |

(- = another job used the GPU at that moment.)

Experts split instead of layers' matrices (`--data-parallel-size 2 --enable-expert-parallel`): 42 / 50 / 54 with depth 1; step 24.8 ms +
4.77 ms per request against 34.9 + 2.92 on one host.

Pipeline over three hosts (28 / 4 / 8 layers, depth 1): 4 requests 113 tok/s against 147 on one host. The cells with 10 (154) and 18 requests
(225) do not count: another job used host A's GPU during all of their seconds (host A held 28 of the 40 layers).

## Two hosts without a desktop (A + C, one direct 200G cable, 84 GiB KV cache together)

Drafts by load on both sides (4 for 1-2 requests, 2 up to 18, 1 above), fp32 states. The one-host numbers are the tables here.

| requests (depth) | 4 (2) | 18 (2) | 60 (1) |
|---|---|---|---|
| output, one host, tok/s | 164 | 381 | 620 |
| output, two hosts | 235 (+43 %) | 527 (+38 %) | 869 (+40 %) |
| median step, one host / two, ms | 54.3 / 39.8 | 105.4 / 75.5 | 169.0 / 118.9 |

- One answer: 32-33 ms per step with 4 drafts, against 43.8.
- **Reading is not faster:** a 16,000-token prompt alone 4,200 tok/s (one host 5,400), 60,000 tokens 5,500. In production 790 steps that each read
  14,000 tokens or more took 3.5 s in the median (10-90 %: 2.9-5.8 s), with up to 150 requests writing in the same step.
- KV cache 7.1M tokens instead of 3.1M (36 GiB). With many long chats that is the real gain: a replay of six crowded hours computes 12.2M prompt tokens
  with 72 GiB instead of 47.2M with 36.
- Pictures (both hosts encode each one together; time until the first token): 1024x1024 0.33 s, 2048x2048 1.35 s, 4000x3000 5.2 s (one host: 7.9 s).
- RDMA works between two hosts once the ports are named (`NCCL_IB_HCA==rocep1s0f1:1,roceP2p1s0f1:1`). ~1 GB/s each way on average, 2.2 at most.
- Each half on the ten fast cores (`--cpuset-cpus 5-9,15-19`) and in a cgroup of its own.
- **The n-gram table must stay in the page cache of BOTH hosts.** Whatever else needs memory there pushes it out, and a reading step then takes 6-15 s
  instead of 3: read its files once after each start (11 s with 20 threads).
- If one half dies, the other waits for good and `/health` still says 200: watch the second container too.

## Draft depth by load (one host, 36 GiB KV cache)

Median step, ms:

| requests | 1 | 4 | 10 | 18 | 30 | 60 | 100 |
|---|---|---|---|---|---|---|---|
| depth 0 | 31.0 | 35.8 | 47.0 | 62.5 | 82.2 | 123.2 | 169.0 |
| depth 1 | 32.2 | 47.5 | 66.7 | 86.1 | 114.7 | 169.0 | 231.8 |
| depth 2 | 36.3 | 54.3 | 82.2 | 105.4 | 134.4 | 215.7 | 296.3 |
| depth 4 | 43.8 | 72.3 | 102.8 | 145.7 | 190.3 | 286.7 | does not fit |

Output in tok/s against depth 1, computed from these steps at two acceptance rates of the first draft: 79 % (typical for chats here) and
58 % (batch programs). The later positions follow this model's measured chances on prose and code:

| requests | 1 | 4 | 10 | 18 | 30 | 60 | 100 |
|---|---|---|---|---|---|---|---|
| depth 2, chats | +16 % | +14 % | +6 % | +6 % | +11 % | +2 % | +2 % |
| depth 4, chats | +20 % | +7 % | +6 % | -3 % | -1 % | -4 % | |
| depth 2, batch | +10 % | +8 % | 0 % | +1 % | +6 % | -3 % | -3 % |
| depth 4, batch | +5 % | -6 % | -7 % | -15 % | -14 % | -16 % | |

**The price is KV cache:** a request holds copies of its recurrent state, one more per drafted token, reserved for the DEEPEST depth the
server allows, also with a table by load. Measured per 2,500-token request:

| states, deepest depth | fp32, 0 | fp32, 1 | fp32, 2 | fp32, 4 | bf16, 4 |
|---|---|---|---|---|---|
| MiB per request | 149 | 258 | 362 | 555 | 307 |
| share of a 36 GiB cache with 60 requests | 24 % | 42 % | 59 % | 90 % | 50 % |

So ~100 MiB per drafted token with fp32 states, ~50 with bf16 (which puts depth 2 at ~210, depth 1 at ~160; not measured).

## Depth by load and bf16 states together

`"num_speculative_tokens_per_batch_size": [[1,2,4],[3,50,2],[51,1024,1]]` inside `--speculative-config` (with
`num_speculative_tokens` 4) and `--mamba-ssm-cache-dtype bfloat16`. The limits 2 and 50 are where the lines above cross. The table is
looked up in every step. Median step, ms:

| requests (depth) | 1 (4) | 2 (4) | 4 (2) | 18 (2) | 30 (2) | 60 (1) | 100 (1) |
|---|---|---|---|---|---|---|---|
| fp32 states, same depth fixed | 43.8 | - | 54.3 | 105.4 | 134.4 | 169.0 | 231.8 |
| bf16 states, table | 44.5 | 51.8 | 52.8 | 91.9 | 127.6 | 148.2 | 189.9 |
| output at the same acceptance | -2 % | - | +3 % | +15 % | +5 % | +14 % | +22 % |

Single answers 54-59 (prose), 66-77 (code), 94-96 tok/s (JSON), as with depth 4 fixed. bf16 quality so far: MMLU-Pro 0.805 against 0.810
(400 questions, noise +-2 %, short prompts; `2026-12-16-qwen4-tuning.md`).

## Reading speed (one host)

One prompt per step, varied text, median ms (disturbed seconds left out):

| tokens in the step | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| one host | 60 | 70 | 88 | 115 | 156 | 248 | 422 | 797 | 1522 |
| TP=2 | 88 | 88 | 109 | 143 | 197 | 309 | 604 | 1097 | 2297 |
| pipeline of three | 78 | 120 | 113 | 146 | 198 | 334 | 536 | 956 | 2053 |
| tokens per second, one host | 530 | 920 | 1,460 | 2,220 | 3,280 | 4,120 | 4,850 | 5,140 | 5,380 |
| TP=2 against one host | -32 % | -21 % | -19 % | -19 % | -21 % | -20 % | -30 % | -27 % | -34 % |

In bulk (three 16,000-token prompts at once): one host 5,400-5,500 tok/s, TP=2 4,300, pipeline of three 6,400.

**As a limit for writing with many requests:** a writing step with R requests at depth K computes R x (1 + K) tokens. Against a reading
step with as many tokens (straight line between the sizes above):

| requests x tokens each | 30 x 2 | 60 x 1 | 60 x 2 | 100 x 1 | 100 x 2 | 100 x 3 | 100 x 2, bf16 states |
|---|---|---|---|---|---|---|---|
| writing, ms | 114.7 | 123.2 | 169.0 | 169.0 | 231.8 | 296.3 | 189.9 |
| reading, ms | 68.7 | 68.7 | 85.3 | 79.8 | 103.0 | 122.1 | 103.0 |
| ratio | 1.67 | 1.79 | 1.98 | 2.12 | 2.25 | 2.43 | 1.84 |

If writing cost no more than reading, 100 requests at depth 1 would give ~1,700 tok/s; measured ~750, with bf16 states ~920. The rest is
work per REQUEST, not per token: every step reads and rewrites each request's recurrent state (a third of a step at 64 requests in the
profile of Dec 25), reads its part of the KV cache, samples, and runs the draft pass.

## What it took to run over several hosts

    --distributed-executor-backend mp --nnodes 2 --node-rank R --master-addr IP --master-port P --tensor-parallel-size 2
    ranks >= 1: --headless          all: --disable-flashinfer-autotune --gpu-memory-utilization 0.05 --kv-cache-memory-bytes N

- **NCCL's defaults pin 1.2 GiB of host memory per communicator** (vLLM opens about three), because GB10 has no direct path from the GPU to
  the network card. `NCCL_MAX_NCHANNELS=4 NCCL_BUFFSIZE=1048576`: 87 MiB, and faster (1 MiB: 225 -> 131 us, 32 MiB: 3.0 -> 2.3 ms).
- `NCCL_PROTO=LL,Simple`: 44-80 us per exchange inside a captured graph up to 480 KiB. NCCL's own choice: 384 us for 512 KiB.
- **Each captured graph costs ~0.14 GiB with NCCL inside** (one host: 0.7 GiB for all of them): keep `--max-num-seqs` at what really runs.
- NCCL sends every exchange through a CPU thread: a rank on a busy machine needs CPU priority and the fast cores (2-10x).
- **A triangle of direct cables does not work with NCCL 2.31.2:** the receiver picks its port by channel number;
  `NCCL_IB_SUBNET_AWARE_ROUTING=1` only corrects the sender's port, so channel 1 waits for good on the port to the other neighbour.
  The pipeline ran over sockets on a 10 Gbit/s switch (`NCCL_IB_DISABLE=1`): ~300 KiB twice per step.
- Uneven pipeline stages: `VLLM_PP_LAYER_PARTITION="28,4,8"`. Per layer ~0.505 GiB of weights, embedding 0.95, output layer 0.95, MTP 1.6.
- `TRITON_CACHE_DIR` on a mounted folder: else every new container compiles some kernels during its first requests (one step: 10-16 s).
- `MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072`: glibc otherwise keeps ~2 GiB of freed loading buffers.
- `--gpu-memory-utilization` is checked against free memory at start even with a fixed KV size: set it low.
- **If memory runs out while the driver allocates, it holds its lock while the kernel searches: every GPU program on that machine stands
  still, a desktop too (112 s once).** Allocate the rank's whole need in 128 MiB steps first, stop at the first slow one, and only then start.

Not tested on A + B: more than ~20 requests (host B had room for 2.4 GiB of KV cache), runs longer than 10 minutes. On no pair: answer quality beyond
a handful of questions per start (all correct).
