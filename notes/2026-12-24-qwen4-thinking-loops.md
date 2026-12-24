# Qwen4-35B-A3B "narration loops" in opencode: cause and options (Dec 24 2026)

Symptom: the plan is finished, then "Let me write." / "OK." / "Go." repeats until the output cap; no tool call. Known problem of
this model on vLLM, llama.cpp, Strata, halogen and Basalt, also on official FP8 and BF16 weights. No answer from Qwen in the threads read.

## Cause
- The model copies the END of its previous thinking block. If that block had anything after its exit line ("Let me run."), the
  next one tends to go on the same way; each added line makes `</think>` less likely (P 0.998 -> 0.51 after 2 lines -> 0.008
  after 16). Text before the exit line, in tool results or in user messages has little effect. (clothespin README)
- **Our opencode data agrees** (918 Qwen4 thinking blocks Dec 17-23; short line = <= 8 words, loop = >= 40 repeated short lines):

  | short lines at the end of the previous block | next block looped |
  |---|---|
  | 0 | 2 of 529 (0.4 %) |
  | 1 | 9 of 278 (3.2 %) |
  | 2-3 | 0 of 53 |
  | 4-7 | 2 of 12 (17 %) |
  | 8+ | 14 of 18 (78 %) |

  Correlation, mostly from 2 sessions. 11 of 27 loops began after a clean block (0-1 lines): cleaning the history cannot stop a first loop.
- Not the effort level: 3 of our loops (Dec 17 06:50-07:57) ran at the default `high`, before the xhigh switch.
- 4-bit weights make it more frequent: 11/20 (W4A16) vs 5/20 (FP8) on one replayed request (HF #123). NVFP4 not measured there.

## `preserve_thinking: false` is NOT a fix (tried Dec 24 01:49, removed the same night; user: the model was trained with thinking in context)
- The card's default is preserved thinking. With false, old turns render as empty `<think></think>`, and each one makes the model
  likelier to skip thinking: first step skipped in 8 of 12 follow-up questions vs 0 of 12 (vllm #72149).
- It keeps the thinking since the last user message, which is where an agent's loop is. Our replays: 0/8 vs 0/8 looped, no gain shown.
- Sending no thinking at all stopped loops but took the right next step less often: 34/40 vs 38/39 with trimmed thinking (clothespin).

## Built in vllm-hold-proxy (user's go, Dec 24)
- **Trimming:** repeated one-line paragraphs are dropped from replayed thinking (the first of each stays), then short lines (<= 8 words)
  left at the very end; blocks without repeats arrive byte-identical (848 of 908), a block is never emptied, no "latch". On our healthy blocks
  it loses 561 unique characters in all; the published v1 rule (cut everything after the 2nd repeat) loses 34,485 characters of real lines.
- **Live test**, two contexts of the Dec 20 session that had looped (58k / 72k tokens), straight to vLLM, interleaved, loop = 34 repeated lines:
  untouched history **8 of 8 looped**, trimmed **0 of 6** (all ended in a tool call), Fisher p 0.0003. Two trimmed runs were unfinished when the
  test was stopped to free the server (both looping would still give 8/8 vs 2/8). One trimmed run thought for 15,775 characters, without looping.
- **Closing a loop:** at the 34th repeated line = the count with the least waste (filler written + new thinking lost + thinking redone), 388k ->
  116k characters over 908 blocks, all 27 loops caught, no healthy block; flat from 15 to 50. Before: only 4 of 27 (deflate novelty, kept as
  second trigger). 3 of the 4 endless loops are caught after 2,880 / 5,600 / 14,960 characters, the 4th after 33,540 (long real thinking first).
  Two genuine loops (untouched history) were rescued live, both with a valid tool call (46 s and 431 s in all).
- Not covered: a first loop still happens (11 of 27 began after a clean block) and costs its ~34 filler lines plus the thinking done again;
  "decision oscillation" without repeated lines. To replace: the hand-set 8-word limit.
- **Live since Dec 24 05:28 CET** (restart once opencode was idle; smoke request through :8013 answered, 12 repeated lines dropped).
- **Seen the same night, NOT covered:** step 03:51-05:28 (old proxy, `preserve_thinking: false` still loaded in that window) thought for
  31,997 tokens / 101,787 characters and ended in `length` with no action. Only 2 repeated lines and <= 2 % repeated 8-word sequences,
  but 398 "hmm / wait / actually" restarts: indecision, not a filler loop. Replayed through the new detector: never triggers.
- **Thinking cap for that case (user's go, Dec 24):** the proxy sets `thinking_token_budget` = the request's output limit - `ANSWER_TOKENS`
  (the longest answer so far: 6,685 of 995 steps; opencode: 32,000 -> 25,315), unless the client set its own or the limit is smaller.
  First set to 4,169 (937 steps) on the finding that long thinking is not followed by long answers; ten hours later a step thought 6,075
  tokens and wrote a 6,685-token file. The cap would have closed 1 of the ~990 steps that ended by themselves (29,791 tokens; next 22,581).
  It does not make such a step faster (4.5 tok/s with ~71 requests on the server = well over an hour); it ends in an action, not in nothing.
  Loops are still watched: whether to watch is decided BEFORE the cap is added (a request with a budget of its own is not watched).
- **Cut mid-sentence, real vLLM, via the proxy code:** 5 of 5 runs (cap 300 or 700, tools, xhigh) stopped at exactly the cap and went on to
  valid tool calls; with `enable_thinking: false` the budget does nothing. No public report on tool calls after a forced `</think>` found;
  known failures of the feature are engines/versions that ignore it (vLLM 0.18.0 via extra_args, SGLang #25536 with Qwen3.6).
- **First day in use (05:33-14:07, 54 steps, trimming + loop detector):** no step hit the output limit; one filler loop, after a clean block,
  cut at 14:04 after 20,165 characters. That rescue was then lost to our own restart: the idle check looked at the proxy's connections to
  vLLM, which drop to 0 between cutting and resending. opencode retried by itself within 12 s; since then `restart-when-idle`.
- **14:07-22:02, all three measures live (cap 27,831), 74 steps: every one ended in a tool call or a normal stop, no tool errors.** The cap closed
  one step (27,831 tokens, then a valid bash call); two loops were cut late, after 86,176 and 73,165 characters of mostly real thinking.
  **A late loop is expensive:** the resend thinks again from the start (Qwen4's renderer refuses `continue_final_message`): 108 min for the
  first of these steps (loop cut after 55), 45 for the second (after 26). Since 22:02 the cap is 25,315; three of the steps that ended by
  themselves that day had thought longer (29,791 / 27,812 / 27,026).
- **To watch:** 8 % of the steps since Dec 24 01:49 had no thinking at all, 1 % before; 9 of these 12 were the last steps in a row of one long
  turn (routine bash/read/edit, all fine), in the window that still ran with `preserve_thinking: false`. Cause unknown.

## Options
1. **Trim only the repeated filler from replayed thinking, keep the rest** (clothespin `loopguard.py` v1; v2 also as an encoder patch).
   Recorded 26K context 10/30 -> 0/30, turn after a loop 20/20 -> 0/20; message-edit version on RadixArk NVFP4 13/40 -> 1/40.
   Could run in vllm-hold-proxy without a vLLM restart. v2.1's "latch" empties ALL later thinking after a loop: avoid that part.
   One author, one machine, no long live sessions.
2. **Close the thinking when it loops** = the hold proxy's rescue (running since Dec 24 01:49). Others find the same: after a forced
   close the model makes the right call. Our detector only sees near-exact repetition (4 of the 27 blocks above); counting repeated
   short lines would trip earlier and catch more. Neither catches "decision oscillation" (halogen #309).
3. `thinking_token_budget`: bounds a loop, does not prevent it (HF #123: 17/30 -> 10/30 at 8192).
4. `presence_penalty` 1.5 + budget: 17/30 -> 0/30 (HF #123), but stray Chinese words in the thinking (15/266 vs 2/260 replies), and
   others still loop with it (halogen #309, Qwen4 #23) or saw no clear gain (halogen maintainer).
5. Zeroing heads 9 + 12 of layer 39 (HF #130): anecdotal, no benchmark. Not recommended.

Sources: github.com/clothespin/qwen4-35b-a3b-looping-fix; huggingface.co/Qwen/Qwen4-35B-A3B/discussions/{123,130,156,179};
github.com/QwenLM/Qwen4/issues/{16,23}; github.com/vllm-project/vllm/issues/72149; github.com/peonist-ai/halogen-flash-server/issues/{301,309}
