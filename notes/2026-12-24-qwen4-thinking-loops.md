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
