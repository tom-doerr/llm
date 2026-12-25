"""score.py MODE LABEL T0 WARMUP REPLAY.jsonl DIT.jsonl   one JSON line: vLLM and DiT speed over the same window."""
import json, os, re, subprocess, sys, time

mode, label, t0, warm, replay, dit = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
r = {"mode": mode, "phase": label, "t": int(time.time())}
a, b = t0 + warm, time.time()
if os.path.exists(replay):
    m = json.load(open(replay + ".metrics.json"))
    def c(tag, name):
        return sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", m[tag]["text"], re.M))
    a, b = m["window_start"]["t"], m["window_end"]["t"]
    for k, n in (("gen_tok_s", "vllm:generation_tokens_total"), ("prompt_tok_s", "vllm:prompt_tokens_total"),
                 ("steps_s", "vllm:iteration_tokens_total_count")):
        r[k] = round((c("window_end", n) - c("window_start", n)) / (b - a), 2)
    r["hit"] = round((c("window_end", "vllm:prefix_cache_hits_total") - c("window_start", "vllm:prefix_cache_hits_total")) /
                     max(1, c("window_end", "vllm:prefix_cache_queries_total") - c("window_start", "vllm:prefix_cache_queries_total")), 3)
    r["preempt"] = c("window_end", "vllm:num_preemptions_total") - c("window_start", "vllm:num_preemptions_total")
    rows = [json.loads(l) for l in open(replay)]
    gaps = sorted(g for x in rows if not x["warmup"] for g in x["chunk_gaps"])
    ttft = sorted(x["ttft"] for x in rows if not x["warmup"] and x["ttft"])
    r["errors"] = sum(bool(x["error"]) for x in rows if x["error"] and "Cancelled" not in x["error"])
    q = lambda xs, p: round(xs[int(p * (len(xs) - 1))], 4) if xs else None
    r.update(gap_p50=q(gaps, .5), gap_p95=q(gaps, .95), gap_p99=q(gaps, .99), ttft_p50=q(ttft, .5), ttft_p90=q(ttft, .9), n_requests=len(ttft))
steps = [json.loads(l) for l in open(dit)]
steps = [s for s in steps if a <= s["t"] <= b]
if steps:
    r["dit_steps_s"] = round(len(steps) / (b - a), 4)
    ss = sorted(s["s"] for s in steps); r["dit_step_p50"] = round(ss[len(ss) // 2], 3)
r["power_w"] = float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]))
print(json.dumps(r), flush=True)
