"""prod_window_stats.py [--warmup-min 15] [--prom URL] [--last N]   compare production configuration windows.

Reads qwen4-bench/prod-deploys.jsonl (one line per production deploy, written by deploy-qwen4.sh) and, for each
window from `healthy` + warm-up to the next deploy's `start` (or now), queries Prometheus for the same numbers:
output and prompt tok/s, requests running, inter-token latency mean/p50, TTFT p50, speculative acceptance and
tokens per verify step, KV use, prefix-cache hit rate, finished requests/h. Prints one row per window.
Windows shorter than 10 min after warm-up are skipped. Load differs between windows (idea-rank admits work by KV
use): compare per-request numbers (ITL, tokens/step) more than totals, and interleave configurations.
"""
import argparse
import datetime as dt
import json
import pathlib
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--warmup-min", type=float, default=15)
ap.add_argument("--prom", default="http://localhost:9090")
ap.add_argument("--last", type=int, default=20)
args = ap.parse_args()

SEL = '{model_name="RadixArk/Qwen4-35B-A3B-NVFP4"}'


def q(expr, at):
    u = f"{args.prom}/api/v1/query?" + urllib.parse.urlencode({"query": expr, "time": at})
    r = json.load(urllib.request.urlopen(u, timeout=30))["data"]["result"]
    return float(r[0]["value"][1]) if r else float("nan")


def stats(t0, t1):
    w = f"{int(t1 - t0)}s"
    inc = lambda m: f"sum(increase({m}{SEL}[{w}]))"
    s = {}
    s["gen/s"] = q(f"{inc('vllm:generation_tokens_total')}/{t1 - t0}", t1)
    s["prompt/s"] = q(f"{inc('vllm:prompt_tokens_total')}/{t1 - t0}", t1)
    s["req/h"] = q(f"{inc('vllm:request_success_total')}*3600/{t1 - t0}", t1)
    s["running"] = q(f"avg(avg_over_time(vllm:num_requests_running{SEL}[{w}]))", t1)
    s["kv"] = q(f"avg(avg_over_time(vllm:kv_cache_usage_perc{SEL}[{w}]))", t1)
    s["itl_ms"] = 1000 * q(f"{inc('vllm:inter_token_latency_seconds_sum')}/{inc('vllm:inter_token_latency_seconds_count')}", t1)
    s["itl_p50"] = 1000 * q(f"histogram_quantile(0.5, sum by (le) (increase(vllm:inter_token_latency_seconds_bucket{SEL}[{w}])))", t1)
    s["ttft_p50"] = q(f"histogram_quantile(0.5, sum by (le) (increase(vllm:time_to_first_token_seconds_bucket{SEL}[{w}])))", t1)
    s["accept"] = q(f"{inc('vllm:spec_decode_num_accepted_tokens_total')}/{inc('vllm:spec_decode_num_draft_tokens_total')}", t1)
    s["tok/step"] = 1 + q(f"{inc('vllm:spec_decode_num_accepted_tokens_total')}/{inc('vllm:spec_decode_num_drafts_total')}", t1)
    s["hit"] = q(f"{inc('vllm:prefix_cache_hits_total')}/{inc('vllm:prefix_cache_queries_total')}", t1)
    return s


ts = lambda x: dt.datetime.fromisoformat(x).timestamp()
rows = [json.loads(l) for l in open(pathlib.Path(__file__).with_name("prod-deploys.jsonl"))]
now = dt.datetime.now(dt.timezone.utc).timestamp()
cols = ["gen/s", "prompt/s", "req/h", "running", "kv", "itl_ms", "itl_p50", "ttft_p50", "accept", "tok/step", "hit"]
print(f"{'window (UTC)':33s} {'min':>4s} " + " ".join(f"{c:>8s}" for c in cols) + "  label")
for i, r in enumerate(rows[-args.last:]):
    j = len(rows) - args.last + i if len(rows) > args.last else i
    t0 = ts(r["healthy"] or r["start"]) + args.warmup_min * 60
    t1 = ts(rows[j + 1]["start"]) if j + 1 < len(rows) else now
    if t1 - t0 < 600:
        continue
    s = stats(t0, t1)
    span = dt.datetime.fromtimestamp(t0, dt.timezone.utc).strftime("%m-%d %H:%M") + " - " + \
        dt.datetime.fromtimestamp(t1, dt.timezone.utc).strftime("%m-%d %H:%M")
    print(f"{span:33s} {(t1 - t0) / 60:4.0f} " + " ".join(f"{s[c]:8.2f}" if s[c] < 100 else f"{s[c]:8.0f}" for c in cols)
          + "  " + r["label"][:70])
