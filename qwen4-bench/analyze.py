#!/usr/bin/env python3
"""Summarize replay runs: analyze.py WORKLOAD.jsonl RUN.jsonl [RUN.jsonl ...]

Server-side numbers come from the /metrics snapshots replay.py took at the window start and end
(exact, include requests cut at the window end); latency numbers come from requests that started after
the warm-up and finished inside the window.
"""
import json, re, sys


def counters(text):
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf)$', line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        if 'le="' in labels:
            continue
        try:
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            pass
    return out


def delta(m0, m1, *names):
    for n in names:
        if n in m1:
            return m1[n] - m0.get(n, 0.0)
    return None


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return xs[int(p * (len(xs) - 1))] if xs else None


def main():
    wl = [json.loads(l) for l in open(sys.argv[1])]
    def out_fields(r):  # DSPy ChatAdapter: "Your output fields are:\n1. `name` (type)..." in the system message
        sysm = r["messages"][0].get("content", "")
        if not isinstance(sysm, str) or "Your output fields are:" not in sysm:
            return None
        block = sysm.split("Your output fields are:", 1)[1].split("All interactions will be structured", 1)[0]
        return re.findall(r"^\d+\. `([^`]+)`", block, re.M) or None
    fields = [out_fields(r) for r in wl]
    for path in sys.argv[2:]:
        rows = [json.loads(l) for l in open(path)]
        snaps = json.load(open(path + ".metrics.json"))
        m0, m1 = counters(snaps["window_start"]["text"]), counters(snaps["window_end"]["text"])
        dt = snaps["window_end"]["t"] - snaps["window_start"]["t"]
        gen = delta(m0, m1, "vllm:generation_tokens_total")
        prm = delta(m0, m1, "vllm:prompt_tokens_total")
        okreq = delta(m0, m1, "vllm:request_success_total")
        hits = delta(m0, m1, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
        qry = delta(m0, m1, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
        pre = delta(m0, m1, "vllm:num_preemptions_total")
        acc = delta(m0, m1, "vllm:spec_decode_num_accepted_tokens_total")
        drf = delta(m0, m1, "vllm:spec_decode_num_draft_tokens_total")
        w = [r for r in rows if not r["warmup"]]
        done = [r for r in w if r["error"] is None and r["usage"]]
        errs = [r for r in w if r["error"]]
        ttft = [r["ttft"] for r in done]
        decode = [r["usage"]["completion_tokens"] / (r["t_end"] - r["t_start"] - r["ttft"])
                  for r in done if r["ttft"] and r["usage"]["completion_tokens"] > 1
                  and r["t_end"] - r["t_start"] - r["ttft"] > 0]
        e2e = [r["t_end"] - r["t_start"] for r in done]
        length = sum(r["finish"] == "length" for r in done)
        fmt_need = [r for r in done if fields[r["workload_index"]] and r["finish"] == "stop"]
        fmt_bad = sum(any(f"[[ ## {f} ## ]]" not in r["output"] for f in fields[r["workload_index"]])
                      for r in fmt_need)
        print(f"== {path}  (concurrency {rows[0]['concurrency'] if rows else '?'}, window {dt:.0f} s)")
        if gen is not None:
            print(f"  server: output {gen/dt:6.1f} tok/s  prompt {prm/dt:7.1f} tok/s  "
                  f"requests {okreq/dt*3600:6.0f}/h  preemptions {pre:.0f}")
        if qry:
            print(f"  prefix-cache hit rate {hits/qry:.1%}", end="")
        if drf:
            print(f"  MTP acceptance {acc/drf:.1%}", end="")
        print()
        if not done:   # nothing finished inside the window: say so instead of crashing on empty percentiles
            print(f"  client: 0 done in the window, {len(errs)} errors (the server was far slower than usual)")
            continue
        print(f"  client: {len(done)} done, {len(errs)} errors  TTFT p50 {q(ttft,.5):.2f} s p90 {q(ttft,.9):.2f} s  "
              f"per-stream decode p50 {q(decode,.5):.1f} tok/s  E2E p50 {q(e2e,.5):.0f} s")
        print(f"  ended on max_tokens: {length}/{len(done)} ({length/max(1,len(done)):.1%})   "
              f"DSPy output field missing: {fmt_bad}/{len(fmt_need)}")
        if errs:
            print("  first error:", errs[0]["error"][:200])


if __name__ == "__main__":
    main()
