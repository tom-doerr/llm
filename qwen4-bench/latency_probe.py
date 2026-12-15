"""latency_probe.py URL N   single-stream latency of one vLLM server with nothing else running on it.

Streams N fixed requests (thinking off, 300 tokens max) one after another and prints, per request and as medians:
TTFT, decode tok/s, ms per token, and ms per engine step. Steps come from the server's counters: with MTP one step
is one draft (vllm:spec_decode_num_drafts_total), without MTP one step is one token.
"""
import json
import statistics
import sys
import time
import urllib.request

url, n = sys.argv[1].rstrip("/"), int(sys.argv[2])
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]


def counter(name):
    for line in urllib.request.urlopen(url + "/metrics").read().decode().splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            return float(line.rsplit(" ", 1)[1])
    return None


rows = []
for i in range(n):
    drafts0 = counter("vllm:spec_decode_num_drafts_total")
    body = {"model": model, "stream": True, "max_tokens": 300, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"({i}) Explain in about 250 words how a heat pump works."}]}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.monotonic(); first = last = None; toks = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                toks = d["usage"]["completion_tokens"]
            if d.get("choices") and d["choices"][0]["delta"].get("content"):
                last = time.monotonic(); first = first or last
    drafts1 = counter("vllm:spec_decode_num_drafts_total")
    decode_s = last - first
    steps = (drafts1 - drafts0) if drafts0 is not None and drafts1 > drafts0 else toks  # no MTP: 1 step = 1 token
    row = dict(ttft=first - t0, tok_s=(toks - 1) / decode_s, ms_tok=decode_s / (toks - 1) * 1000,
               ms_step=decode_s / max(steps - 1, 1) * 1000, toks=toks, steps=steps)
    rows.append(row)
    print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
med = {k: statistics.median(r[k] for r in rows) for k in ("ttft", "tok_s", "ms_tok", "ms_step")}
print("MEDIAN " + " ".join(f"{k} {v:.3f}" for k, v in med.items()))
