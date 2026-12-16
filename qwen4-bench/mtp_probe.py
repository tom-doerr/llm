"""mtp_probe.py URL N OUT.jsonl   single-stream decode speed + MTP acceptance per prompt kind.

For each kind (prose, code, json) and temperature (0 and the model's generation-config default), streams N requests
(round-robin over the groups) (thinking off, up to 400 tokens) and records decode tok/s, TTFT and the server's speculative
decoding counters for that request alone: drafts (= verify steps), draft tokens, accepted tokens, accepted per
position. Prints one line per (kind, temperature) with medians. Nothing else may run on the server meanwhile.
"""
import json
import statistics
import sys
import time
import urllib.request

url, n, out = sys.argv[1].rstrip("/"), int(sys.argv[2]), sys.argv[3]
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]

PROMPTS = {
    "prose": "({i}) Explain in about 300 words how a heat pump works, for a homeowner deciding whether to buy one.",
    "code": "({i}) Write a Python module that parses an Apache access log, aggregates requests per IP and per hour, "
            "and prints the top 10 IPs. Include type hints, docstrings and a small argparse CLI. Code only.",
    "json": "({i}) Return a JSON array of 12 fictional employees, each with keys id, name, department, title, "
            "start_date (ISO), salary_eur, skills (list of 3 strings) and manager_id. JSON only, no prose.",
}


def counters():
    vals = {}
    for line in urllib.request.urlopen(url + "/metrics").read().decode().splitlines():
        if not line.startswith("vllm:spec_decode_num_"):
            continue
        name, v = line.rsplit(" ", 1)
        key = name.split("{")[0]
        pos = name.split('position="')[1].split('"')[0] if 'position="' in name else None
        vals[(key, pos)] = vals.get((key, pos), 0.0) + float(v)
    return vals


def one(kind, temp, i):
    body = {"model": model, "stream": True, "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": PROMPTS[kind].format(i=i)}]}
    if temp is not None:
        body["temperature"] = temp
    c0 = counters()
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
    c1 = counters()
    diff = {k: c1.get(k, 0.0) - c0.get(k, 0.0) for k in c1}
    drafts = diff.get(("vllm:spec_decode_num_drafts_total", None), 0.0)
    dtoks = diff.get(("vllm:spec_decode_num_draft_tokens_total", None), 0.0)
    acc = diff.get(("vllm:spec_decode_num_accepted_tokens_total", None), 0.0)
    per_pos = {p: v for (k, p), v in diff.items() if k == "vllm:spec_decode_num_accepted_tokens_per_pos_total"}
    decode_s = last - first
    return dict(kind=kind, temp=temp, i=i, toks=toks, ttft=first - t0, tok_s=(toks - 1) / decode_s,
                drafts=drafts, accept_rate=acc / dtoks if dtoks else None,
                accepted_per_step=1 + acc / drafts if drafts else 1.0,
                accept_per_pos=[per_pos[p] / drafts for p in sorted(per_pos, key=int)] if drafts else [])


one("prose", 0, -1)  # warm-up, not recorded
# Round-robin (Dec 16): spark-3's other GPU tenants slow the server in bursts of a minute or so; interleaving the
# kinds and temperatures spreads that over every group instead of hitting one group's consecutive requests.
groups = [(kind, temp) for kind in PROMPTS for temp in (0, None)]
allrows = {g: [] for g in groups}
with open(out, "a") as f:
    for i in range(n):
        for kind, temp in groups:
            r = one(kind, temp, i)
            r["t"] = time.time()
            allrows[(kind, temp)].append(r)
            f.write(json.dumps(r) + "\n"); f.flush()
    for kind, temp in groups:
            rows = allrows[(kind, temp)]
            med = lambda k: statistics.median(r[k] for r in rows if r[k] is not None)
            ar = [r["accept_rate"] for r in rows if r["accept_rate"] is not None]
            pos = [statistics.mean(r["accept_per_pos"][j] for r in rows) for j in range(len(rows[0]["accept_per_pos"]))]
            print(f"{kind:5s} temp {'default' if temp is None else temp:7} tok/s {med('tok_s'):6.1f} "
                  f"ttft {med('ttft'):.3f} tokens/step {med('accepted_per_step'):.2f} "
                  f"accept {statistics.median(ar) if ar else float('nan'):.2f} per-pos {[round(x, 2) for x in pos]}",
                  flush=True)
