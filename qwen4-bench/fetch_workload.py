#!/usr/bin/env python3
"""Pull real production chat requests (sent to the spark-2 vLLM) from Phoenix, for a replay benchmark.

Usage: fetch_workload.py OUT.jsonl [--hours 24] [--sample 800] [--seed 0]
Writes one JSON object per line: {"project", "start", "messages", "params", "prod_output_chars"}.
The output holds real production prompts: keep it off the public repo (write it outside ~/llm).
"""
import argparse, datetime as dt, json, random, sys, urllib.parse, urllib.request

PHOENIX = "http://localhost:6006"
PARAM_KEYS = ("temperature", "max_tokens", "top_p", "presence_penalty", "frequency_penalty", "stop", "n")


def get(path, **q):
    url = f"{PHOENIX}{path}?{urllib.parse.urlencode({k: v for k, v in q.items() if v is not None})}"
    with urllib.request.urlopen(url, timeout=300) as r:
        return json.load(r)


def messages_of(a):
    """Rebuild OpenAI chat messages from Phoenix's flattened attributes (text and image parts)."""
    msgs, i = [], 0
    while f"llm.input_messages.{i}.message.role" in a:
        pre = f"llm.input_messages.{i}.message"
        content = a.get(f"{pre}.content")
        if content is None:
            parts, j = [], 0
            while f"{pre}.contents.{j}.message_content.type" in a:
                c = f"{pre}.contents.{j}.message_content"
                if a[f"{c}.type"] == "text":
                    parts.append({"type": "text", "text": a.get(f"{c}.text", "")})
                elif a[f"{c}.type"] == "image":
                    url = a.get(f"{c}.image.image.url")
                    if not url or not url.startswith("data:image"):
                        return None  # image stripped (7-day retention) or remote: not replayable
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    return None
                j += 1
            if not parts:
                return None
            content = parts
        msgs.append({"role": a[f"{pre}.role"], "content": content})
        i += 1
    return msgs or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--sample", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window-min", type=float, default=10)
    ap.add_argument("--projects", default="", help="comma list; default all")
    args = ap.parse_args()
    start = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=args.hours)).isoformat()
    projects = args.projects.split(",") if args.projects else [p["name"] for p in get("/v1/projects")["data"]]
    rows, skipped = [], {"unreplayable": 0, "other_backend": 0}
    now = dt.datetime.now(dt.timezone.utc)
    step = dt.timedelta(minutes=args.window_min)
    for proj in projects:
      n = 0
      t = now - dt.timedelta(hours=args.hours)
      while t < now:  # small time windows: big multimodal spans make one long query time out
        cursor = None
        while True:
            d = get(f"/v1/projects/{urllib.parse.quote(proj)}/spans", limit=200, start_time=t.isoformat(),
                    end_time=min(t + step, now).isoformat(), cursor=cursor)
            for s in d["data"]:
                if s["span_kind"] != "LLM" or s.get("status_code") != "OK":
                    continue
                a = s["attributes"]
                p = json.loads(a.get("llm.invocation_parameters") or "{}")
                base = str(p.get("api_base") or p.get("base_url") or "")
                if s["name"] == "completion":  # litellm's inner span duplicates DSPy's LM.__call__
                    continue
                if "spark-2:8000" not in base and "192.168.110.2:8000" not in base and "vllm.tail" not in base:
                    skipped["other_backend"] += 1
                    continue
                msgs = messages_of(a)
                if msgs is None:
                    skipped["unreplayable"] += 1
                    continue
                params = {k: p[k] for k in PARAM_KEYS if k in p}
                params.update({k: v for k, v in (p.get("extra_body") or {}).items()})
                rows.append({"project": proj, "start": s["start_time"], "messages": msgs, "params": params,
                             "multimodal": any(isinstance(m["content"], list) for m in msgs),
                             "prod_output_chars": len(a.get("llm.output_messages.0.message.content") or "")})
                n += 1
            cursor = d.get("next_cursor")
            if not cursor:
                break
        t += step
      print(f"{proj}: {n} replayable spark-2 calls", file=sys.stderr, flush=True)
    print(f"total {len(rows)}, skipped {skipped}", file=sys.stderr)
    if not rows:
        sys.exit("no requests found")
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.sample]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
