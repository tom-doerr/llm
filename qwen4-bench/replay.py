#!/usr/bin/env python3
"""Closed-loop replay of production chat requests against an OpenAI-compatible vLLM server.

Usage: replay.py WORKLOAD.jsonl OUT.jsonl --url http://127.0.0.1:8000 --model ID --concurrency 64
                 [--duration 900] [--warmup 120] [--max-requests N] [--temperature T]
C workers keep C requests in flight; each takes the next workload line (cycling). Every response is
streamed, so time-to-first-token and the inter-token gap are measured client-side; usage gives exact
token counts. Requests that START during the warm-up are marked warmup=true (excluded by analyze.py).
The workload's own sampling params are replayed (temperature, top_p, top_k, min_p, presence_penalty,
max_tokens, chat_template_kwargs); --temperature overrides temperature for every request.
"""
import argparse, asyncio, json, time

import aiohttp


def body_for(row, model, temperature):
    p = dict(row["params"])
    b = {"model": model, "messages": row["messages"], "stream": True,
         "stream_options": {"include_usage": True, "continuous_usage_stats": False}}
    for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
              "repetition_penalty", "max_tokens", "stop", "chat_template_kwargs"):
        if k in p and p[k] is not None:
            b[k] = p[k]
    if "top_k" in b:
        b["top_k"] = int(b["top_k"])
    if temperature is not None:
        b["temperature"] = temperature
    return b


async def one(session, url, body):
    t0 = time.time()
    ttft = None
    last = None
    gaps = []
    text = []
    reasoning_chars = 0
    usage = None
    finish = None
    err = None
    try:
        async with session.post(url, json=body) as resp:
            if resp.status != 200:
                err = f"HTTP {resp.status}: {(await resp.text())[:300]}"
            else:
                async for raw in resp.content:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = d.get("content") or ""
                        rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                        if piece or rpiece:
                            now = time.time()
                            if ttft is None:
                                ttft = now - t0
                            elif last is not None:
                                gaps.append(now - last)
                            last = now
                            text.append(piece)
                            reasoning_chars += len(rpiece)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
    except Exception as e:  # recorded per request, never hidden: analyze.py counts errors
        err = f"{type(e).__name__}: {e}"
    return {"t_start": t0, "t_end": time.time(), "ttft": ttft, "chunk_gaps": gaps, "finish": finish,
            "usage": usage, "error": err, "output": "".join(text), "reasoning_chars": reasoning_chars}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--duration", type=float, default=900)
    ap.add_argument("--warmup", type=float, default=120)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.workload)]
    url = args.url.rstrip("/") + "/v1/chat/completions"
    t_begin = time.time()
    t_stop = t_begin + args.warmup + args.duration
    idx = 0
    done = 0
    lock = asyncio.Lock()
    out = open(args.out, "w")

    async def worker(session):
        nonlocal idx, done
        while time.time() < t_stop and (not args.max_requests or idx < args.max_requests):
            async with lock:
                i = idx
                idx += 1
            row = rows[i % len(rows)]
            started = time.time()
            r = await one(session, url, body_for(row, args.model, args.temperature))
            r.update({"i": i, "workload_index": i % len(rows), "project": row["project"],
                      "warmup": started < t_begin + args.warmup, "concurrency": args.concurrency,
                      "requested_max_tokens": row["params"].get("max_tokens")})
            out.write(json.dumps(r) + "\n")
            out.flush()
            done += 1

    timeout = aiohttp.ClientTimeout(total=3600)
    conn = aiohttp.TCPConnector(limit=args.concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        async def progress():
            while True:
                await asyncio.sleep(60)
                print(f"{time.time() - t_begin:6.0f}s done={done}", flush=True)
        async def snapshot(tag, at):
            await asyncio.sleep(max(0, at - time.time()))
            async with session.get(args.url.rstrip("/") + "/metrics") as r:
                metrics[tag] = {"t": time.time(), "text": await r.text()}

        metrics = {}
        p = asyncio.create_task(progress())
        snaps = [asyncio.create_task(snapshot("window_start", t_begin + args.warmup)),
                 asyncio.create_task(snapshot("window_end", t_stop))]
        tasks = [asyncio.create_task(worker(session)) for _ in range(args.concurrency)]
        # hard stop: requests still running at the window end are cancelled (server counters cover them)
        await asyncio.wait(tasks, timeout=max(0, t_stop - time.time()) + 5)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*snaps)
        p.cancel()
    out.close()
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(metrics, f)
    print(f"finished: {done} requests in {time.time() - t_begin:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
