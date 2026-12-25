"""step_probe.py OUT.jsonl PROFILE_DIR   decode-step cost of the running server by batch size and context length.

For each (concurrency, prompt tokens): start N streams of synthetic text (ignore_eos), wait until every one is past its
prefill, then time the pure decode steps from the server's iteration counter; for the cells in PROFILE also record
8 steps with the engine's torch profiler (kernel trace, no stacks). No production prompts involved."""
import asyncio, json, os, random, sys, time
import aiohttp

URL, MODEL = "http://127.0.0.1:8100", "RadixArk/Qwen4-35B-A3B-NVFP4"
CELLS = [(1, 500), (1, 16000), (4, 500), (8, 500), (16, 500), (16, 8000), (16, 16000), (32, 500), (32, 8000),
         (64, 500), (64, 6000)]
PROFILE = {(1, 500), (16, 8000), (64, 6000)}
if os.environ.get("CELLS"):  # "1x500,64x6000": only these, without traces
    CELLS, PROFILE = [tuple(map(int, c.split("x"))) for c in os.environ["CELLS"].split(",")], set()
WORDS = "river stone market window forest engine paper signal garden copper winter bridge yellow travel object".split()


async def stream(s, n_tokens, first, stop):
    rng = random.Random(random.random())
    text = " ".join(rng.choice(WORDS) for _ in range(int(n_tokens)))
    body = {"model": MODEL, "prompt": text + "\n\nContinue with a long story:", "max_tokens": 6000, "ignore_eos": True,
            "temperature": 0.7, "stream": True}
    async with s.post(URL + "/v1/completions", json=body) as r:
        assert r.status == 200, await r.text()
        async for raw in r.content:
            if raw.startswith(b"data:") and not first.done():
                first.set_result(None)
            if stop.is_set():
                return


async def counters(s):
    async with s.get(URL + "/metrics") as r:
        t = await r.text()
    def c(n):
        return sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines() if l.startswith(n + "{"))
    return time.time(), c("vllm:iteration_tokens_total_count"), c("vllm:generation_tokens_total"), c("vllm:kv_cache_usage_perc")


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800), connector=aiohttp.TCPConnector(limit=0)) as s:
        for n, ptok in CELLS:
            stop = asyncio.Event(); loop = asyncio.get_running_loop()
            firsts = [loop.create_future() for _ in range(n)]
            tasks = [asyncio.create_task(stream(s, ptok, f, stop)) for f in firsts]
            await asyncio.wait_for(asyncio.gather(*firsts), 900)
            await asyncio.sleep(2)
            t0, i0, g0, kv = await counters(s); await asyncio.sleep(12); t1, i1, g1, _ = await counters(s)
            r = {"n": n, "prompt_tokens": ptok, "step_ms": round(1e3 * (t1 - t0) / (i1 - i0), 2),
                 "tok_s": round((g1 - g0) / (t1 - t0), 1), "tok_per_req_step": round((g1 - g0) / (i1 - i0) / n, 2), "kv": round(kv, 4)}
            if (n, ptok) in PROFILE:
                async with s.post(URL + "/start_profile", json={"max_iterations": 8, "profile_prefix": f"n{n}-p{ptok}"}) as p:
                    r["profile_status"] = p.status
                    if p.status != 200: r["profile_error"] = (await p.text())[:300]
                await asyncio.sleep(12)
                async with s.post(URL + "/stop_profile") as p: r["stop_status"] = p.status
            stop.set(); [t.cancel() for t in tasks]; await asyncio.gather(*tasks, return_exceptions=True)
            print(json.dumps(r), flush=True); open(sys.argv[1], "a").write(json.dumps(r) + "\n")
            await asyncio.sleep(4)
asyncio.run(main())
