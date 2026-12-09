#!/usr/bin/env python3
"""KV-offload correctness check: do answers that come from restored (offloaded) KV stay right and stay
in their own conversation?

offload_check.py FILLER.jsonl OUT.jsonl --url URL --model ID [--dossiers 48] [--tokens-per-dossier 9000]
                 [--rounds 3] [--concurrency 16]

Builds N long "dossiers" (filler text with 5 unique numeric facts each at 0/25/50/75/100 % depth). Every
round asks every dossier about each fact (thinking off, temperature 0, short answers), dossiers in a new
random order each round, so later rounds find their prefixes evicted from GPU KV and (with offload on)
restored from the CPU/NVMe tiers. A wrong answer that equals ANOTHER dossier's fact is counted as a LEAK
(cross-request KV mix-up); other wrong answers are plain errors. Compare an offload-off run with an
offload-on run: the leak count must be 0 and accuracy must not drop.
Filler = MMLU-Pro question text (public data), never production prompts.
"""
import argparse, asyncio, json, random, re

import aiohttp

KINDS = ["vault number", "badge number", "locker code", "ledger page", "radio channel"]


def build(filler, n, tokens, seed):
    rng = random.Random(seed)
    texts = [r["q"] for r in filler]
    used = set()
    dossiers = []
    for d in range(n):
        chunks, size = [], 0
        while size < tokens * 4:  # ~4 chars per token
            t = rng.choice(texts)
            chunks.append(t)
            size += len(t)
        facts = []
        for k in KINDS:
            while True:
                v = rng.randint(10000, 99999)
                if v not in used:
                    used.add(v)
                    break
            facts.append(v)
        body = chunks[:]
        for j, (k, v) in enumerate(zip(KINDS, facts)):
            pos = min(len(body), round(j / 4 * len(body)))
            body.insert(pos, f"IMPORTANT RECORD: in dossier {d}, the {k} is {v}.")
        dossiers.append({"id": d, "facts": facts,
                         "text": f"Dossier {d}. Read the whole dossier; questions follow.\n\n" + "\n\n".join(body)})
    owner = {v: d["id"] for d in dossiers for v in d["facts"]}
    return dossiers, owner


async def ask(session, url, model, doss, j, sem):
    async with sem:
        body = {"model": model, "temperature": 0, "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": doss["text"] + f"\n\nQuestion: what is the {KINDS[j]} "
                              f"in dossier {doss['id']}? Reply with the number only."}]}
        async with session.post(url, json=body) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}: {(await r.text())[:200]}"}
            d = await r.json()
        text = d["choices"][0]["message"].get("content") or ""
        m = re.search(r"\d{5}", text)
        return {"answer": int(m.group()) if m else None, "text": text,
                "cached_tokens": (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
                "prompt_tokens": d["usage"]["prompt_tokens"]}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filler")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dossiers", type=int, default=48)
    ap.add_argument("--tokens-per-dossier", type=int, default=9000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    filler = [json.loads(l) for l in open(a.filler)]
    dossiers, owner = build(filler, a.dossiers, a.tokens_per_dossier, a.seed)
    url = a.url.rstrip("/") + "/v1/chat/completions"
    sem = asyncio.Semaphore(a.concurrency)
    rng = random.Random(a.seed + 1)
    out = open(a.out, "w")
    total = {"right": 0, "leak": 0, "wrong": 0, "error": 0}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for rnd in range(a.rounds):
            jobs = [(d, j) for d in dossiers for j in range(len(KINDS))]
            rng.shuffle(jobs)
            res = await asyncio.gather(*[ask(s, url, a.model, d, j, sem) for d, j in jobs])
            c = {"right": 0, "leak": 0, "wrong": 0, "error": 0}
            cached = 0
            ptoks = 0
            for (d, j), r in zip(jobs, res):
                if "error" in r:
                    kind = "error"
                elif r["answer"] == d["facts"][j]:
                    kind = "right"
                elif r["answer"] in owner and owner[r["answer"]] != d["id"]:
                    kind = "leak"
                else:
                    kind = "wrong"
                c[kind] += 1
                cached += r.get("cached_tokens") or 0
                ptoks += r.get("prompt_tokens") or 0
                out.write(json.dumps({"round": rnd, "dossier": d["id"], "fact": j, "kind": kind, **r}) + "\n")
            for k in total:
                total[k] += c[k]
            print(f"round {rnd}: {c}  cached prompt tokens {cached}/{ptoks} ({cached/max(1,ptoks):.0%})", flush=True)
    out.close()
    print("TOTAL", total)


if __name__ == "__main__":
    asyncio.run(main())
