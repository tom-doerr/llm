#!/usr/bin/env python3
"""Accuracy on a fixed MMLU-Pro sample, thinking off, greedy: the same questions for every arm.

Usage: quality_mmlupro.py QUESTIONS.jsonl OUT.jsonl --url URL --model ID [--concurrency 32] [--max-tokens 2048]
Prints accuracy, the share of answers with no parseable letter, and per-category accuracy.
"""
import argparse, asyncio, collections, json, re

import aiohttp

LETTERS = "ABCDEFGHIJ"
ANS = [re.compile(r"answer is \(?([A-J])\)?"), re.compile(r"[Aa]nswer:\s*\(?([A-J])\)?")]


def prompt(q):
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(q["options"]))
    return (f"The following is a multiple choice question about {q['category']}. Think step by step, "
            f"then finish with \"The answer is (X)\" where X is the letter.\n\nQuestion: {q['q']}\n\nOptions:\n{opts}")


def extract(text):
    for rx in ANS:
        m = rx.findall(text)
        if m:
            return m[-1]
    return None


async def ask(session, url, model, q, max_tokens, sem):
    async with sem:
        body = {"model": model, "messages": [{"role": "user", "content": prompt(q)}], "temperature": 0,
                "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        async with session.post(url, json=body) as r:
            if r.status != 200:
                return {"id": q["id"], "error": f"HTTP {r.status}: {(await r.text())[:200]}"}
            d = await r.json()
        text = d["choices"][0]["message"].get("content") or ""
        pred = extract(text)
        return {"id": q["id"], "category": q["category"], "answer": q["answer"], "pred": pred,
                "correct": pred == q["answer"], "finish": d["choices"][0].get("finish_reason"),
                "completion_tokens": d["usage"]["completion_tokens"], "text": text}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=2048)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions)]
    sem = asyncio.Semaphore(a.concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        res = await asyncio.gather(*[ask(s, a.url.rstrip("/") + "/v1/chat/completions", a.model, q, a.max_tokens, sem)
                                     for q in qs])
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if "error" not in r]
    errs = len(res) - len(ok)
    acc = sum(r["correct"] for r in ok) / len(qs)
    nopred = sum(r["pred"] is None for r in ok)
    cut = sum(r["finish"] == "length" for r in ok)
    print(f"accuracy {acc:.3f} ({sum(r['correct'] for r in ok)}/{len(qs)}), no letter {nopred}, "
          f"cut by max_tokens {cut}, errors {errs}")
    by = collections.defaultdict(list)
    for r in ok:
        by[r["category"]].append(r["correct"])
    print(" ".join(f"{c}:{sum(v)}/{len(v)}" for c, v in sorted(by.items())))


if __name__ == "__main__":
    asyncio.run(main())
