"""trace_stats.py TRACE.json.gz...   GPU busy share, gaps and top kernels of a torch-profiler trace (decode steps)."""
import collections, gzip, json, re, sys

for path in sys.argv[1:]:
    ev = json.load(gzip.open(path) if path.endswith(".gz") else open(path))["traceEvents"]
    g = sorted((float(e["ts"]), float(e["dur"]), e["name"], e["cat"]) for e in ev
               if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    if not g:
        print(path, "no GPU events; categories:", collections.Counter(e.get("cat") for e in ev).most_common(8)); continue
    span = max(a + d for a, d, *_ in g) - g[0][0]
    busy, end, gaps = 0.0, g[0][0], []
    for a, d, *_ in g:
        if a > end: gaps.append(a - end)
        busy += max(0.0, a + d - max(a, end)); end = max(end, a + d)
    print(f"== {path.split('/')[-1]}: span {span/1e3:.1f} ms, GPU busy {busy/span:.1%}, {len(g)} GPU ops, "
          f"gaps >50us: {sum(x > 50 for x in gaps)} totalling {sum(x for x in gaps if x > 50)/1e3:.1f} ms, >1ms: "
          f"{sum(x > 1000 for x in gaps)} totalling {sum(x for x in gaps if x > 1000)/1e3:.1f} ms")
    tot, cnt = collections.Counter(), collections.Counter()
    for _, d, n, _ in g:
        k = re.sub(r"<.*", "", re.sub(r"\(.*", "", n))[:90]; tot[k] += d; cnt[k] += 1
    for k, v in tot.most_common(22):
        print(f"   {v/busy:6.1%} {v/1e3:8.2f} ms  x{cnt[k]:5d}  avg {v/cnt[k]:7.1f} us  {k}")
