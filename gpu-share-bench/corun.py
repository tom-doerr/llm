"""corun.py OUT.jsonl   co-run matrix on one GPU: time slicing vs CUDA MPS vs MPS with SM limits (inside a container).

Each run starts 1-2 worker.py clients at the same moment for SECONDS and records their rates, plus power and clock.
MPS runs talk to the benchmark's OWN MPS daemon (pipe dir MPS_PIPE), never to production's: a faulting MPS client
takes every client of its server down. A client spec is ROLE[:SM_PERCENT][:lowprio]."""
import json, os, subprocess, sys, tempfile, time

SECONDS = float(os.environ.get("SECONDS_PER_RUN", 25))
MPS = {"CUDA_MPS_PIPE_DIRECTORY": os.environ["MPS_PIPE"], "CUDA_MPS_LOG_DIRECTORY": os.environ["MPS_LOG"]}
MATRIX = [
    ("alone", "ts", ["mem"]), ("alone", "ts", ["gemm"]), ("alone", "ts", ["gemms"]),
    ("sm-curve", "mps", ["mem:100"]), ("sm-curve", "mps", ["mem:75"]), ("sm-curve", "mps", ["mem:50"]),
    ("sm-curve", "mps", ["mem:35"]), ("sm-curve", "mps", ["mem:25"]), ("sm-curve", "mps", ["mem:15"]),
    ("sm-curve", "mps", ["gemm:75"]), ("sm-curve", "mps", ["gemm:50"]), ("sm-curve", "mps", ["gemm:25"]),
    ("pair", "ts", ["mem", "gemm"]), ("pair", "ts", ["mem", "gemms"]), ("pair", "ts", ["mem", "mem"]),
    ("pair", "ts", ["gemm", "gemm"]),
    ("pair", "mps", ["mem", "gemm"]), ("pair", "mps", ["mem", "gemms"]), ("pair", "mps", ["mem", "gemm::lowprio"]),
    ("pair", "mps", ["mem:50", "gemm:50"]), ("pair", "mps", ["mem:35", "gemm:65"]),
    ("pair", "mps", ["mem:25", "gemm:75"]), ("pair", "mps", ["mem:100", "gemm:65"]),
    ("pair", "mps", ["mem:50", "mem:50"]), ("pair", "mps", ["gemm:50", "gemm:50"]),
    ("alone", "ts", ["mem"]), ("alone", "ts", ["gemm"]),
]


if os.environ.get("MATRIX"):  # "ts:mem+dit;mps:mem@50+dit@50": SHARING:SPEC+SPEC, @ = SM percent
    MATRIX = [("custom", m.split(":", 1)[0], [c.replace("@", ":") for c in m.split(":", 1)[1].split("+")])
              for m in os.environ["MATRIX"].split(";")]


def smi():
    q = "power.draw,clocks.sm,temperature.gpu"
    return [float(v) for v in subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], text=True).split(",")]


def run(kind, sharing, specs):
    start = time.time() + 14
    procs, outs = [], []
    for spec in specs:
        role, pct, prio = (spec.split(":") + ["", ""])[:3]
        env = dict(os.environ)
        if sharing == "mps":
            env.update(MPS)
            if pct:
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = pct
            if prio == "lowprio":
                env["CUDA_MPS_CLIENT_PRIORITY"] = "1"
        out = tempfile.mktemp(suffix=".json"); outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "/bench/worker.py", role, str(SECONDS), out, str(start)],
                                      env=env, stderr=subprocess.PIPE, text=True))
    time.sleep(max(0, start - time.time()) + SECONDS / 2)
    power = smi()
    res = {"kind": kind, "sharing": sharing, "specs": specs, "t": time.time(), "power_w": power[0],
           "clock_mhz": power[1], "temp_c": power[2], "clients": []}
    for p, out in zip(procs, outs):
        err = p.communicate(timeout=300)[1]
        res["clients"].append(json.load(open(out)) if p.returncode == 0 else {"error": err[-400:]})
    return res


with open(sys.argv[1], "a") as f:
    for m in MATRIX:
        r = run(*m)
        f.write(json.dumps(r) + "\n"); f.flush()
        print(m[1], "+".join(m[2]), "|", " | ".join(
            f"{c['rate']:.1f} {c['unit']} p50 {c['ms_p50']:.0f} p95 {c['ms_p95']:.0f} ms" if "rate" in c else "ERROR " + c["error"][-160:]
            for c in r["clients"]), "|", f"{r['power_w']:.0f} W {r['clock_mhz']:.0f} MHz", flush=True)
