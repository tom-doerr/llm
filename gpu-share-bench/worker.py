"""worker.py ROLE SECONDS OUT START_AT   one GPU client of the co-run benchmark (run by corun.py).

Roles: mem    sums a 4 GiB tensor (~16 ms per op alone): limited by memory bandwidth, like LLM decode
       gemm   8192^3 bf16 matmul (~1.1 TFLOP per op): limited by compute, like a diffusion transformer
       gemms  the same work as 64 small 2048^3 matmuls (short kernels)
       alu    lgamma over a 1 M element tensor that stays in the L2 cache: pure arithmetic, no memory traffic
       dit    one transformer block of a video diffusion model (14,080 tokens, hidden 3072, bf16, SDPA)
Keeps two ops queued, so the GPU never waits for this process. Records per op the completion time and the duration
between its GPU start and end events. Allocation retries: a fragmented GB10 refuses new CUDA contexts at times."""
import json, sys, time
import mmap
import torch


def compact(gib):
    """Fault in huge pages so the kernel compacts: a new GB10 CUDA context needs a contiguous order>=9 block."""
    area = mmap.mmap(-1, gib << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    area.madvise(mmap.MADV_HUGEPAGE)
    for o in range(0, len(area), 2 << 20):
        area[o] = 1
    area.close()


for attempt in range(6):
    try:
        torch.zeros(1, device="cuda"); break
    except RuntimeError as e:
        if "out of memory" not in str(e) or attempt == 5:
            raise
        print(f"no CUDA context (attempt {attempt}): compacting", file=sys.stderr); compact(8)

role, seconds, out, start_at = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
dev = "cuda"
if role == "mem":
    x = torch.ones(1 << 30, dtype=torch.float32, device=dev)
    op, unit, per_op = (lambda: torch.sum(x)), "GB/s", x.numel() * 4 / 1e9
elif role == "gemm":
    a = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev); b = a.clone(); c = torch.empty_like(a)
    op, unit, per_op = (lambda: torch.matmul(a, b, out=c)), "TFLOP/s", 2 * 8192**3 / 1e12
elif role == "gemms":
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device=dev); b = a.clone(); c = torch.empty_like(a)
    def op():
        for _ in range(64):
            torch.matmul(a, b, out=c)
    unit, per_op = "TFLOP/s", 64 * 2 * 2048**3 / 1e12
elif role == "alu":
    a = torch.rand(1 << 20, dtype=torch.float32, device=dev) + 1.5; c = torch.empty_like(a)
    def op():
        for _ in range(150):
            torch.lgamma(a, out=c)
    unit, per_op = "Gelem/s", 150 * a.numel() / 1e9
elif role == "dit":
    import torch.nn.functional as F
    N, D, H = 14080, 3072, 24
    w = [torch.randn(o, i, dtype=torch.bfloat16, device=dev) * 0.01 for i, o in ((D, 3 * D), (D, D), (D, 4 * D), (4 * D, D))]
    x = torch.randn(1, N, D, dtype=torch.bfloat16, device=dev)
    @torch.inference_mode()
    def op():
        q, k, v = F.linear(x, w[0]).view(1, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = x + F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, N, D), w[1])
        return y + F.linear(F.gelu(F.linear(y, w[2])), w[3])
    unit, per_op = "blocks/s", 1
else:
    raise SystemExit(f"unknown role {role}")
for _ in range(5):
    op()
torch.cuda.synchronize()
while time.time() < start_at:
    time.sleep(0.005)
t0, end, queue, done = time.time(), time.time() + seconds, [], []
while time.time() < end:
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); op(); e.record(); queue.append((s, e))
    if len(queue) > 2:
        s0, e0 = queue.pop(0); e0.synchronize(); done.append((time.time() - t0, s0.elapsed_time(e0)))
wall = time.time() - t0
torch.cuda.synchronize()
ms = sorted(d for _, d in done); n = len(ms)
json.dump({"role": role, "unit": unit, "rate": n * per_op / wall, "ops": n, "wall": wall,
           "ms_p50": ms[n // 2], "ms_p95": ms[int(n * 0.95)], "ms_max": ms[-1]}, open(out, "w"))
