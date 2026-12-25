"""gather.py [CHUNKS]   random-read speed of GPU memory by footprint: does fragmented system memory slow the GPU down?

The GPU's address-translation caches cover much less memory when an allocation consists of small pages. Reads 64-byte
rows at random from the first R bytes of 1 GiB chunks as they come from the driver; prints GB/s per R, the spread over
chunks, and a sequential sum for comparison."""
import ctypes, mmap, sys, time
import torch
cuda = ctypes.CDLL("libcuda.so.1"); cuda.cuInit(0); d, c = ctypes.c_int(), ctypes.c_void_p(); cuda.cuDeviceGet(ctypes.byref(d), 0)
t = 0
while cuda.cuDevicePrimaryCtxRetain(ctypes.byref(c), d):   # needs a contiguous block: compact and ask again
    a = mmap.mmap(-1, 512 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS); a.madvise(mmap.MADV_HUGEPAGE)
    for o in range(0, len(a), 2 << 20): a[o] = 1
    a.close(); t += 1
print("context after", t, "retries")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
chunks = [torch.ones((1 << 30) // 64, 16, device="cuda") for _ in range(n)]
rows = 1 << 22


def speed(f, by, reps=6):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(reps): f()
    torch.cuda.synchronize(); return by * reps / (time.time() - t) / 1e9


for mb in (16, 64, 256, 1024):
    idx = torch.randint(0, (mb << 20) // 64, (rows,), device="cuda")
    v = sorted(speed(lambda: torch.index_select(x, 0, idx), rows * 64) for x in chunks)
    print(f"random 64 B rows in {mb:5d} MiB: min {v[0]:6.1f} median {v[n//2]:6.1f} max {v[-1]:6.1f} GB/s")
v = sorted(speed(lambda: x.sum(), 1 << 30) for x in chunks)
print(f"sequential sum of 1 GiB      : min {v[0]:6.1f} median {v[n//2]:6.1f} max {v[-1]:6.1f} GB/s")
del chunks; torch.cuda.empty_cache()
big = torch.ones((n << 30) // 64, 16, device="cuda")
idx = torch.randint(0, big.shape[0], (rows,), device="cuda")
print(f"random 64 B rows in {n} GiB (one allocation): {speed(lambda: torch.index_select(big, 0, idx), rows * 64):6.1f} GB/s")
