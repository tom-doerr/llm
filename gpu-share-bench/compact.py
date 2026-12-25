"""compact.py GIB [LOOP_SECONDS]   make contiguous memory for a new CUDA context on GB10.

A context needs a contiguous order>=9 block and otherwise fails with 'out of memory' (cuDevicePrimaryCtxRetain).
Faulting in huge pages makes the kernel compact; freeing them leaves such blocks. With LOOP_SECONDS it holds GIB in
256 MiB pieces and keeps freeing and re-faulting one after the other, so blocks stay available during a slow start
(vLLM creates its context ~20 s after `docker run`; a single pass is used up by other processes long before)."""
import mmap, sys, time
HUGE, PIECE = 2 << 20, 256 << 20


def piece():
    a = mmap.mmap(-1, PIECE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    a.madvise(mmap.MADV_HUGEPAGE)
    for o in range(0, PIECE, HUGE):
        a[o] = 1
    return a


held = [piece() for _ in range(int(float(sys.argv[1]) * 4))]
end = time.time() + (float(sys.argv[2]) if len(sys.argv) > 2 else 0)
while time.time() < end:
    old = held.pop(0); old.close(); time.sleep(0.15); held.append(piece())
