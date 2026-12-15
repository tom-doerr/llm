"""gpu_load.py DUTY [SECONDS]   steady light GPU work: matmuls for DUTY of every 50 ms, sleep the rest.
Exits cleanly on SIGTERM (finishes the kernel in flight): killing an MPS client mid-kernel tears down every
MPS client on the GPU."""
import signal, sys, time
import torch
duty = float(sys.argv[1]); end = time.time() + float(sys.argv[2]) if len(sys.argv) > 2 else float("inf")
stop = False
def on_term(*_):
    global stop; stop = True
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
torch.cuda.synchronize(); print(f"gpu_load duty {duty} running", flush=True)
period = 0.05
while not stop and time.time() < end:
    t = time.time()
    while time.time() - t < period * duty:
        b = a @ a; torch.cuda.synchronize()
    time.sleep(max(0.0, period * (1 - duty)))
torch.cuda.synchronize(); print("gpu_load stopped cleanly", flush=True)
