"""dit_load.py OUT.jsonl [SECONDS]   a steady diffusion-transformer load (stands in for SeedVR2 / FLUX / LTX renders).

One "step" = 24 transformer blocks (hidden 3072, 24 heads, 4x MLP, bf16, SDPA) over 14,080 latent tokens, the size of
a 1280x704x121 LTX clip; weights are 4 distinct blocks reused, so it holds ~4 GB instead of 20+. Writes one line per
step (end time, seconds) so any time window of a co-run can be scored. Stops cleanly on SIGTERM after the step in
flight: killing an MPS client mid-kernel takes every client of that MPS server down."""
import json, signal, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

D, H, N, BLOCKS, DISTINCT = 3072, 24, 14080, 24, 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.up, self.down = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x):
        q, k, v = self.qkv(self.n1(x)).view(1, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, N, D))
        return x + self.down(F.gelu(self.up(self.n2(x))))


stop = False
def on_term(*_):
    global stop; stop = True
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
end = time.time() + (float(sys.argv[2]) if len(sys.argv) > 2 else 1e9)
with torch.inference_mode(), open(sys.argv[1], "a") as f:
    blocks = [Block().to("cuda", torch.bfloat16) for _ in range(DISTINCT)]
    x = torch.randn(1, N, D, device="cuda", dtype=torch.bfloat16)
    print("dit_load running", flush=True)
    while not stop and time.time() < end:
        t = time.time(); y = x
        for i in range(BLOCKS):
            y = blocks[i % DISTINCT](y)
        torch.cuda.synchronize()
        f.write(json.dumps({"t": time.time(), "s": time.time() - t}) + "\n"); f.flush()
print("dit_load stopped cleanly", flush=True)
