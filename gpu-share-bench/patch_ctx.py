"""patch_ctx.py PATCHED_OLD NEW_ORIGINAL OUT   put the retain_cuda_context patch into another version's gpu_worker.py"""
import re, sys
old, new = open(sys.argv[1]).read(), open(sys.argv[2]).read()
helper = re.search(r"def retain_cuda_context\(.*?\n\n\n(?=class |def |@)", old, re.S)[0]
m = re.search(r"\n( +)torch\.accelerator\.set_device_index\(self\.device\)\n", new) or re.search(r"\n( +)torch\.cuda\.set_device\(self\.device\)\n", new)
if not m or not re.search(r"^import os$", new, re.M):
    sys.exit("patch_ctx: no place for the patch in the new gpu_worker.py")
new = new[:m.start() + 1] + f"{m[1]}retain_cuda_context(self.device.index or 0)\n" + new[m.start() + 1:]
i = new.index("\nclass ") + 1
open(sys.argv[3], "w").write(new[:i] + helper + new[i:])
