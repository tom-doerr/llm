# Pin the Engram (ngram_embedding) table pages of the Qwen4 checkpoint in RAM for SECONDS, then exit (unpins).
# Exits early when MemAvailable drops below GUARD_GB. Usage: engram_pin.py SECONDS GUARD_GB
import ctypes,mmap,os,glob,json,struct,sys,time
secs,guard=float(sys.argv[1]),float(sys.argv[2])
libc=ctypes.CDLL("libc.so.6",use_errno=True); libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.mlock.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
P=mmap.PAGESIZE
def avail(): return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1])/2**20
snap=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/*/"))[0]
pinned=0
for f in sorted(glob.glob(snap+"model-*.safetensors")):
    fd=os.open(f,os.O_RDONLY); size=os.fstat(fd).st_size
    with open(f,"rb") as fh: n=struct.unpack("<Q",fh.read(8))[0]; h=json.loads(fh.read(n))
    rng=[(8+n+t["data_offsets"][0],8+n+t["data_offsets"][1]) for k,t in h.items() if k!="__metadata__" and "ngram_embedding" in k]
    if not rng: os.close(fd); continue
    addr=libc.mmap(None,size,1,1,fd,0)
    for a,b in rng:
        if avail()<guard: print(f"guard hit while pinning at {pinned/2**30:.1f} GiB, exiting",flush=True); sys.exit(1)
        lo=a//P*P
        if libc.mlock(ctypes.c_void_p(addr+lo),b-lo)!=0: raise OSError(ctypes.get_errno(),"mlock failed")
        pinned+=b-lo
print(f"{time.strftime('%T')} pinned {pinned/2**30:.1f} GiB, MemAvailable {avail():.1f} GiB",flush=True)
end=time.time()+secs
while time.time()<end:
    if avail()<guard: print(f"{time.strftime('%T')} guard: MemAvailable {avail():.1f} < {guard}, unpinning",flush=True); sys.exit(1)
    time.sleep(2)
print(f"{time.strftime('%T')} done, unpinning",flush=True)
