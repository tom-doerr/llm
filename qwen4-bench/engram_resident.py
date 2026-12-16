# Print how much of the Engram (ngram_embedding) table of the Qwen4 checkpoint is in page cache (mincore).
import ctypes,mmap,os,glob,json,struct,sys
libc=ctypes.CDLL("libc.so.6",use_errno=True); libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_char_p]
P=mmap.PAGESIZE
snap=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/*/"))[0]
warm = len(sys.argv)>1 and sys.argv[1]=="warm"
tc=tt=0
for f in sorted(glob.glob(snap+"model-*.safetensors")):
    fd=os.open(f,os.O_RDONLY); size=os.fstat(fd).st_size
    with open(f,"rb") as fh: n=struct.unpack("<Q",fh.read(8))[0]; h=json.loads(fh.read(n))
    rng=[(8+n+t["data_offsets"][0],8+n+t["data_offsets"][1]) for k,t in h.items() if k!="__metadata__" and "ngram_embedding" in k]
    if warm:
        for a,b in rng:
            off=a
            while off<b:
                os.pread(fd,min(16<<20,b-off),off); off+=16<<20
    addr=libc.mmap(None,size,1,1,fd,0); pages=(size+P-1)//P; vec=ctypes.create_string_buffer(pages)
    libc.mincore(ctypes.c_void_p(addr),size,vec); v=vec.raw; libc.munmap(ctypes.c_void_p(addr),size)
    for a,b in rng:
        lo,hi=a//P,(b-1)//P+1; tc+=sum(x&1 for x in v[lo:hi]); tt+=hi-lo
    os.close(fd)
print(f"{100*tc/tt:.0f}")
