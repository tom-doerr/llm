# ctx-retry: vLLM waits for contiguous memory instead of dying at CUDA init (GB10, Dec 25 2026)

`ctx-retry.diff` is against `gpu_worker.py` of image `vllm/vllm-openai:qwen4` (0.1.dev26393). arm.sh mounts the patched tree
with `PATCH_DIR=.../patches/ctx-retry` (the tree itself is gitignored: extract the file from the image and `patch -p1`).
For another version: `gpu-share-bench/patch_ctx.py PATCHED_OLD NEW_ORIGINAL OUT` (worked for nightly-82b5942).
`VLLM_CTX_RETRY_S` = how long it tries (default 900 s). It logs "CUDA context created after N retries".
