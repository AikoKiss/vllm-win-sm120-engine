# Handoff — `vllm-win-sm120-engine` (Private Full-Source Fork)

_Snapshot: 2026-12-21. See [README.md](README.md) for the full feature and benchmark summary._

## Git Remotes & Branching

- **`origin`:** `https://github.com/AikoKiss/vllm-win-sm120-engine.git` (private full-source engine repo, branch `main`)
- **`upstream`:** `https://github.com/vllm-project/vllm.git` (base commit `62d4bc3`)
- Inspect all custom engine changes vs upstream vLLM anytime with:
  ```powershell
  git diff 62d4bc3..HEAD --stat
  ```

## Where Things Live on the Workstation

| Component | Path |
|---|---|
| Full-source engine git repo | `C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\vllm-source` |
| Python 3.13 venv (installed wheel/site-packages) | `C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\.venv` |
| Local-only build dependencies (not in git) | `..\directstorage\`, `..\tools\bin\protoc.exe`, `..\cuda-shim\cuda.h` |
| Outer public patch repo (decoupled, Dec 15 snapshot) | `C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120` |

> **Important:** Whenever editing Python files in `vllm-source\vllm\`, keep `.venv\Lib\site-packages\vllm\` synced (or rebuild & reinstall the wheel via `build_vllm_sm120.bat`).

## Rebuilding Extensions / Wheel

Prerequisites (local-only, outside git):
- VS 2022 BuildTools (`vcvarsall.bat x64`), CUDA 13.4, Python 3.13 venv (`..\.venv`), `uv`, Rust (`~\.cargo\bin` optional).
- `..\directstorage\`: extracted Microsoft.Direct3D.DirectStorage 1.4.0 NuGet package (`dstorage*.dll` copied into `vllm\` at build time, gitignored).
- `..\tools\bin\protoc.exe`: protoc 37.0 win64.
- `..\cuda-shim\cuda.h`: CUDA 13.4 `include\cuda.h` patched with `win-sm120\cuda-shim-cuda.h.patch` (`CUtensorMap` `alignas(128)` → `alignas(64)`).

Build from the workspace root (`C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120`):
```powershell
.\build_vllm_sm120.bat
uv pip install --python .\.venv\Scripts\python.exe --reinstall --no-deps .\dist\vllm-0.34.0-cp313-cp313-win_amd64.whl
```

## Key Custom Engine Files (beyond upstream `62d4bc3`)

| Area | Files |
|---|---|
| Build & Windows patches | `CMakeLists.txt`, `cmake/utils.cmake`, `cutlass-windows.patch`, `cutlass-windows-sm120.patch`, `vllm-flash-attn-cutlass-windows.patch`, `build-034-win.bat` |
| Mistral 5 Nano / SM120a MXFP4-MXFP8 & GDP | `csrc/quantization/fp4/mxfp4_mxfp8_sm120.cuh`, `vllm/models/mistral/mistral_large5/nvidia/*`, `vllm/utils/sm120_mqa_logits.py`, `vllm/v1/kv_cache_interface.py`, `vllm/v1/worker/gpu/model_runner.py`, `vllm/tokenizers/mistral.py` |
| Basalt NVFP4 / Screened LM Head / HC | `csrc/quantization/fp4/nvfp4_basalt_sm120.cu`, `csrc/quantization/bf16_screened_lm_head.cu`, `csrc/qwen4_exp/hc_up_gate_mix_sm120.cu`, `csrc/core/pdl.cuh`, `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py` |
| Glimmer 1.5 & Qwen4 + DFlash 2 | `vllm/model_executor/models/muse_glimmer.py`, `vllm/models/qwen4_exp/nvidia/*`, `vllm/v1/attention/ops/multi_turboquant_kv.py` |
| DirectStorage / IoRing PLE | `csrc/ple_direct_win.cpp`, `vllm/models/qwen4_exp/nvidia/{ple_direct_storage,ngram_embedding}.py` |
| 100GbE Network KV & Tiering | `csrc/fs_io.cpp`, `csrc/net_kv_win.cpp`, `vllm/v1/kv_offload/tiering/{kv_codec.py,netkv/manager.py}`, `vllm/v1/kv_offload/cpu/policies/sensitivity.py`, `win-sm120/truenas-kv-server/` |

## Runtime Knobs

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_WIN_NATIVE_SM120` | `1` (build) | Enable native SM120a CUTLASS & custom CUDA kernels on Windows. |
| `VLLM_WIN_BASALT_NVFP4` | `1` | `0` falls back to stock W4A4 CUTLASS NVFP4 paths for A/B checks. |
| `VLLM_WIN_MTP_SCREENED_LM_HEAD` | `1` | Bit-exact INT8-screened BF16 `greedy_argmax` for MTP drafting (`0` to disable). |
| `VLLM_MISTRAL_ROUTED_MOE_OVERLAP` | `1` (SM120) | Overlap routed MXFP4 MoE on a side CUDA stream with mixer + shared expert. |
| `VLLM_SM120_MOE_GROUPED` | `1` | Expert-deduplicated grouped MXFP4 MoE for `2 <= M <= 64` (`0` for ungrouped). |
| `VLLM_SM120_CUDA_SPARSE_MQA` | `0` | Optional native SM120a CUDA `fp8_ds_mla` SparseMQA decode kernel (Triton default). |
| `VLLM_SM120_BF16_C12` | `1` | Lossless `bf16_c12_g256` weight compression & dual GEMVs (`0` to disable). |
| `VLLM_SM120_DRAFT_LM_HEAD` | `had1bit` | Sparse draft LM head mode (`had1bit`, `mxfp4`, `int6`, or `int8`). |
| `VLLM_SM120_TRIVIAL_SHORT_INDEXER` | `1` | Bypass DSA indexer gather/logits/top-k when `max_seqlen_k <= topk_tokens`. |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `64` | DSA sparse indexer prefill logits chunk budget in MiB. |
| `VLLM_SM120_CUDA_INDEXER` | `0` | Optional scalar CUDA `H=4` indexer (Triton FP8 Tensor Core `tl.dot` is faster). |
| `VLLM_PLE_IO_BACKEND` | — | `direct_gpu` (`dstorage_gpu` on WDDM, zero-copy `ioring_mt` on MCDM) or `auto`. |
| `VLLM_PLE_DIRECT_SLAB_DIR(S)` | — | Slab dir or `;`-separated list for `striped` / `mirrored`. |
| `VLLM_PLE_IO_THREADS_PER_DRIVE` | — | IoRing workers per NVMe drive (up to 8). |
| `VLLM_PLE_HOT_CACHE_MB` | — | `VirtualLock`'d CLOCK hot-row cache size in MiB. |
| `VLLM_PLE_HEDGE_US` / `VLLM_PLE_HEDGE_MAX_BATCH` | — / `64` | Mirrored straggler hedge; above cap uses 50/50 load balance. |
| `VLLM_PLE_ASYNC_PREFETCH` | — | `1` overlaps PLE reads behind Layers 0–1. |
| `VLLM_KV_TIER_SINK_TOKENS` / `_TAIL_TOKENS` / `_HOT_REUSE` | `1024` / `2048` / `2` | Sensitivity eviction bands. |
