# Hand-off — NemoChonk-Nano-95B on Modded RTX 4080 Super 32 GB (SM89, MCDM) + Dual NVMe Expert Streaming

_Snapshot: 2026-12-19. Complete setup guide for another AI assistant (e.g., Gemini) or human to build, convert, verify, and serve `NemoChonk-Nano-95B-A7B-Preview` on Windows 11 x64._

## Target Hardware Profile

| Component | Spec | Notes |
|---|---|---|
| **GPU** | Modded **NVIDIA RTX 4080 Super 32 GB** | **SM89** (Ada Lovelace), **MCDM** compute-only mode |
| **System RAM** | **96 GB DDR4-3300 MT/s** | **32 GB** for model (28 GiB Tier 1 cache + staging/Python), **32 GB** for KV cache offload, ~32 GB for Windows/OS |
| **NVMe SSD 0** | **Crucial P5 Plus 2 TB** (internal Gen4 TLC+DRAM) | ~6.6 GB/s seq read — **INCLUDE** |
| **NVMe SSD 1** | **Seagate FireCuda 520 2 TB** (internal Gen4 TLC+DRAM) | ~5.0 GB/s seq read — **INCLUDE** |
| **SSD 2 (excluded)** | Solidigm P41 Plus 2 TB (external USB enclosure) | **EXCLUDE** — USB bridge latency + DRAM-less QLC tail spikes hurt performance |

## Model Memory Map (`NemoChonk-Nano-95B-A7B-Preview`)

| Region | Size | Where It Lives |
|---|---:|---|
| Non-routed text trunk (MXFP8 + BF16 embed/head) | **8.20 GiB** | VRAM (always resident) |
| Vision encoder (optional) | **3.11 GiB** | VRAM (drop with `--language-model-only` / `TEXT_ONLY = True`) |
| Tier 0 Hot Routed Expert Pool (MXFP4) | **12.00 GiB** *(14.00 GiB text-only)* | VRAM (`~3,855–4,500` hot experts; zero-copy `as_strided` views) |
| Active GPU KV cache + activations | **~8–10 GiB** | VRAM |
| **Tier 1 Warm Routed Expert Cache (exclusive)** | **28.00 GiB** | Host RAM (fully-associative `VirtualLock`'d + `cudaHostRegister`'d global CLOCK cache, `~8,960` experts, 0 conflict misses) |
| Staging + Python/engine overhead | **~4.00 GiB** | Host RAM (inside the 32 GB model RAM budget) |
| **CPU KV Cache Offload (`OffloadingConnector`)** | **32.00 GiB** | Host RAM (`eviction_policy: "sensitivity"`) |
| **Tier 2 Read-Only Mirrored Expert Slab** | **44.625 GiB / drive** | Both internal SSDs (`14,336` experts × `3,342,336` B = exact `816 × 4096` sectors, **0 B padding waste**, read-only) |

> After warmup, **Tier 0 + Tier 1 hold ~90–94% of all 14,336 routed experts** strictly exclusively in VRAM + RAM. Cold misses read from **both** internal NVMe SSDs in parallel with **zero SSD writes**.

---

## Repositories

- **Full Engine Source (use this to build the wheel):** `https://github.com/AikoKiss/vllm-win-sm120-engine` (`main`)
- **Companion Scripts, Benchmarks & Docs:** `https://github.com/AikoKiss/vllm-win-sm120` (`main`)

---

## Step 1 — Prerequisites

Install on Windows 11 x64:
1. **Visual Studio 2022 BuildTools** (x64 C++ workload / `vcvarsall.bat x64`).
2. **CUDA Toolkit 13.4** (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4`).
3. **Python 3.13** + **`uv`** (`pip install uv`).
4. **Microsoft DirectStorage 1.4.0 SDK:** Download NuGet `Microsoft.Direct3D.DirectStorage` (1.4.0), extract into `<WORK>\directstorage\` so `<WORK>\directstorage\native\include\dstorage.h` and `<WORK>\directstorage\native\bin\x64\dstorage*.dll` exist.
5. **`protoc` 37.0 win64:** Place `protoc.exe` at `<WORK>\tools\bin\protoc.exe`.
6. **CUDA header shim:** Copy `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\include\cuda.h` to `<WORK>\cuda-shim\cuda.h` and apply `win-sm120\cuda-shim-cuda.h.patch` (`CUtensorMap` `alignas(128)` → `alignas(64)` for MSVC).
7. **Rust toolchain** (optional, only if building the Rust frontend).

---

## Step 2 — Clone & Build Fast SM89-Only Wheel

Choose a short working directory (e.g. `C:\vw`) to stay well under Windows `MAX_PATH`:

```powershell
mkdir C:\vw; cd C:\vw
git clone https://github.com/AikoKiss/vllm-win-sm120-engine.git vllm-source
uv venv --python 3.13 .\.venv

# Fast SM89-only build (skips SM120 CUTLASS targets for much faster compilation!)
$env:WORK = "C:\vw"
$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:VLLM_WIN_NATIVE_SM120 = "0"
.\vllm-source\win-sm120\build_vllm_sm89_sm120.bat

# Install wheel into .venv
uv pip install --python .\.venv\Scripts\python.exe --reinstall --no-deps .\dist\vllm-0.34.0-cp313-cp313-win_amd64.whl

# Verify native extensions load cleanly
.\.venv\Scripts\python.exe -c "import torch, vllm._expert_direct_C as ec; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), ec.__file__)"
```

_(To build a dual-arch wheel for both SM89 and SM120a GPUs, omit `$env:TORCH_CUDA_ARCH_LIST="8.9"` and `$env:VLLM_WIN_NATIVE_SM120="0"`.)_

---

## Step 3 — One-Time Read-Only Dual-NVMe Slab Conversion

Run once before serving. Uses **`< 2 GiB` peak RAM**, writes `ml5_experts_slab.bin` (`44.625 GiB`, read-only attribute set) + `ml5_experts_slab.json` to **both** internal NVMe drives (`E:` = Crucial P5 Plus, `F:` = Seagate FireCuda 520 — adjust drive letters to match the machine):

```powershell
.\.venv\Scripts\python.exe -m vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage `
  --model-dir "D:\Models\NemoChonk-Nano-95B-A7B-Preview" `
  --out-dirs "E:\ml5_experts;F:\ml5_experts" `
  --layout mirrored --verify
```

**Expected output:** `rec=3342336 B stride=3342336 B (816.0 sectors, pad=0 B)` and `Verified 8 random experts across all 2 drive(s): 100% BIT-EXACT!`.

---

## Step 4 — Verify & Benchmark on His Rig

Edit `MODEL_DIR`, `MIRROR_C`/`MIRROR_D`, `STRIPE_C`/`STRIPE_D` in `.\vllm-source\win-sm120\tests\test_expert_direct_streaming.py` to point at his P5 Plus and FireCuda 520 drives, then run:

```powershell
.\.venv\Scripts\python.exe .\vllm-source\win-sm120\tests\test_expert_direct_streaming.py
```

This verifies:
- `100%` bit-exact slab conversion & read-only access
- `0.00000000` max diff on Decode `M=1, 4` and Prefill dequant `G=8` + `torch._grouped_mm` `M=128`
- Exclusive Tier 0 ↔ Tier 1 spill (`ram_locked=True, ram_cuda_reg=True`) → Tier 1 promotion (`+0 B` SSD I/O)
- Dual-SSD `ioring_mt` vs `dstorage_mem` benchmark and auto-selected MCDM winner

### Reference Benchmarks (Dual Gen5 `C:\+D:\`, `cuda:0` MCDM, real NemoChonk experts)

| Backend & Layout | `K=1` (3.2 MiB) p50 / p99 | `K=2` (6.4 MiB) p50 / p99 | `K=4` (12.8 MiB) p50 / p99 | `K=10` (31.9 MiB) p50 / p99 | `K=32` (102 MiB) GiB/s | `K=64` (204 MiB) GiB/s |
|---|---:|---:|---:|---:|---:|---:|
| **1-SSD `ioring_mt`** | `457.4 / 616.0 µs` | `739.3 / 827.5 µs` | `1,322.6 / 1,462.1 µs` | `3,206.1 / 4,364.0 µs` | `8.94 GiB/s` | `9.14 GiB/s` |
| **2-SSD Mirrored `dstorage_mem`** | `1,274.5 / 1,716.3 µs` | `1,014.7 / 1,140.9 µs` | `1,785.1 / 2,071.5 µs` | `4,252.6 / 4,482.8 µs` | `7.19 GiB/s` | `7.04 GiB/s` |
| **2-SSD Mirrored `ioring_mt` ★** | **`423.1 / 477.7 µs`** | **`689.8 / 748.9 µs`** | **`1,275.2 / 1,332.3 µs`** | **`2,989.3 / 3,300.5 µs`** | **`10.38 GiB/s`** | **`9.97 GiB/s`** |

- **`cuda:0` MCDM winner:** **`ioring_mt` mirrored split+EFT** (`1,344.3 µs` avg across `K=1,2,4,10` vs `2,081.7 µs` for `dstorage_mem`; **`3.0×` faster** on `K=1`!).
- On his dual Gen4 drives (P5 Plus ~6.6 GB/s + FireCuda 520 ~5.0 GB/s), expect **~9–11 GB/s** aggregate streaming and proportional **~57% / 43%** auto-calibrated chunk splitting across both SSDs.

---

## Step 5 — Configure & Launch Server

Edit the 3 paths at the top of `.\vllm-source\win-sm120\serve\serve_nemochonk_4080s_32gb.py`:

```python
MODEL_DIR = r"D:\Models\NemoChonk-Nano-95B-A7B-Preview"
P5_PLUS_SLAB_DIR = r"E:\ml5_experts"   # Crucial P5 Plus 2 TB (internal NVMe)
FIRECUDA_SLAB_DIR = r"F:\ml5_experts"  # Seagate FireCuda 520 2 TB (internal NVMe)
TEXT_ONLY = False  # Set True to reclaim 3.1 GiB VRAM -> 14 GiB Tier 0 (~94% total cached!)
```

Launch:

```powershell
.\.venv\Scripts\python.exe .\vllm-source\win-sm120\serve\serve_nemochonk_4080s_32gb.py
```

### Key Runtime Knobs

| Env Var | Default in script | Purpose |
|---|---|---|
| `VLLM_ML5_EXPERT_SLAB_DIRS` | `E:\ml5_experts;F:\ml5_experts` | Enables read-only streaming mode (skips loading 44.6 GiB experts into VRAM) |
| `VLLM_ML5_EXPERT_IO_BACKEND` | `direct_gpu` | Probes `dstorage_gpu` (WDDM), auto-falls back cleanly to `ioring_mt` on MCDM |
| `VLLM_ML5_EXPERT_MCDM_FALLBACK` | `ioring_mt` | MCDM winner (`ioring_mt` or `dstorage_mem`) |
| `VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE` | `6` | Per-drive IoRing v3 worker queues (12 parallel NVMe queues across 2 SSDs) |
| `VLLM_ML5_EXPERT_GPU_CACHE_MB` | `12288` (`14336` text-only) | Tier 0 VRAM hot expert pool |
| `VLLM_ML5_EXPERT_RAM_CACHE_MB` | `28672` | Tier 1 fully-associative `VirtualLock`'d RAM cache (inside 32 GB model RAM) |
| `VLLM_ML5_EXPERT_DRIVE_WEIGHTS` | `auto` | Auto-calibrates P5 Plus vs FireCuda 520 (+ live EWMA); or override e.g. `66,50` |
| `VLLM_ML5_EXPERT_SPLIT_MAX` | `6` | Max cold experts/batch to sub-split proportionally across both SSDs |
| `VLLM_ML5_EXPERT_ASYNC_PREFETCH` | `1` | Overlaps expert fetches behind GDP/SparseMQA attention + shared experts |
| `VLLM_SM120_CUTLASS_MOE_PREFILL` | `0` | Disables SM120-only CUTLASS prefill; SM89 uses Marlin MXFP8 + BF16 `_grouped_mm` |

---

## Gotchas & Troubleshooting

1. **MCDM `dstorage_gpu` fallback (`0x887a0002`):** Expected on MCDM compute-only GPUs — Microsoft's `dstoragecore.dll` rejects DXGI device queues on MCDM. `direct_gpu` detects this cleanly and uses zero-copy `ioring_mt`, which is **3× faster** on `K=1` cold misses anyway.
2. **Keep `cudagraph_mode: "NONE"`:** Streaming expert slots mutate dynamically each step, so CUDA graph capture must stay off.
3. **`ram_locked=False` warning:** Run PowerShell as **Administrator** (or grant `SeIncreaseWorkingSetPrivilege` / "Lock pages in memory") so Windows permits `VirtualLock` on the 28 GiB Tier 1 RAM cache.
4. **Windows `MAX_PATH` (260 chars):** Keep `WORK=C:\vw`, `VLLM_CACHE_ROOT=D:\v`, `TORCHINDUCTOR_CACHE_DIR=D:\t`, `TRITON_CACHE_DIR=D:\tr` short.
5. **If `cudaHostRegister` fails on 28 GiB:** The C++ engine gracefully falls back to staging through the pinned `host_pinned_ptr` buffer without crashing. Lower `VLLM_ML5_EXPERT_RAM_CACHE_MB` (e.g. `24576`) if Windows/MCDM caps total pinned memory below `28 GiB + 32 GiB KV`.
6. **If `torch._grouped_mm` throws on SM89:** Check PyTorch version in `.venv` supports BF16 `_grouped_mm` on `sm_89`. (The engine's SM89 CUDA kernels — `mxfp4_w4a16_moe_clamped_relu2_sm120` with branchless `__byte_perm` E2M1 decode, `mxfp4_dequant_experts_sm120`, `gdp_decode_sm120`, `rmsnorm_gated_silu_sm120`, `bf16_w16a16_gemv_sm120`, `sparse_mqa_fp8_decode_sm120` — all compile cleanly for `sm_89`.)
7. **Full SM89 `vllm serve` verification note:** This patch was compiled cleanly for `sm_89` (`nvcc -gencode arch=compute_89,code=sm_89`) and verified end-to-end on `cuda:0` MCDM + `cuda:1` WDDM dual-NVMe on an RTX PRO 6000 / RTX 5080 workstation; report back if you hit any SM89-only runtime edge case on the physical modded 4080 Super 32 GB.
