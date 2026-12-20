# Native Windows vLLM 0.34.0 Engine — Blackwell SM120a & Modded SM89

A custom full-source native **Windows 11 x64** build of **vLLM 0.34.0** (branched from upstream `vllm-project/vllm@62d4bc3`) engineered for Blackwell SM120a (**RTX PRO 6000 Blackwell 96 GB** + **RTX 5080 16 GB**, Ryzen 9 9950X3D2 16C/32T, 192 GB DDR5, 100 GbE Mellanox ConnectX-4 to TrueNAS, Intel Optane P5801X 400 GB, Dual Samsung 9100 PRO 8 TB Gen5 NVMe) and modded **RTX 4080 Super 32 GB (SM89, MCDM)** workstations.

Every optimization is designed around **strictly lossless numerical accuracy** (or bit-exact greedy / lossless target verification for speculative decoding) and verified directly on the target hardware.

---

## Target Hardware & Build Environment

| Component | Details |
|---|---|
| **Primary GPUs** | `cuda:0` NVIDIA RTX PRO 6000 Blackwell (SM 12.0, 188 SMs, 96 GB, MCDM compute-only) + `cuda:1` NVIDIA RTX 5080 (SM 12.0, 16 GB, WDDM) |
| **Secondary Target** | Modded RTX 4080 Super 32 GB (SM 8.9, MCDM) + 96 GB DDR4 + dual internal Gen4 TLC+DRAM NVMe SSDs |
| **CPU / RAM** | AMD Ryzen 9 9950X3D2 (16C/32T) / 192 GB DDR5 |
| **NVMe Storage** | `O:\` Intel Optane P5801X 400 GB (3D XPoint, 4KB NTFS) + `C:\` & `D:\` Dual Samsung SSD 9100 PRO 8 TB (Gen5 NVMe, 4KB NTFS) |
| **Network Storage** | 100 GbE Mellanox ConnectX-4 → TrueNAS (`Z:\` / `\\TRUENAS\Vaults`) |
| **Toolchain** | Python 3.13, MSVC VS 2022 BuildTools, CUDA 13.4 (`TORCH_CUDA_ARCH_LIST=12.0a` / `8.9;12.0a`), DirectStorage 1.4.0, Windows 11 IoRing v3, Rust |

---

## Project Layout

```text
vllm-win-sm120-engine/
├── build-034-win.bat                      # Root Windows build driver
├── cutlass-windows.patch                  # Base CUTLASS Windows build fixes
├── cutlass-windows-sm120.patch            # CUTLASS SM120a Windows compilation patch
├── vllm-flash-attn-cutlass-windows.patch  # FlashAttention CUTLASS Windows patch
├── csrc/                                  # Custom CUDA / C++ extensions (NVFP4/MXFP4/MXFP8, PLE, Expert Direct, NetKV, FS IO)
├── vllm/                                  # Patched vLLM 0.34.0 runtime, kernels, model runners, KV offloading
├── rust/                                  # Rust runtime crates (vllm-cuda-rt, vllm-rust-driver)
└── win-sm120/
    ├── HANDOFF.md                         # Current SM120 state, rebuild steps, knobs, gotchas
    ├── HANDOFF_4080S_32GB.md              # Turnkey guide for modded RTX 4080 Super 32 GB (MCDM)
    ├── README.md                          # Detailed win-sm120 notes
    ├── build_vllm_sm120.bat               # SM120a wheel build script (uses subst V: for MAX_PATH)
    ├── build_vllm_sm89_sm120.bat          # Dual-arch SM89 + SM120a portable wheel build script
    ├── cuda-shim-cuda.h.patch             # 2-line alignment fix for CUDA 13.4 cuda.h on MSVC
    ├── rust-serve/                        # Rust serving workspace (Cargo.toml, crates/)
    ├── truenas-kv-server/                 # Rust 100GbE TCP KV cache server (Windows + Docker/Linux)
    ├── serve/
    │   ├── serve_nemochonk_nano_mtp.py    # RTX PRO 6000 SM120 MTP serving launcher
    │   ├── serve_nemochonk_nano_rust.ps1  # Rust 2-frame CUDA graph serving launcher
    │   ├── serve_nemochonk_4080s_32gb.py  # 4080S 32 GB dual-NVMe expert streaming launcher
    │   └── serve_qwen4_nvfp4_dflash2.py   # Qwen4 NVFP4 + DFlash 2 launcher
    └── tests/
        ├── verify_baseline.py             # Baseline SM120 capability checks
        ├── verify_basalt_sm120.py         # NVFP4 / MoE / Screened LM Head / HC accuracy & speed
        ├── verify_nemochonk_sm120_opt.py  # NemoChonk-Nano SM120 optimization verification
        ├── test_network_kv.py             # TrueNAS SMB Win32 unbuffered + Winsock2 netkv benchmark
        ├── test_tiered_kv_precision.py    # 3-tier sensitivity eviction + KVC1 FP8/NVFP4 codec tests
        ├── test_dual_ssd_ple.py           # Dual Gen5 Striped/Mirrored + Hot Cache + Async Overlap
        ├── test_optane_and_direct_gpu.py  # All-drives (O:\ + C:\ + D:\) Zero-Copy & dstorage_gpu
        └── test_expert_direct_streaming.py# Dual-NVMe read-only expert streaming benchmark
```

---

## What Was Built

### 1. Native Windows SM120a NVFP4 / MXFP4 / MXFP8 & CUTLASS Support
- Enabled `VLLM_WIN_NATIVE_SM120=1` in [CMakeLists.txt](CMakeLists.txt) with [cutlass-windows-sm120.patch](cutlass-windows-sm120.patch) and [vllm-flash-attn-cutlass-windows.patch](vllm-flash-attn-cutlass-windows.patch).
- Decoupled `BASALT_MXFP4_ARCHS` (`8.9;9.0;10.0a;12.0a;12.0f`) and added runtime PDL checks in `csrc/core/pdl.cuh`.
- Bundled Microsoft DirectStorage 1.4.0 redistributable DLLs (`dstorage.dll`, `dstoragecore.dll`) inside the wheel and solved Windows `MAX_PATH` during assembly via `subst V:`.
- Windows anti-spill tuning and ~2.2× faster boot via exhaustive JIT warmup (0 post-startup `jit_monitor` warnings).

### 2. Lossless `jesdga95/basalt`-Inspired SM120 Decode Kernels
Custom Blackwell SM120 CUDA & PDL Triton kernels focused on low-batch decode latency:

| Kernel / Feature | Measured Speedup (RTX PRO 6000, `M=1`) | Quality Verification |
|---|---:|---|
| **NVFP4 W4A16 Persistent Decode GEMV** | **`12.66×`** (`123.0 → 9.7 µs`, `2048×4096`) | Higher fidelity than W4A4 (`cos_bf16=0.99545` vs `0.99067`) |
| **NVFP4 W4A16 Fused MoE Decode** | **`13.10×`** (`445.0 → 34.0 µs`, `E=32, topk=8`) | `cos_sim = 0.999997` vs BF16 ref (vs `0.98563` W4A4) |
| **Bit-Exact Screened BF16 LM Head** | **`1.95×`** (`525.2 → 270.0 µs`, `248K×2048`) | **32/32 bit-exact argmax**, max diff `0.000010` |
| **SM120 Cluster Argmax** | **`1.37×`** (`14.0 → 10.2 µs`) | Bit-exact |
| **Fused Qwen4 HC Up-Gate-Mix** | **`2.88×`** (`30.3 → 10.5 µs`, `H=2560, R=320`) | `cos_sim = 0.9999987` |

### 3. NemoChonk-Nano-95B / Mistral 5 Nano SM120 Prefill & Decode Overhaul
Full SM120a optimization stack for GDP / MXFP4-MXFP8 MoE models (`NemoChonk-Nano-95B-A7B-Preview`, MTP `d=2`):

- **Prefill Overhaul + CUTLASS MoE Pingpong Tuning:**
  - Vectorized `mxfp8_quantize_swizzled_sm120` & `mxfp8_moe_quant_swizzled_sm120`, bit-exact fused `clamped_relu2_mxfp8_quantize_swizzled_sm120`, deterministic zero-atomic `moe_count_sort_meta_sm120`, race-free fused `gdp_conv1d_prep_prefill_sm120`, coalesced `SparseMQA` FP8 Triton prefill, and CUTLASS SM120a grouped MoE Pingpong schedule tuning.
  - **Uncached 30K prefill TTFT:** `4.28 s` (`7,055 tok/s`) → **`2.43–2.45 s` (`12,241–12,323 tok/s`)**
  - **Uncached 38.4K needle TTFT:** `7.62 s` (`5,087 tok/s`) → **`3.16 s` (`12,128 tok/s`)**
- **Lossless Decode & Sparse Probabilistic MTP (`d=2`):**
  - INT8-g32 Cauchy-Schwarz screened LM head with exact sparse `min_p` filtering & zero-sync GPU overflow fallback, single-pass MXFP4 / INT6 draft LM head, exact INT6-g64 greedy verification with native `grammar_bitmask`, Sun et al. Block Verification, MTP MoE side-stream overlap, Triton Tensor Core SparseMQA, GPU short-context early-exit in DSA indexer, fused `mxfp4_moe_f32_to_act` + RMSNorm, MXFP8 W8A16 dual-acc GEMV, and zero-copy GDP gate.
  - **Greedy decode (RTX PRO 6000, MTP `d=2`):** `205.5` → **`267.9–272.9 tok/s`** (`9.76` → **`7.49 ms/step`**)
  - **Default sampling (`T=1.0, top_p=1.0, min_p=0.005`):** `189.7` → **`260.6–267.4 tok/s`** (`9.80` → **`7.55 ms/step`**)

### 4. In-Process Rust 2-Frame CUDA Graph Driver & Batched Transport
- **`vllm-cuda-rt` (`transport.rs`):** Hyperflare-style `cuMemcpyBatchAsync_v2` (with Green-Context guard & fallback), direct `cuGraphLaunch` / `launch_graph_sequence`, `ParkMode::Spin` event waiter, `InputStagingRing`, and lock-free `ReadbackRing`.
- **`vllm-rust-driver` (`vllm_rust_driver.pyd`):** PyO3 0.24 extension using dtype-agnostic `PyBUF_CONTIG_RO` buffer ingestion and GIL release around CUDA calls (kill switch: `VLLM_WIN_RUST_GRAPH_DRIVER=0`).
- Verified on RTX 5080: host + transport step **`172.3` → `98.3 µs/step` (`1.75×` faster)**.

### 5. 100GbE TrueNAS Network KV Cache & 3-Tier Adaptive Precision Tiering
- **Native Win32 Unbuffered SMB Tier (`type: "fs"`):** `csrc/fs_io.cpp` (`fs_io_C.pyd`) with `CreateFileW(FILE_FLAG_NO_BUFFERING)` + `MoveFileExW` (`2.17 GB/s` read, `0.71 GB/s` write on `Z:\`).
- **Winsock2 TCP KV Tier (`type: "netkv"`):** `csrc/net_kv_win.cpp` (`_net_kv_C.pyd`) + Rust [truenas-kv-server](win-sm120/truenas-kv-server/) (64-key batch lookup in **`83 µs`**).
- **3-Band Sensitivity Eviction (`eviction_policy: "sensitivity"`):** Evicts cold bulk middle tokens first while keeping attention sinks and hot prefixes pinned.
- **Native C++ `KVC1` Adaptive FP8/NVFP4 Codec (`codec: "adaptive_fp8_nvfp4"`):** Keeps sinks & hybrid GDN/Mamba/PLE states bit-exact `RAW`, compresses cold bulk attention chunks **`3.07×`** (`cos_sim = 0.9955`, `3.20 GB/s` read).

### 6. Multi-SSD DirectStorage 1.4 & Zero-Copy Windows 11 IoRing PLE / N-gram Engine
Built in `csrc/ple_direct_win.cpp` (`_ple_direct_C.pyd`):
- **Multi-Threaded Per-Drive `ioring_mt`:** Up to `8` persistent per-core worker threads per SSD (16 queues dual Gen5, 24 queues triple NVMe), zero-bounce DMA into `cudaHostAllocMapped` staging buffers exposed directly to GPU.
- **Native Hardware DirectStorage 1.4 GPU (`dstorage_gpu`, WDDM):** Per-drive `IDStorageQueue(Device=d3d_device)` → D3D12 `DEFAULT`-heap VRAM via shared `ID3D12Fence` → `cudaWaitExternalSemaphoresAsync` (auto-selects zero-copy `ioring_mt` on MCDM GPUs).
- **Layouts:** `single`, `striped`, and `mirrored` (per-row timed straggler hedge for decode + 50/50 load balance for prefill), plus `VirtualLock`'d 4-way CLOCK hot-row cache and async Layer 0–1 overlap (`+0.0 µs` net stall on `N=64` cold Dual Gen5).
- **Measured (RTX PRO 6000):** Optane `N=16` cold decode **`115.5 µs` GPU p50** (`79.6 µs` at 87.5% hot cache); Triple NVMe striped prefill **`696,812 IOPS` (`2.66 GB/s`)**.

### 7. SM89 (Modded RTX 4080 Super 32 GB MCDM) & Dual-NVMe Read-Only Expert Streaming
Built in `csrc/expert_direct_win.cpp` (`_expert_direct_C.pyd`) for running **NemoChonk-Nano-95B-A7B-Preview** (`44.625 GiB` routed MXFP4 experts + `8.20 GiB` MXFP8 trunk) on 32 GB VRAM + 96 GB DDR4 + dual internal Gen4 NVMe SSDs:
- **SM89 First-Class Support:** Runtime PDL check, branchless 1-cycle `__byte_perm` (`prmt.b32`) E2M1→FP16 decode, hardware E4M3 convert on `sm_89+`, decoupled `BASALT_MXFP4_ARCHS`.
- **Read-Only Multi-SSD Mirrored Scheduler:** Exact `816`-sector (`3,342,336 B`, **0 B padding**) packed `(w1 | w1_scale | w2 | w2_scale)` slabs; sub-expert proportional splits for small decode misses (`K=1..6`), greedy EFT + water-filled tail split for prefill waves, `256 KiB` IoRing v3 sub-reads with overlapped NVMe→H2D DMA pipelining (`K>=4`), and exclusive Tier 0 VRAM ↔ Tier 1 `VirtualLock`'d CLOCK RAM ↔ Tier 2 Dual-NVMe cache.
- **Measured (dual-SSD mirrored `ioring_mt`, `cuda:0` MCDM, bit-exact):** `K=1` **`423.1 µs` p50**, `K=2` **`689.8 µs` p50**, `K=10` **`2.99 ms` p50**, `K=32` **`10.38 GiB/s`**; WDDM `dstorage_gpu` `K=16` **`11.86 GiB/s`**.
- Turnkey setup guide: [win-sm120/HANDOFF_4080S_32GB.md](win-sm120/HANDOFF_4080S_32GB.md).

---

## Quick Start

### Build the Wheel
```powershell
# SM120a (RTX PRO 6000 Blackwell / RTX 5080)
.\win-sm120\build_vllm_sm120.bat

# Dual-arch SM89 + SM120a (includes modded RTX 4080 Super 32 GB)
.\win-sm120\build_vllm_sm89_sm120.bat
```

See [win-sm120/HANDOFF.md](win-sm120/HANDOFF.md) for required local dependencies (CUDA 13.4 + `cuda-shim-cuda.h.patch`, Microsoft DirectStorage 1.4.0 SDK, `protoc`, VS 2022 BuildTools, Python 3.13 venv) and environment variables.

### Verification Suite
```powershell
.\.venv\Scripts\python.exe .\win-sm120\tests\verify_basalt_sm120.py
.\.venv\Scripts\python.exe .\win-sm120\tests\verify_nemochonk_sm120_opt.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_tiered_kv_precision.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_network_kv.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_dual_ssd_ple.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_optane_and_direct_gpu.py
.\.venv\Scripts\python.exe .\win-sm120\tests\test_expert_direct_streaming.py
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE), the same license as upstream [vLLM](https://github.com/vllm-project/vllm). Microsoft DirectStorage 1.4.0 redistributable DLLs remain under Microsoft's DirectStorage license.
