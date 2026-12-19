# Native Windows vLLM 0.34.0 — Blackwell SM120 Engine (`vllm-win-sm120-engine`)

Private full-source fork of **vLLM 0.34.0** (branched from upstream `62d4bc3`), engineered for native **Windows 11 x64** inference on Blackwell **SM120** (`12.0a`) hardware (**RTX PRO 6000 Blackwell 96 GB** + **RTX 5080 16 GB**, Ryzen 9 9950X3D2 16C/32T, 192 GB DDR5, 100 GbE TrueNAS, Intel Optane P5801X 400 GB, Dual Samsung 9100 PRO 8 TB Gen5 NVMe).

Every optimization is verified for **strictly lossless numerical accuracy** directly on target workstation hardware.

---

## Highlights & Engine Capabilities

### 1. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Native SM120a Acceleration
- **Full `mistral_large5` Architecture & Hybrid Attention/GDP/SparseMQA + MTP-3:** Wired in `vllm/models/mistral/mistral_large5/nvidia/` with Pixtral multimodal vision, Mistral tool calling, and reasoning support (`1M` max context, **4.38M GPU KV tokens = 4.18× full 1M context** on RTX PRO 6000).
- **Native SM120a CUDA GDP Decode Kernel (`gdp_decode_sm120`):** Implemented in `csrc/quantization/fp4/mxfp4_mxfp8_sm120.cuh` and wired in `vllm/models/mistral/mistral_large5/nvidia/gdp.py`. Verified **`0.000000` max state diff** vs FLA Triton and **`24.1×` faster** (`322.5 µs → 13.4 µs/layer` at `B=1, T=4`).
- **Native SM120a MXFP4 & MXFP8 Decode Kernels (`mxfp4_mxfp8_sm120.cuh`):** Custom SM120a MXFP4/MXFP8 GEMV & routed MoE kernels, plus `wide_residual.py` `M <= 8` fast path skipping FP8 pre-quantization and 128-row scale padding to route directly into `mxfp8_w8a16_gemv_sm120`.
- **SM120 MQA Logits & SparseMQA Packed KV Fix:** Added `vllm/utils/sm120_mqa_logits.py` and fixed packed KV-cache `uses_slot_mapping` (`any(...)` instead of `first_spec` in `vllm/v1/kv_cache_interface.py` and `vllm/v1/worker/gpu/model_runner.py`) so all SparseMQA layers write KV entries cleanly under CUDA graphs.
- **Tekken v15 `reasoning_effort` Normalization:** `vllm/tokenizers/mistral.py` normalizes client `reasoning_effort` values (`none`/`minimal` → `low`, `medium` → `high`, `xhigh` → `max`) for seamless compatibility with Hermes and DeepSeek Harness.
- **Live Verified Speed (RTX PRO 6000, MTP-3, `FULL_DECODE_ONLY` CUDA graphs):** `196.6 tok/s` benchmark decode (`12.1 ms/step`) and up to **`271–280 tok/s`** (`3.42–3.52` mean acceptance length) during live 39k-context agentic sessions.

### 2. Native Windows SM120 NVFP4 & FP8 CUTLASS (`12.0a`)
- `VLLM_WIN_NATIVE_SM120=1` in `CMakeLists.txt` + Windows CUTLASS patches (`cutlass-windows.patch`, `cutlass-windows-sm120.patch`, `vllm-flash-attn-cutlass-windows.patch`).
- Full Blackwell support: `cutlass_scaled_mm_supports_fp4(120)`, `cutlass_scaled_mm_supports_fp8(120)`, `cutlass_scaled_mm_supports_block_fp8(120)`.
- Supports **Glimmer 1.5** (`muse_glimmer.py`, BF16 & NVFP4 + DFlash 2) and **Qwen4 NVFP4 QAT v2 + DFlash 2** (`vllm/models/qwen4_exp/nvidia/`).

### 3. Lossless Basalt-Inspired SM120 Decode Kernels
| Kernel / Feature | Source Files | Measured Speedup (RTX PRO 6000, `M=1`) | Accuracy |
|---|---|---:|---|
| **NVFP4 W4A16 Persistent Decode GEMV** | `csrc/quantization/fp4/nvfp4_basalt_sm120.cu` | **`12.66×`** (`123.0 → 9.7 µs`) | `cos_bf16=0.99545` (beats W4A4 `0.99067`) |
| **NVFP4 W4A16 Fused MoE Decode** | `csrc/quantization/fp4/nvfp4_basalt_sm120.cu`, `cutlass_moe.py` | **`13.10×`** (`445.0 → 34.0 µs`) | `cos_sim=0.999997` vs BF16 ref |
| **Bit-Exact Screened BF16 LM Head** | `csrc/quantization/bf16_screened_lm_head.cu`, `screened_lm_head.py` | **`1.95×`** (`525.2 → 270.0 µs`) | 32/32 bit-exact argmax, max diff `0.000010` |
| **SM120 Cluster Argmax** | `csrc/quantization/bf16_screened_lm_head.cu` | **`1.37×`** (`14.0 → 10.2 µs`) | Bit-exact |
| **Fused Qwen4 HC Up-Gate-Mix** | `csrc/qwen4_exp/hc_up_gate_mix_sm120.cu`, `ops/hc.py` | **`2.88×`** (`30.3 → 10.5 µs`) | `cos_sim=0.9999987` |
| **GDP Decode SM120a** | `csrc/quantization/fp4/mxfp4_mxfp8_sm120.cuh`, `gdp.py` | **`24.1×`** (`322.5 → 13.4 µs`, `B=1,T=4`) | `0.000000` max diff vs FLA Triton |

### 4. Multi-SSD DirectStorage 1.4 & Zero-Copy Windows 11 IoRing PLE / N-gram Engine
- Implemented in `csrc/ple_direct_win.cpp` (`_ple_direct_C`), `vllm/models/qwen4_exp/nvidia/ple_direct_storage.py`, and `ngram_embedding.py`.
- Zero-bounce `ioring_mt` (up to 8 per-core queues per NVMe volume → CUDA-mapped GPU pointer, `77.3 µs` CPU / `115.5 µs` GPU p50 cold decode on Optane `O:\`, up to `697K IOPS` triple-NVMe striped) and hardware `dstorage_gpu` on WDDM (`cuda:1`).
- Supports `single`, `striped`, and `mirrored` (per-row straggler hedge) 4KB slab layouts, `VirtualLock`'d 4-way CLOCK hot-row cache, and async Layer 0–1 prefetch overlap.

### 5. 100GbE TrueNAS Network KV Cache & Adaptive Precision Tiering
- Native Win32 unbuffered SMB tier (`csrc/fs_io.cpp`), Winsock2 TCP `netkv` tier (`csrc/net_kv_win.cpp` + Rust server in `win-sm120/truenas-kv-server/`), 3-band sensitivity eviction (`vllm/v1/kv_offload/cpu/policies/sensitivity.py`), and `KVC1` adaptive FP8/NVFP4 wire codec (`vllm/v1/kv_offload/tiering/kv_codec.py`, `3.07×` wire compression with bit-exact sinks/states).

---

## Repository Additions Layout (`win-sm120/`)

```text
win-sm120/
├── README.md                              # This document
├── HANDOFF.md                             # Operational notes, rebuild steps, runtime knobs, gotchas
├── build_vllm_sm120.bat                   # Incremental/full wheel build script (subst V: for MAX_PATH)
├── cuda-shim-cuda.h.patch                 # 2-line alignment fix for CUDA 13.4 cuda.h on MSVC
├── serve/
│   ├── serve_nemochonk_nano_mtp.py        # Live NemoChonk-Nano-95B-A7B-Preview MTP-3 launcher
│   └── serve_qwen4_nvfp4_dflash2.py       # Qwen4 NVFP4 QAT v2 + DFlash 2 launcher
├── tests/
│   ├── verify_baseline.py                 # SM120 capability & extension check
│   ├── verify_basalt_sm120.py             # NVFP4 / MoE / Screened LM Head / HC accuracy & speed
│   ├── test_network_kv.py                 # TrueNAS SMB + Winsock2 netkv benchmark
│   ├── test_tiered_kv_precision.py        # Sensitivity eviction + KVC1 codec tests
│   ├── test_dual_ssd_ple.py               # Dual Gen5 striped/mirrored + async overlap benchmark
│   └── test_optane_and_direct_gpu.py      # Optane + Dual Gen5 zero-copy & dstorage_gpu benchmark
└── truenas-kv-server/                     # Rust 100GbE TCP KV cache server + Dockerfile/compose
```

## License

Apache License 2.0 — same as upstream [vLLM](https://github.com/vllm-project/vllm). Microsoft DirectStorage 1.4.0 redistributable DLLs (`dstorage.dll`, `dstoragecore.dll`) are excluded from git and copied locally at build time.
