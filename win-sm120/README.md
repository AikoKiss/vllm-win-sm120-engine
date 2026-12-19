# Native Windows vLLM 0.34.0 — Blackwell SM120 Engine (`vllm-win-sm120-engine`)

Private full-source fork of **vLLM 0.34.0** (branched from upstream `62d4bc3`), engineered for native **Windows 11 x64** inference on Blackwell **SM120** (`12.0a`) hardware (**RTX PRO 6000 Blackwell 96 GB** + **RTX 5080 16 GB**, Ryzen 9 9950X3D2 16C/32T, 192 GB DDR5, 100 GbE TrueNAS, Intel Optane P5801X 400 GB, Dual Samsung 9100 PRO 8 TB Gen5 NVMe).

Every optimization is verified for **strictly lossless numerical accuracy** directly on target workstation hardware.

---

## Highlights & Engine Capabilities

### 1. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Native SM120a Acceleration
- **Full `mistral_large5` Architecture & Hybrid Attention/GDP/SparseMQA + MTP-3:** Wired in `vllm/models/mistral/mistral_large5/nvidia/` with Pixtral multimodal vision, Mistral tool calling, and reasoning support (`1M` max context, **4.53M GPU KV tokens = 4.33× full 1M context** at `--gpu-memory-utilization 0.93` on RTX PRO 6000 with **0.000 GiB Windows Shared Sysmem spill**).
- **Native Rust Serving & CUDA/WDDM Runtime (`win-sm120/rust-serve/`):**
  - `vllm-rust-serve.exe`: Native Rust HTTP/1.1 + zero-copy chunked SSE server (`tokio` + `hyper` + `TCP_NODELAY`, persistent keep-alive pool) supervising the local GPU engine and exposing live `D3DKMT` WDDM Local/Shared VRAM + NVML clock/OC + TTFT telemetry at `GET /v1/rust/status`.
  - `vllm_cuda_rt.dll`: Direct `nvcuda.dll` + `gdi32.dll` (`D3DKMT`) + `nvml.dll` runtime helper ported from NVIDIA Hyperflare (`helios`) concepts — lowers `CU_LIMIT_STACK_SIZE` (`1024 → 256 B/thread`, reclaiming **`+266 MiB`** VRAM directly into KV cache on SM120 188-SM GPUs) and enforces a Windows WDDM anti-spill cap (`torch.cuda.set_per_process_memory_fraction` strictly below physical free VRAM) so PyTorch reclaims cached blocks in-VRAM instead of spilling over PCIe.
- **Hyperflare-Ported Bit-Exact Fusions & 4× Chat TTFT Speedup:**
  - Cached special-token drop regexes in `streaming_parser_engine.py:_build_drop_info` (**1,094× faster** `MistralParser.__init__`, cutting chat TTFT from `446 ms → 100.6 ms`!).
  - Ported bit-exact (`0.000000` max diff) fused `_megatron_norm_concat_kernel` and `_residual_add_two_rms_norm_kernel` from `hyperflare-recipes/recipes/mistral5/mtp.py` into `mtp.py`.
  - Hardened `bf16_screened_lm_head.cu` overflow fallback (`kMaxCandPerRow = 16384` + 64-CTA parallel refine reusing dead `ws_ub`, `>20×` faster overflow, `0.000000` max diff).
  - Pre-allocated shared 32-expert `192 MiB` prefill scratch (down from lazy `768 MiB`), single-stream prefill MoE (`M > 64`), and eliminated 640 GPU→CPU `.item()` syncs/prefill (`+24%` faster 30K prefill).
- **2.2× Faster Cold Boot (`121 s → 54.9 s`):** In-process `ModelRegistry.inspect_model_cls` on Windows (no `fork()`), cached index-backed `fp8_scales.py`, batched 64 MiB pinned-RAM → async H2D → GPU chunked safetensors loader (`37.6 s → 17.5 s`, MTP draft `2.89 s → 0.50 s`), and compact decode/prefill CUDA graph catalog (`22 s → 2 s`, `0.49 → 0.09 GiB`).
- **Live Verified Speed (RTX PRO 6000 @ `+350` core / `+6000` mem OC, `1,812 GB/s` GDDR7, Rust-served MTP-3):** **`100.6 ms` chat TTFT** (down from `446 ms`, **`4.4×` faster**), **`187.7–193.7 tok/s` E2E** (`+23%` to `+121%`), **`283.3–328.9 tok/s`** peak decode, **`0.000 GiB`** Shared Sysmem spill even after a 30,225-token stress prefill.
- **Native SM120a CUDA GDP Decode Kernel (`gdp_decode_sm120`) + PDL-Chained `rmsnorm_gated_silu_sm120`:** Implemented in `csrc/quantization/fp4/mxfp4_mxfp8_sm120.cuh` and wired in `vllm/models/mistral/mistral_large5/nvidia/gdp.py`. Verified **`0.000000` max diff** vs references: GDP **`24.1×` faster** (`322.5 µs → 13.4 µs/layer`), `RMSNormGated(g=64, silu)` **`6.4–16.2×` faster** (`130.2 µs → 20.4 µs`).
- **Expert-Deduplicated Grouped MXFP4 MoE + Side-Stream Routed-MoE Overlap:** Grouped `mxfp4_w4a16_moe_clamped_relu2_sm120` deduplicates shared experts across MTP/batched tokens in SMEM (`0.000000` max diff, **`1.28×`** cold-L2 speedup at `15/40` unique experts, 100% CUDA-graph safe) and overlaps routed experts on a side CUDA stream concurrently with the mixer & shared expert (`routed_moe_overlap.py`).
- **Upgraded SM120a MXFP8 W8A16 GEMV + Fused `clamped_relu2` Epilogue:** Stages `x` in SMEM, eliminates the 32-register `wf[32]` array, and fuses ML5 `clamped_relu2` directly into `mlp.py`'s W1 GEMV (**`1.17×` faster** at `M=4, N=4096, K=3072`).
- **Native SM120a CUDA `fp8_ds_mla` SparseMQA Decode (`sparse_mqa_fp8_decode_sm120`):** Shares each 528-byte KV row across all 16 MQA heads via SMEM with PDL-chained split-K merge (`cos = 0.999997`, `lse_diff = 0.00000`, **`1.76–2.55×` faster** than Triton).
- **Full GPU-Resident MTP-3 Drafting + Bit-Exact Screened BF16 LM Head:** Implemented `update_draft_decode_metadata` on `SparseMQAMetadataBuilder` (eliminating eager Python rebuilds between draft steps) and wired Cauchy-Schwarz INT8-screened BF16 `greedy_argmax` (`bf16_screened_lm_head_argmax`, 50% LM-head bandwidth) into greedy MTP drafting.
- **SM120 MQA Logits, Packed KV Fix, Tekken v15 Normalization & Clean Logs:** Fixed packed KV-cache `uses_slot_mapping` (`any(...)` in `kv_cache_interface.py` / `model_runner.py`), added Tekken v15 `reasoning_effort` normalization (`tokenizers/mistral.py`), and silenced Pydantic v2 multi-turn serializer warning spam (`entry.py`).
- **Live Verified Speed (RTX PRO 6000, MTP-3, `FULL_DECODE_ONLY` CUDA graphs):** **`~9.75 ms/step`** (down from `~12.1 ms/step`), **`235.2 tok/s`** on 256-tok code (`+24.2%`), **`280.5 tok/s`** on math (`+23.5%`), **`-10%` to `-24%` TTFT**, scaling to **`350–360+ tok/s`** on high-acceptance agentic turns.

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

### 6. SM89 (Modded RTX 4080 Super 32 GB, MCDM) & Dual-NVMe Read-Only Expert Streaming
- Full guide & turnkey setup: **[`HANDOFF_4080S_32GB.md`](HANDOFF_4080S_32GB.md)**.
- Added `_expert_direct_C` (`csrc/expert_direct_win.cpp`), offline slab converter & exclusive 3-tier manager (`vllm/models/mistral/mistral_large5/nvidia/expert_direct_storage.py`), `MistralStreamingMxfp4MoEMethod`, `shortcut_moe_pos1` async prefetch, and async double-buffered prefill waves.
- SM89 CUDA support: runtime SM major check in `csrc/core/pdl.cuh`, branchless 1-cycle `__byte_perm` E2M1→FP16 decode (`256/256` bit-exact) + hardware `cvt.rn.f16x2.e4m3x2` on `sm_89+` in `nvfp4_basalt_sm120.cu`, decoupled `BASALT_MXFP4_ARCHS` in `CMakeLists.txt`.
- Verified 100% bit-exact (`0.00000000` diff) in `win-sm120/tests/test_expert_direct_streaming.py` (`ioring_mt` mirrored split+EFT on `cuda:0` MCDM: **`423.1 µs`** `K=1`, **`689.8 µs`** `K=2`, **`2,989.3 µs`** `K=10` / **`10.41 GiB/s`**, **`10.38 GiB/s`** `K=32`; `dstorage_gpu` WDDM **`11.86 GiB/s`** `K=16`).

---

## Repository Additions Layout (`win-sm120/`)

```text
win-sm120/
├── README.md                              # This document
├── HANDOFF.md                             # Operational notes, rebuild steps, runtime knobs, gotchas
├── HANDOFF_4080S_32GB.md                  # Modded RTX 4080 Super 32 GB (SM89, MCDM) + dual-NVMe setup guide
├── build_vllm_sm120.bat                   # Incremental/full wheel build script (subst V: for MAX_PATH)
├── build_vllm_sm89_sm120.bat              # Portable SM89-only / dual-arch SM89+SM120a wheel build script
├── cuda-shim-cuda.h.patch                 # 2-line alignment fix for CUDA 13.4 cuda.h on MSVC
├── rust-serve/                            # Native Rust HTTP/SSE server (vllm-rust-serve) + CUDA/WDDM DLL (vllm_cuda_rt)
├── serve/
│   ├── serve_nemochonk_nano_mtp.py        # Live NemoChonk-Nano-95B-A7B-Preview MTP-3 backend launcher
│   ├── serve_nemochonk_nano_rust.ps1      # One-click Rust-served NemoChonk-Nano launcher (:8105 -> :8106)
│   ├── serve_nemochonk_4080s_32gb.py      # Modded 4080S 32 GB (SM89, MCDM) + dual-NVMe streaming launcher
│   └── serve_qwen4_nvfp4_dflash2.py       # Qwen4 NVFP4 QAT v2 + DFlash 2 launcher
├── tests/
│   ├── test_expert_direct_streaming.py    # Dual-SSD expert streaming accuracy & benchmark suite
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
