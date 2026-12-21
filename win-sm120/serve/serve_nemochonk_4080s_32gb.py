"""Turnkey NemoChonk-Nano-95B-A7B-Preview serve script for:
  - GPU:     Modded NVIDIA RTX 4080 Super 32 GB (SM89 Ada Lovelace, MCDM)
  - RAM:     96 GB DDR4-3300 MT/s
               * 32 GB budget for model  (28 GiB Tier 1 exclusive expert cache + ~4 GiB staging/Python)
               * 32 GB budget for KV     (OffloadingConnector CPU KV tier w/ sensitivity eviction)
               * 32 GB left for Windows OS / buffers
  - Storage: 2 internal Gen4 TLC+DRAM NVMe SSDs ONLY (leave Solidigm P41 Plus USB enclosure OUT):
               * Crucial P5 Plus 2 TB    (~6.6 GB/s seq read)
               * Seagate FireCuda 520 2 TB (~5.0 GB/s seq read)

One-time read-only slab conversion (run once before serving; uses < 2 GiB RAM):
  python -m vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage ^
    --model-dir "D:\\Models\\NemoChonk-Nano-95B-A7B-Preview" ^
    --out-dirs "E:\\ml5_experts;F:\\ml5_experts" ^
    --layout mirrored --verify

Tip: Add `--language-model-only` to drop the 3.1 GiB vision encoder and bump
     VLLM_ML5_EXPERT_GPU_CACHE_MB to 14336 (14 GiB VRAM + 28 GiB RAM = ~94% of all
     14,336 routed experts cached across Tier 0 + Tier 1 after warmup, with ZERO SSD writes!).
"""

from __future__ import annotations

import json
import os
import sys


# ---- Edit these 3 paths to match your friend's machine ----
MODEL_DIR = r"D:\Models\NemoChonk-Nano-95B-A7B-Preview"
P5_PLUS_SLAB_DIR = r"E:\ml5_experts"       # Crucial P5 Plus 2 TB (internal NVMe)
FIRECUDA_SLAB_DIR = r"F:\ml5_experts"      # Seagate FireCuda 520 2 TB (internal NVMe)
# Solidigm P41 Plus is intentionally excluded (external SSD enclosure adds USB bridge latency).

TEXT_ONLY = False  # Set True (or pass --language-model-only) to reclaim 3.1 GiB VRAM


def main() -> None:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTHONUTF8", "1")
    # Short cache roots to stay under Windows MAX_PATH (260 chars)
    os.environ.setdefault("VLLM_CACHE_ROOT", r"D:\v")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"D:\t")
    os.environ.setdefault("TRITON_CACHE_DIR", r"D:\tr")
    # Reclaim PyTorch caching-allocator blocks before Windows MCDM spills to Sysmem
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.8,max_split_size_mb:128",
    )

    # ---- Exclusive 3-Tier Read-Only Dual-SSD Expert Streaming ----
    # Tier 0 (VRAM):  12 GiB (14 GiB text-only) hot expert pool (~3,855–4,500 experts)
    # Tier 1 (RAM):   28 GiB VirtualLock'd fully-associative CLOCK cache (~8,960 experts)
    #                 -> Combined Tier 0 + Tier 1 = ~90–94% of NemoChonk once warm!
    # Tier 2 (NVMe):  Crucial P5 Plus + FireCuda 520 read-only mirror (sub-expert split
    #                 for <=6 cold misses + EFT water-filled dispatch for prefill waves).
    os.environ.setdefault(
        "VLLM_ML5_EXPERT_SLAB_DIRS",
        f"{P5_PLUS_SLAB_DIR};{FIRECUDA_SLAB_DIR}",
    )
    # direct_gpu probes native DirectStorage 1.4 GPU (WDDM); on MCDM it auto-falls back
    # cleanly to ioring_mt (empirically fastest on MCDM: 423 us K=1, 10.4 GiB/s K=10/32).
    os.environ.setdefault("VLLM_ML5_EXPERT_IO_BACKEND", "direct_gpu")
    os.environ.setdefault("VLLM_ML5_EXPERT_MCDM_FALLBACK", "ioring_mt")
    os.environ.setdefault("VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE", "6")
    os.environ.setdefault(
        "VLLM_ML5_EXPERT_GPU_CACHE_MB",
        "14336" if TEXT_ONLY else "12288",
    )
    os.environ.setdefault("VLLM_ML5_EXPERT_RAM_CACHE_MB", "28672")
    os.environ.setdefault("VLLM_ML5_EXPERT_STAGING_MB", "256")
    # Auto-calibrates P5 Plus vs FireCuda 520 (~57% / ~43%) + live EWMA refinement.
    # Or override explicitly, e.g. "66,50".
    os.environ.setdefault("VLLM_ML5_EXPERT_DRIVE_WEIGHTS", "auto")
    os.environ.setdefault("VLLM_ML5_EXPERT_SPLIT_MAX", "6")
    # Overlap 3-tier fetches behind GDP/SparseMQA attention + shared experts (shortcut_moe_pos1)
    os.environ.setdefault("VLLM_ML5_EXPERT_ASYNC_PREFETCH", "1")
    # Keep MXFP8 linear weights on Marlin W8A16 on SM89; disable SM120-only CUTLASS prefill
    os.environ.setdefault("VLLM_SM120_CUTLASS_MOE_PREFILL", "0")
    os.environ.setdefault("VLLM_SM80_WMMA_MOE_PREFILL", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_ROUTER_TOPK", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_CLAMPED_RELU2", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_MTP_FUSIONS", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12_KEEP_RAW", "0")
    os.environ.setdefault("VLLM_SM120_W8A16_MAX_M", "4")
    os.environ.setdefault("VLLM_SM120_W8A16_SMALL_K_MAX_M", "8")
    os.environ.setdefault("VLLM_ML5_EXPERT_EVICT_POLICY", "lfu_clock")
    os.environ.setdefault("VLLM_SM120_UNIFIED_DECODE_GRAPH", "0")

    # ---- 32 GB Host RAM KV Cache Tier (Sensitivity Eviction) ----
    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": 34359738368,  # 32 GiB pinned host RAM for KV cache
            "eviction_policy": "sensitivity",
        },
    }

    # Streaming expert pool mutates slot mappings dynamically -> eager mode (no CUDA graphs)
    comp_config = {
        "mode": 0,
        "cudagraph_mode": "NONE",
    }

    argv = [
        "vllm",
        "serve",
        MODEL_DIR,
        "--served-model-name",
        "NemoChonk-Nano-95B-A7B-Preview",
        "--host",
        "127.0.0.1",
        "--port",
        "8105",
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        "mistral",
        "--load-format",
        "mistral",
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.93",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "2048",
        "--max-model-len",
        "262144",
        "--reasoning-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--override-generation-config",
        json.dumps({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
        "--compilation-config",
        json.dumps(comp_config),
    ]
    if TEXT_ONLY:
        argv.append("--language-model-only")
    argv.extend(sys.argv[1:])
    sys.argv = argv

    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
