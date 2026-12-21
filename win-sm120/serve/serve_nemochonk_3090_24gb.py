"""Turnkey NemoChonk-Nano-95B-A7B-Preview serve script for:
  - GPU:     NVIDIA GeForce RTX 3090 / RTX 3090 Ti 24 GB (SM86 Ampere)
  - RAM:     64-128 GB DDR4/DDR5
               * 32-48 GB Tier 1 VirtualLock'd exclusive expert cache (LFU-CLOCK)
               * 16-32 GB OffloadingConnector CPU KV cache (sensitivity eviction)
  - Storage: 1-2 internal NVMe SSDs (run win-sm120/ssd_expert_limit.py first to check PCIe lane limits!)

Run one-time read-only slab conversion before serving:
  python -m vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage ^
    --model-dir "D:\\Models\\NemoChonk-Nano-95B-A7B-Preview" ^
    --out-dirs "E:\\ml5_experts;F:\\ml5_experts" ^
    --layout mirrored --read-only --verify
"""
from __future__ import annotations

import json
import os
import sys

MODEL_DIR = r"D:\Models\NemoChonk-Nano-95B-A7B-Preview"
SLAB_DIRS = r"E:\ml5_experts;F:\ml5_experts"  # single or ';'-separated NVMe dirs
TEXT_ONLY = True  # Drops vision encoder to maximize Tier 0 VRAM expert slots


def main() -> None:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("VLLM_CACHE_ROOT", r"D:\v")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"D:\t")
    os.environ.setdefault("TRITON_CACHE_DIR", r"D:\tr")
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.82,max_split_size_mb:128",
    )

    # Ampere SM86 lossless multi-arch kernels (zero SM120 PTX traps)
    os.environ.setdefault("VLLM_SM120_CUDA_ROUTER_TOPK", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_CLAMPED_RELU2", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_MTP_FUSIONS", "1")
    os.environ.setdefault("VLLM_SM120_CUTLASS_MOE_PREFILL", "0")
    os.environ.setdefault("VLLM_SM80_WMMA_MOE_PREFILL", "1")
    os.environ.setdefault("VLLM_SM120_MTP_L2_PERSIST_MB", "0")  # RTX 3090 has 6 MiB L2
    os.environ.setdefault("VLLM_SM120_BF16_C12", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12_KEEP_RAW", "0")
    os.environ.setdefault("VLLM_SM120_BF16_C12_DUAL", "1")
    os.environ.setdefault("VLLM_SM120_W8A16_MAX_M", "4")
    os.environ.setdefault("VLLM_SM120_W8A16_SMALL_K_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_UNIFIED_DECODE_GRAPH", "0")

    # Exclusive 3-Tier Read-Only NVMe Expert Streaming (LFU-CLOCK protects hot decode experts)
    os.environ.setdefault("VLLM_ML5_EXPERT_SLAB_DIRS", SLAB_DIRS)
    os.environ.setdefault("VLLM_ML5_EXPERT_IO_BACKEND", "direct_gpu")
    os.environ.setdefault("VLLM_ML5_EXPERT_MCDM_FALLBACK", "ioring_mt")
    os.environ.setdefault("VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE", "6")
    os.environ.setdefault("VLLM_ML5_EXPERT_GPU_CACHE_MB", "9216" if TEXT_ONLY else "6656")
    os.environ.setdefault("VLLM_ML5_EXPERT_RAM_CACHE_MB", "32768")
    os.environ.setdefault("VLLM_ML5_EXPERT_STAGING_MB", "256")
    os.environ.setdefault("VLLM_ML5_EXPERT_EVICT_POLICY", "lfu_clock")
    os.environ.setdefault("VLLM_ML5_EXPERT_DRIVE_WEIGHTS", "auto")
    os.environ.setdefault("VLLM_ML5_EXPERT_SPLIT_MAX", "6")
    os.environ.setdefault("VLLM_ML5_EXPERT_ASYNC_PREFETCH", "1")

    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": 25769803776,  # 24 GiB pinned host RAM for KV cache
            "eviction_policy": "sensitivity",
        },
    }
    comp_config = {"mode": 0, "cudagraph_mode": "NONE"}

    argv = [
        "vllm",
        "serve",
        MODEL_DIR,
        "--served-model-name", "NemoChonk-Nano-95B-A7B-Preview",
        "--host", "0.0.0.0",
        "--port", "8105",
        "--tokenizer-mode", "mistral",
        "--config-format", "mistral",
        "--load-format", "mistral",
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", "0.93",
        "--max-num-seqs", "4",
        "--max-num-batched-tokens", "2048",
        "--max-model-len", "131072",
        "--reasoning-parser", "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "mistral",
        "--override-generation-config", json.dumps({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        "--kv-transfer-config", json.dumps(kv_transfer_config),
        "--compilation-config", json.dumps(comp_config),
    ]
    if TEXT_ONLY:
        argv.append("--language-model-only")
    argv.extend(sys.argv[1:])
    sys.argv = argv

    from vllm.entrypoints.cli.main import main as vllm_main
    vllm_main()


if __name__ == "__main__":
    main()
