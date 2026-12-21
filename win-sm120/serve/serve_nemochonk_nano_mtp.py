import json
import os
import sys


def main() -> None:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTHONUTF8", "1")
    # Short cache roots to stay under Windows MAX_PATH (260 chars) for AOTAutograd cache
    os.environ.setdefault("VLLM_CACHE_ROOT", r"D:\v")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"D:\t")
    os.environ.setdefault("TRITON_CACHE_DIR", r"D:\tr")
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    # Proactively reclaim PyTorch caching-allocator blocks before Windows MCDM
    # hits free=0 and spills VRAM allocations to Shared System RAM over PCIe.
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.96,max_split_size_mb:512",
    )
    os.environ.setdefault("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "64")

    spec_config = {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }
    comp_config = {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 12, 16],
        "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32, 64],
    }

    sys.argv = [
        "vllm",
        "serve",
        r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview",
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
        "16",
        "--max-num-batched-tokens",
        "8192",
        "--max-model-len",
        "1048576",
        "--reasoning-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--override-generation-config",
        json.dumps({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        "--speculative-config",
        json.dumps(spec_config),
        "--compilation-config",
        json.dumps(comp_config),
        *sys.argv[1:],
    ]

    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
