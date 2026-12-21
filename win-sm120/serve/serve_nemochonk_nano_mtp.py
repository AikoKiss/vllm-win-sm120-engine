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
    # Verified 100% lossless SM120 winners (A/B benchmarked at T=1.0, top_p=1.0, min_p=0.005)
    os.environ.setdefault("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12_KEEP_RAW", "1")
    os.environ.setdefault("VLLM_SM120_BF16_C12_DUAL", "1")
    os.environ.setdefault("VLLM_SM120_C12_QKV_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_C12_OPROJ_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_C12_DUAL_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_C12_UP_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_GDP_QKV_GEMV", "0")
    os.environ.setdefault("VLLM_SM120_MOE_GROUPED_MIN_M", "4")
    os.environ.setdefault("VLLM_SM120_GATE_GEMV_MAX_M", "1")
    os.environ.setdefault("VLLM_SM120_UP_PROJ_GEMV_MAX_M", "4")
    os.environ.setdefault("VLLM_SM120_W8A16_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_W8A16_SMALL_K_MAX_M", "8")
    os.environ.setdefault("VLLM_SM120_CUDA_ROUTER_TOPK", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_CLAMPED_RELU2", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_MTP_FUSIONS", "1")
    os.environ.setdefault("VLLM_SM120_SCREENED_DP4A", "1")
    os.environ.setdefault("VLLM_WIN_MINP_SCREENED_MAX_M", "12")
    os.environ.setdefault("VLLM_SM120_SCREENED_INT6_MINP", "1")
    os.environ.setdefault("VLLM_SM120_SCREENED_INT6_MAX_M", "3")
    os.environ.setdefault("VLLM_SM120_UNIFIED_DECODE_GRAPH", "0")
    os.environ.setdefault("VLLM_SM120_UNIFIED_DECODE_GRAPH_MAX_BS", "4")
    os.environ.setdefault("VLLM_SM120_CUDA_WIDE_RES", "1")
    os.environ.setdefault("VLLM_SM120_CUDA_WIDE_RES_MAX_M", "64")
    os.environ.setdefault("VLLM_SM120_MTP_L2_PERSIST_MB", "16")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_PROBE_STEPS", "8")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_PROBE_THRESHOLD", "0.55")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_DRAFT_COST_RATIO", "0.050")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_BS1_VERIFY_COST_RATIO", "0.025")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_VERIFY_COST_RATIO", "0.14")
    os.environ.setdefault("VLLM_DYNAMIC_MTP_BATCH_SLOPE", "0.45")
    # Optional opt-in flags (kept off by default after A/B):
    #   VLLM_HYBRID_SUFFIX_MTP=1          (wins on verbatim JSON/code echo, peaks 378.7 tok/s)
    #   VLLM_MTP_EARLY_EXIT_CONF=0.0      (eager non-CUDA-graph early exit threshold)
    #   VLLM_SM120_RADIX_TOPK=1           (deterministic lowest-index tie-breaking Top-K v2)

    spec_config = {
        "method": "mtp",
        "num_speculative_tokens": 5,
        "dynamic_mtp_enabled": True,
        "dynamic_mtp_min_tokens": 1,
        "num_speculative_tokens_per_batch_size": [
            [1, 1, 5],
            [2, 8, 2],
            [9, 32, 1],
            [33, 64, 0],
        ],
    }
    comp_config = {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [
            1,
            2,
            4,
            6,
            8,
            12,
            16,
            24,
            32,
            48,
            64,
        ],
        "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
    }

    sys.argv = [
        "vllm",
        "serve",
        r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview",
        "--served-model-name",
        "NemoChonk-Nano-95B-A7B-Preview",
        "--host",
        "0.0.0.0",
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
        "64",
        "--max-num-batched-tokens",
        "8192",
        "--max-model-len",
        "1048576",
        "--reasoning-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--enable-mamba-shared-prefix-checkpoint",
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
