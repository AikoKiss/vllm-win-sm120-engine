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

    spec_config = {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    comp_config = {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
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
        "0.95",
        "--max-num-seqs",
        "128",
        "--max-model-len",
        "1048576",
        "--reasoning-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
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
