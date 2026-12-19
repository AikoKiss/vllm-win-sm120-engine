import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    training_root = Path(r"D:\qwen435b\training")
    ckpt_dir = Path(
        os.environ.get(
            "MODEL_DIR",
            r"D:\qwen435b\training\checkpoints\exports\qwen4_unb14_sft14_nvfp4_qat2",
        )
    )
    dflash_dir = os.environ.get(
        "DFLASH_DIR",
        r"D:\qwen435b\training\checkpoints\qwen4_dflash2_unb14_sft14_t1",
    )
    served_name = os.environ.get("SERVED_NAME", "qwen4-35b-a3b-specialized")
    host = os.environ.get("HOST", "0.0.0.0")
    port = os.environ.get("PORT", "8105")
    cache_dir = Path(os.environ.get("CACHE_DIR", r"D:\qwen435b\cache-vllm-win"))
    ram_kv_gib = int(os.environ.get("RAM_KV_GIB", "16"))
    ram_kv_bytes = ram_kv_gib * 1073741824
    max_model_len = os.environ.get("MAX_MODEL_LEN", "393216")
    gpu_util = os.environ.get("GPU_UTIL", "0.93")
    chat_template = os.environ.get(
        "CHAT_TEMPLATE",
        r"D:\qwen435b\models\Qwen4-35B-A3B\tokenizer-compat\chat_template.jinja",
    )

    (cache_dir / "triton").mkdir(parents=True, exist_ok=True)

    # Ensure qwen4_exp view exists and is up to date (hardlinks + rewritten config.json).
    view_dir = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            str(training_root / "serving" / "make_exp_view.py"),
            str(ckpt_dir),
        ],
        text=True,
    ).strip()

    extra_pythonpath = [
        str(training_root / "serving" / "win" / "site"),
        str(training_root / "serving" / "win" / "site_deps"),
        str(training_root / "serving" / "win" / "parsers"),
    ]
    existing_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = (
        ";".join(extra_pythonpath + ([existing_pp] if existing_pp else []))
    )
    for p in extra_pythonpath:
        if p not in sys.path:
            sys.path.insert(0, p)

    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("VLLM_WIN_NATIVE_SM120", "1")
    os.environ.setdefault("VLLM_WIN_BASALT_NVFP4", "1")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("VLLM_CACHE_ROOT", str(cache_dir))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_dir / "triton"))
    os.environ.setdefault("VLLM_LOOPED_CKPT", str(Path(view_dir) / "ckpt_looped_t2.safetensors"))
    os.environ.setdefault("VLLM_LOOPED_NUM_PASSES", "1")
    os.environ.setdefault("VLLM_LOOPED_CD_OMEGA", "0.0")
    os.environ.setdefault("VLLM_LOOPED_CD_REF", "first")
    os.environ.setdefault("VLLM_LOOPED_OVERRIDE_DEFAULT_ARCH", "1")
    os.environ.setdefault("VLLM_HTTP_MAX_REQUEST_BODY_SIZE", "268435456")

    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "CPUOffloadingSpec",
            "cpu_bytes_to_use": ram_kv_bytes,
        },
    }

    args = [
        "vllm",
        "serve",
        view_dir,
        "--served-model-name",
        served_name,
        "--host",
        host,
        "--port",
        port,
        "--trust-remote-code",
        "--chat-template",
        chat_template,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        max_model_len,
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        gpu_util,
        "--kv-cache-dtype",
        "fp8",
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "fp8"}),
        "--engram-config",
        json.dumps({"cpu_offload": True}),
        "--additional-config",
        json.dumps({"gdn_prefill_backend": "triton"}),
        "--compilation-config",
        json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}),
        "--enable-prefix-caching",
        "--disable-flashinfer-autotune",
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
        "--reasoning-parser-plugin",
        str(training_root / "serving" / "win" / "parsers" / "qwen4_reasoning_plugin.py"),
        "--tool-parser-plugin",
        str(training_root / "serving" / "win" / "parsers" / "qwen4_tool_plugin.py"),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--enable-prompt-tokens-details",
    ]

    if dflash_dir and dflash_dir.lower() not in ("none", "off", "0"):
        spec_config = {
            "method": "dflash",
            "model": dflash_dir,
            "num_speculative_tokens": 7,
            "kv_cache_dtype": "bfloat16",
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
        }
        args.extend(["--speculative-config", json.dumps(spec_config)])

    args.extend(sys.argv[1:])
    sys.argv = args

    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
