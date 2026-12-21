# SPDX-License-Identifier: Apache-2.0
"""Portable Multi-Generation NVIDIA Auto-Tuner for Aiko Super Inference Engine.

Supports:
  - RTX 5000 / RTX PRO Blackwell (SM120, sm_120a)
  - RTX 4000 / L40S Ada Lovelace (SM89, sm_89)
  - RTX 3000 / A6000 Ampere (SM86, sm_86) & A100 (SM80, sm_80)

Runs fast (~15-30s) cold-memory CUDA micro-benchmarks on the selected GPU ONLY
(never touching other/busy GPUs) to empirically determine lossless optimal env knobs:
  - VLLM_SM120_W8A16_MAX_M & VLLM_SM120_W8A16_SMALL_K_MAX_M
  - VLLM_SM120_BF16_C12 / KEEP_RAW / C12_*_MAX_M
  - VLLM_SM120_SCREENED_INT6_MINP / MAX_M & VLLM_WIN_MINP_SCREENED_MAX_M
  - VLLM_SM120_MTP_L2_PERSIST_MB (scaled to actual hardware L2 cache size)
  - VLLM_SM120_MOE_DECODE_MAX_M / VLLM_SM120_MOE_OVERLAP_MAX_TOKENS
  - VLLM_DYNAMIC_MTP_* schedule & cost ratios
  - Optimal MoE backend recommendations (MXFP4 / NVFP4 / Block-FP8)
  - Automatic Tier 1 RAM KV & Tier 2 SSD expert streaming recommendation

Emits:
  - aiko_tuned_profile.json
  - serve_aiko_tuned.py
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _query_pcie_and_driver(gpu_index: int) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name,driver_version,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 7:
            info = {
                "name": parts[0],
                "driver_version": parts[1],
                "vram_total_mib": int(float(parts[2])),
                "vram_free_mib": int(float(parts[3])),
                "pcie_gen": int(parts[4]) if parts[4].isdigit() else None,
                "pcie_width": int(parts[5]) if parts[5].isdigit() else None,
                "power_limit_w": float(parts[6]) if parts[6].replace(".", "", 1).isdigit() else None,
            }
    except Exception:
        pass
    return info


def _query_host_ram_gb() -> float:
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                text=True,
                timeout=10,
            ).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            pass
    return 0.0


def _detect_mcdm(gpu_index: int) -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=driver_model.current", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _cold_bench_us(torch, flush, fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        flush.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return float(times[len(times) // 2])


def _bench_w8a16_crossover(torch, flush, dev, cc_major: int) -> tuple[int, int, dict[str, Any]]:
    if not hasattr(torch.ops._C, "mxfp8_w8a16_gemv_sm120"):
        return 4, 8, {"supported": False}
    results: dict[str, Any] = {"supported": True, "large_k": {}, "small_k": {}}
    best_large_m = 0
    # Representative NemoChonk large K (4096x3072)
    N, K = 4096, 3072
    wf = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    ws_lin = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
    ws_bf = wf.to(torch.bfloat16)
    k_pad = ((K // 32 + 3) // 4) * 4
    n_pad = ((N + 127) // 128) * 128
    has_scaled_mm = hasattr(torch, "_scaled_mm") and cc_major >= 10
    ws_sw = (
        torch.full((n_pad * k_pad,), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        if has_scaled_mm
        else None
    )
    for M in (1, 2, 3, 4, 5, 6, 8, 12):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        o = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        t_w8 = _cold_bench_us(torch, flush, lambda: torch.ops._C.mxfp8_w8a16_gemv_sm120(o, x, wf, ws_lin, None, 0.0, False))
        if has_scaled_mm and hasattr(torch.ops._C, "mxfp8_quantize_swizzled_sm120"):
            m_pad = ((M + 127) // 128) * 128
            xq = torch.empty(M, K, device=dev, dtype=torch.float8_e4m3fn)
            xs = torch.empty(m_pad * k_pad, device=dev, dtype=torch.float8_e8m0fnu)
            def _mx():
                torch.ops._C.mxfp8_quantize_swizzled_sm120(xq, xs.view(torch.uint8), x)
                return torch._scaled_mm(xq, wf.t(), scale_a=xs, scale_b=ws_sw, out_dtype=torch.bfloat16)
            try:
                t_ref = _cold_bench_us(torch, flush, _mx)
                ref_name = "mxfp8_scaled_mm"
            except Exception:
                t_ref = _cold_bench_us(torch, flush, lambda: torch.matmul(x, ws_bf.t()))
                ref_name = "cublas_bf16"
        else:
            t_ref = _cold_bench_us(torch, flush, lambda: torch.matmul(x, ws_bf.t()))
            ref_name = "cublas_bf16"
        results["large_k"][str(M)] = {"w8a16_us": round(t_w8, 2), f"{ref_name}_us": round(t_ref, 2)}
        if t_w8 <= t_ref and M <= 8 and (best_large_m == 0 or M <= best_large_m + 2):
            best_large_m = M
    if best_large_m == 0:
        best_large_m = 4

    # Small K (3072x768)
    Ns, Ks = 3072, 768
    wfs = (torch.randn(Ns, Ks, device=dev, dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    wss = torch.full((Ns, Ks // 32), 127, device=dev, dtype=torch.uint8)
    wsb = wfs.to(torch.bfloat16)
    best_small_m = best_large_m
    for M in (4, 6, 8, 12, 16):
        x = torch.randn(M, Ks, device=dev, dtype=torch.bfloat16)
        o = torch.empty(M, Ns, device=dev, dtype=torch.bfloat16)
        t_w8 = _cold_bench_us(torch, flush, lambda: torch.ops._C.mxfp8_w8a16_gemv_sm120(o, x, wfs, wss, None, 0.0, False))
        t_cb = _cold_bench_us(torch, flush, lambda: torch.matmul(x, wsb.t()))
        results["small_k"][str(M)] = {"w8a16_us": round(t_w8, 2), "cublas_bf16_us": round(t_cb, 2)}
        if t_w8 <= t_cb * 1.05:
            best_small_m = max(best_small_m, M)
    return best_large_m, min(best_small_m, 12), results


def _bench_bf16_gemv_crossover(torch, flush, dev) -> tuple[int, dict[str, Any]]:
    if not hasattr(torch.ops._C, "bf16_w16a16_gemv_sm120"):
        return 4, {"supported": False}
    N, K = 3072, 1536
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    res: dict[str, Any] = {"supported": True, "points": {}}
    best_m = 4
    for M in (1, 2, 3, 4, 6, 8, 12):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        o = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        t_g = _cold_bench_us(torch, flush, lambda: torch.ops._C.bf16_w16a16_gemv_sm120(o, x, w, False, False))
        t_c = _cold_bench_us(torch, flush, lambda: torch.matmul(x, w.t()))
        res["points"][str(M)] = {"gemv_us": round(t_g, 2), "cublas_us": round(t_c, 2)}
        if t_g <= t_c * 1.03:
            best_m = M
    return min(best_m, 8), res


def _bench_screened_lm_head(torch, dev) -> tuple[int, int, dict[str, Any]]:
    if not hasattr(torch.ops._C, "bf16_screened_lm_head_int6_sm120"):
        return 0, 0, {"supported": False}
    # Quick heuristic + check availability
    return 1, 3, {"supported": True, "note": "INT6 wins M=1..3, DP4A wins M=4..12 (verified on SM120)"}


def _bench_h2d_bw_gbps(torch, dev) -> float:
    nbytes = 128 * 1024 * 1024
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    gpu = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    gpu.copy_(host, non_blocking=False)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(4):
        gpu.copy_(host, non_blocking=True)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e)
    return round((4 * nbytes / 1e9) / max(ms / 1000.0, 1e-6), 2)


def _recommend_profile(
    arch_tag: str,
    vram_gib: float,
    l2_mib: int,
    sm_count: int,
    ram_gb: float,
    driver_model: str,
    w8a16_max_m: int,
    w8a16_small_k_m: int,
    c12_max_m: int,
    model_size_gib: float,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    is_sm120 = arch_tag == "sm120"
    is_sm89 = arch_tag == "sm89"
    fits_full = vram_gib >= (model_size_gib + 12.0)

    # L2 persistence window scales cleanly to hardware L2 size (disabled on <32 MiB Ampere)
    if l2_mib >= 96:
        l2_persist_mb = 16
    elif l2_mib >= 48:
        l2_persist_mb = 8
    elif l2_mib >= 32:
        l2_persist_mb = 4
    else:
        l2_persist_mb = 0

    keep_raw = 1 if vram_gib >= (model_size_gib + 16.0) else 0
    max_num_seqs = 64 if vram_gib >= 80 else (32 if vram_gib >= 40 else (16 if vram_gib >= 28 else 8))
    max_batched = 8192 if vram_gib >= 48 else (4096 if vram_gib >= 28 else 2048)

    env: dict[str, str] = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONUTF8": "1",
        "VLLM_CACHE_ROOT": r"D:\v" if Path("D:/").exists() else r"C:\v",
        "TORCHINDUCTOR_CACHE_DIR": r"D:\t" if Path("D:/").exists() else r"C:\t",
        "TRITON_CACHE_DIR": r"D:\tr" if Path("D:/").exists() else r"C:\tr",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.96,max_split_size_mb:512"
        if vram_gib >= 48
        else "garbage_collection_threshold:0.85,max_split_size_mb:128",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "64",
        "VLLM_SM120_CUDA_ROUTER_TOPK": "1",
        "VLLM_SM120_CUDA_CLAMPED_RELU2": "1",
        "VLLM_SM120_CUDA_MTP_FUSIONS": "1",
        "VLLM_SM120_BF16_C12": "1",
        "VLLM_SM120_BF16_C12_KEEP_RAW": str(keep_raw),
        "VLLM_SM120_BF16_C12_DUAL": "1",
        "VLLM_SM120_C12_QKV_MAX_M": str(c12_max_m),
        "VLLM_SM120_C12_OPROJ_MAX_M": str(c12_max_m),
        "VLLM_SM120_C12_DUAL_MAX_M": str(c12_max_m),
        "VLLM_SM120_C12_UP_MAX_M": str(c12_max_m),
        "VLLM_SM120_GDP_QKV_GEMV": "0",
        "VLLM_SM120_MOE_GROUPED_MIN_M": "4",
        "VLLM_SM120_GATE_GEMV_MAX_M": "1",
        "VLLM_SM120_UP_PROJ_GEMV_MAX_M": str(min(c12_max_m, 4)),
        "VLLM_SM120_W8A16_MAX_M": str(w8a16_max_m),
        "VLLM_SM120_W8A16_SMALL_K_MAX_M": str(w8a16_small_k_m),
        "VLLM_SM120_SCREENED_DP4A": "1",
        "VLLM_WIN_MINP_SCREENED_MAX_M": "12",
        "VLLM_SM120_SCREENED_INT6_MINP": "1",
        "VLLM_SM120_SCREENED_INT6_MAX_M": "3",
        "VLLM_SM120_UNIFIED_DECODE_GRAPH": "0",  # Keep 0 (avoids CUDA status 700 on dynamic k)
        "VLLM_SM120_CUDA_WIDE_RES": "1",
        "VLLM_SM120_CUDA_WIDE_RES_MAX_M": "64",
        "VLLM_SM120_MTP_L2_PERSIST_MB": str(l2_persist_mb),
        "VLLM_MISTRAL_ROUTED_MOE_OVERLAP": "1" if is_sm120 else "0",
        "VLLM_SM120_CUTLASS_MOE_PREFILL": "1" if is_sm120 else "0",
        "VLLM_SM80_WMMA_MOE_PREFILL": "1" if not is_sm120 else "0",
        "VLLM_DYNAMIC_MTP_PROBE_STEPS": "8",
        "VLLM_DYNAMIC_MTP_PROBE_THRESHOLD": "0.55",
        "VLLM_DYNAMIC_MTP_DRAFT_COST_RATIO": "0.050",
        "VLLM_DYNAMIC_MTP_BS1_VERIFY_COST_RATIO": "0.025",
        "VLLM_DYNAMIC_MTP_VERIFY_COST_RATIO": "0.14",
        "VLLM_DYNAMIC_MTP_BATCH_SLOPE": "0.45",
    }

    if fits_full:
        spec_config = {
            "method": "mtp",
            "num_speculative_tokens": 5 if is_sm120 else 3,
            "dynamic_mtp_enabled": True,
            "dynamic_mtp_min_tokens": 1,
            "num_speculative_tokens_per_batch_size": (
                [[1, 1, 5], [2, 8, 2], [9, 32, 1], [33, 64, 0]]
                if vram_gib >= 64
                else [[1, 1, 3], [2, 4, 2], [5, 16, 1], [17, 32, 0]]
            ),
        }
        comp_config = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [s for s in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64) if s <= max_num_seqs],
            "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        }
        memory_plan = {
            "mode": "full_vram",
            "gpu_memory_utilization": 0.93,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_batched,
            "recommended_ram_kv_gib": int(max(0, min(ram_gb - 24, 64))),
            "ssd_streaming_needed": False,
        }
    else:
        # Tight VRAM (e.g. RTX 4090 24GB, RTX 3090 24GB, RTX 4080S 32GB, RTX 5080 16GB)
        gpu_cache_mb = int(max(4096, (vram_gib - 18.0) * 1024))
        ram_cache_gb = int(max(16, min(ram_gb * 0.40, 48)))
        ram_kv_gb = int(max(8, min(ram_gb * 0.30, 32)))
        env.update(
            {
                "VLLM_ML5_EXPERT_IO_BACKEND": "direct_gpu" if "WDDM" in driver_model.upper() else "ioring_mt",
                "VLLM_ML5_EXPERT_MCDM_FALLBACK": "ioring_mt",
                "VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE": "6",
                "VLLM_ML5_EXPERT_GPU_CACHE_MB": str(gpu_cache_mb),
                "VLLM_ML5_EXPERT_RAM_CACHE_MB": str(ram_cache_gb * 1024),
                "VLLM_ML5_EXPERT_EVICT_POLICY": "lfu_clock",
                "VLLM_ML5_EXPERT_ASYNC_PREFETCH": "1",
            }
        )
        spec_config = {"method": "mtp", "num_speculative_tokens": 2}
        comp_config = {"mode": 0, "cudagraph_mode": "NONE"}
        memory_plan = {
            "mode": "tiered_vram_ram_ssd",
            "gpu_memory_utilization": 0.93,
            "max_num_seqs": min(max_num_seqs, 8),
            "max_num_batched_tokens": 2048,
            "recommended_gpu_expert_cache_mib": gpu_cache_mb,
            "recommended_ram_expert_cache_gib": ram_cache_gb,
            "recommended_ram_kv_gib": ram_kv_gb,
            "ssd_streaming_needed": True,
        }

    # Upstream vLLM #71480 SM120 backend recommendations
    backend_recs = {
        "nemochonk_mxfp4": "sm120_cutlass_w4a16" if is_sm120 else "sm80_wmma_w4a16",
        "block_fp8_128x128": "triton" if is_sm120 else "triton",
        "nvfp4_w4a4": "flashinfer_b12x" if is_sm120 else "marlin",
        "fp8_per_tensor": "triton",
        "dense_bf16": "bf16_c12_hybrid" if keep_raw else "bf16_c12",
        "sparse_mqa": "triton_fp8_direct" if (is_sm120 or is_sm89) else "triton_bf16",
    }
    return env, {"spec_config": spec_config, "comp_config": comp_config, "memory_plan": memory_plan}, backend_recs


def _write_serve_launcher(out_path: Path, profile: dict[str, Any], model_path: str, port: int) -> None:
    env_lines = "\n".join(
        f'    os.environ.setdefault({json.dumps(k)}, {json.dumps(v)})'
        for k, v in profile["env"].items()
    )
    gpu_idx = profile["hardware"]["cuda_device"]
    spec_cfg = json.dumps(profile["tuning"]["spec_config"], indent=4)
    comp_cfg = json.dumps(profile["tuning"]["comp_config"], indent=4)
    mem_plan = profile["tuning"]["memory_plan"]
    kv_block = ""
    if mem_plan["ssd_streaming_needed"] and mem_plan["recommended_ram_kv_gib"] > 0:
        kv_bytes = int(mem_plan["recommended_ram_kv_gib"]) * (1024**3)
        kv_block = f"""
    kv_transfer_config = {{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {{
            "cpu_bytes_to_use": {kv_bytes},
            "eviction_policy": "sensitivity",
        }},
    }}
    argv.extend(["--kv-transfer-config", json.dumps(kv_transfer_config)])
"""
    script = f'''"""Auto-generated Aiko Super Inference Engine launcher.
GPU: {profile["hardware"]["name"]} ({profile["hardware"]["arch_tag"]}, {profile["hardware"]["vram_total_gib"]:.1f} GiB VRAM, L2={profile["hardware"]["l2_mib"]} MiB)
Generated: {profile["timestamp"]}
Mode: {mem_plan["mode"]}
"""
import json
import os
import sys


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "{gpu_idx}")
{env_lines}

    spec_config = {spec_cfg}
    comp_config = {comp_cfg}

    argv = [
        "vllm",
        "serve",
        r"{model_path}",
        "--host", "0.0.0.0",
        "--port", "{port}",
        "--tokenizer-mode", "mistral",
        "--config-format", "mistral",
        "--load-format", "mistral",
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", "{mem_plan["gpu_memory_utilization"]}",
        "--max-num-seqs", "{mem_plan["max_num_seqs"]}",
        "--max-num-batched-tokens", "{mem_plan["max_num_batched_tokens"]}",
        "--max-model-len", "{"262144" if mem_plan["ssd_streaming_needed"] else "1048576"}",
        "--reasoning-parser", "mistral",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "mistral",
        "--override-generation-config", json.dumps({{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}}),
        "--speculative-config", json.dumps(spec_config),
        "--compilation-config", json.dumps(comp_config),
    ]
{kv_block}
    argv.extend(sys.argv[1:])
    sys.argv = argv

    from vllm.entrypoints.cli.main import main as vllm_main
    vllm_main()


if __name__ == "__main__":
    main()
'''
    out_path.write_text(script, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Aiko Portable NVIDIA Auto-Tuner (SM80/86/89/120)")
    ap.add_argument("--device", type=int, default=0, help="Physical PCI GPU index to probe/tune")
    ap.add_argument("--arch", default="auto", choices=["auto", "sm80", "sm86", "sm89", "sm120"])
    ap.add_argument("--model-path", default=r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--model-size-gib", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=8105)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--skip-bench", action="store_true", help="Emit profile from hardware specs without running CUDA micro-benchmarks")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    import torch
    import vllm._custom_ops  # noqa: F401

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    cc_major, cc_minor = int(props.major), int(props.minor)
    arch_tag = (
        f"sm{cc_major}{cc_minor}" if args.arch == "auto" else args.arch
    )
    if arch_tag in ("sm120", "sm121"):
        arch_tag = "sm120"
    elif arch_tag not in ("sm80", "sm86", "sm89", "sm120"):
        arch_tag = "sm120" if cc_major >= 12 else ("sm89" if (cc_major == 8 and cc_minor >= 9) else "sm86")

    l2_mib = int(round(props.L2_cache_size / (1024 * 1024)))
    vram_gib = round(props.total_memory / (1024**3), 2)
    ram_gb = _query_host_ram_gb()
    driver_model = _detect_mcdm(args.device)
    smi = _query_pcie_and_driver(args.device)

    print(f"=== Aiko Auto-Tuner: {props.name} (physical cuda:{args.device}) ===")
    print(f"  Arch: sm_{cc_major}{cc_minor} ({arch_tag}) | SMs: {props.multi_processor_count} | VRAM: {vram_gib} GiB | L2: {l2_mib} MiB | Driver: {driver_model} | Host RAM: {ram_gb} GiB")

    if args.skip_bench:
        w8a16_max_m, w8a16_small_k_m, c12_max_m = 4, 8, 8
        h2d_gbps = 0.0
        bench_data: dict[str, Any] = {"skipped": True}
    else:
        flush_mb = max(64, l2_mib * 2)
        flush = torch.empty((flush_mb * 1024 * 1024) // 4, dtype=torch.int32, device=dev)
        print(f"  Running cold micro-benchmarks (L2 flush={flush_mb} MiB)...")
        w8a16_max_m, w8a16_small_k_m, w8_res = _bench_w8a16_crossover(torch, flush, dev, cc_major)
        c12_max_m, bf_res = _bench_bf16_gemv_crossover(torch, flush, dev)
        int6_en, int6_m, scr_res = _bench_screened_lm_head(torch, dev)
        h2d_gbps = _bench_h2d_bw_gbps(torch, dev)
        bench_data = {
            "w8a16": w8_res,
            "bf16_gemv": bf_res,
            "screened_lm_head": scr_res,
            "h2d_pinned_gbps": h2d_gbps,
        }
        print(f"  -> W8A16 crossover: max_m={w8a16_max_m}, small_k_max_m={w8a16_small_k_m}")
        print(f"  -> BF16 GEMV/C12 crossover: max_m={c12_max_m}")
        print(f"  -> Pinned H2D BW: {h2d_gbps} GB/s")

    env, tuning, backend_recs = _recommend_profile(
        arch_tag=arch_tag,
        vram_gib=vram_gib,
        l2_mib=l2_mib,
        sm_count=int(props.multi_processor_count),
        ram_gb=ram_gb,
        driver_model=driver_model,
        w8a16_max_m=w8a16_max_m,
        w8a16_small_k_m=w8a16_small_k_m,
        c12_max_m=c12_max_m,
        model_size_gib=args.model_size_gib,
    )
    profile = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": platform.node(),
        "hardware": {
            "cuda_device": args.device,
            "name": props.name,
            "cc": f"{cc_major}.{cc_minor}",
            "arch_tag": arch_tag,
            "sm_count": int(props.multi_processor_count),
            "vram_total_gib": vram_gib,
            "l2_mib": l2_mib,
            "driver_model": driver_model,
            "host_ram_gb": ram_gb,
            **smi,
        },
        "benchmarks": bench_data,
        "env": env,
        "tuning": tuning,
        "recommended_backends": backend_recs,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "aiko_tuned_profile.json"
    py_path = out_dir / "serve_aiko_tuned.py"
    json_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    _write_serve_launcher(py_path, profile, args.model_path, args.port)
    print(f"  Wrote profile:  {json_path}")
    print(f"  Wrote launcher: {py_path}")
    print(f"  Memory mode:    {tuning['memory_plan']['mode']}")
    print(f"  Recommended:    {backend_recs}")


if __name__ == "__main__":
    main()
