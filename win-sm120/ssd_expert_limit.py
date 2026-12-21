# SPDX-License-Identifier: Apache-2.0
"""NVMe SSD Expert Offload Limit & DirectStorage / Direct I/O Calibration Tool.

Benchmarks real NVMe SSD read throughput and latency at exact MoE expert record
size (default NemoChonk-Nano-95B-A7B-Preview: 3,342,336 B = 3.1875 MiB = 816 x 4KB)
across BOTH:
  - Windows 11 Direct I/O (IoRing multi-threaded unbuffered: `ioring_mt`)
  - Microsoft DirectStorage 1.4 (`dstorage_mem` and `dstorage_gpu` probe)

Solves the analytical + Zipf MoE routing model to determine:
  1. Zero-Slowdown Max SSD Experts (hidden completely behind compute overlap window)
  2. Slowdown knees (<5%, <10%, <25%, <50% decode slowdown)
  3. NVMe Saturation Cliff (where queue depth / PCIe link hits peak GB/s)
  4. Full 0%..100% SSD-offload predicted decode latency & tok/s curve
  5. PCIe Link Speed / Width audit (warns on x2 / USB / slow links)

Writes `win-sm120/ssd_expert_limit_report.json` (served live at `/api/aiko/ssd-budget`).
Strictly cleans up all temporary slab files in a `finally:` block.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Default NemoChonk-Nano-95B-A7B-Preview geometry
DEFAULT_NUM_MOE_LAYERS = 29
DEFAULT_EXPERTS_PER_LAYER = 512
DEFAULT_TOTAL_EXPERTS = DEFAULT_NUM_MOE_LAYERS * DEFAULT_EXPERTS_PER_LAYER  # 14,848
DEFAULT_RECORD_BYTES = 3_342_336  # 3.1875 MiB exact (816 x 4096 B)
DEFAULT_TOPK_PER_LAYER = 8
DEFAULT_BASE_STEP_MS = 6.29  # BS=1 all-cold baseline step latency on RTX PRO 6000


def _query_windows_nvme_topology(drive_letters: list[str]) -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    ps = r"""
$res = @()
foreach ($dl in @('__DRIVES__')) {
    try {
        $part = Get-Partition -DriveLetter $dl -ErrorAction Stop
        $disk = Get-Disk -Number $part.DiskNumber -ErrorAction Stop
        $pd = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq "$($part.DiskNumber)" } | Select-Object -First 1
        $vol = Get-Volume -DriveLetter $dl -ErrorAction Stop
        $speed = $null; $width = $null
        try {
            $dd = Get-PnpDevice -Class DiskDrive | Where-Object { $_.FriendlyName -like "*$($pd.FriendlyName.Split(' ')[0])*" } | Select-Object -First 1
            if ($dd) {
                $cur = $dd.InstanceId
                for ($hop = 0; $hop -lt 3 -and $cur; $hop++) {
                    $sp = (Get-PnpDeviceProperty -InstanceId $cur -KeyName "DEVPKEY_PciDevice_CurrentLinkSpeed" -ErrorAction SilentlyContinue).Data
                    $wd = (Get-PnpDeviceProperty -InstanceId $cur -KeyName "DEVPKEY_PciDevice_CurrentLinkWidth" -ErrorAction SilentlyContinue).Data
                    if ($sp -or $wd) { $speed = $sp; $width = $wd; break }
                    $cur = (Get-PnpDeviceProperty -InstanceId $cur -KeyName "DEVPKEY_Device_Parent" -ErrorAction SilentlyContinue).Data
                }
            }
        } catch {}
        $res += [PSCustomObject]@{
            drive = "${dl}:"
            disk_number = [int]$part.DiskNumber
            model = "$($pd.FriendlyName)"
            bus_type = "$($pd.BusType)"
            media_type = "$($pd.MediaType)"
            size_gb = [math]::Round($pd.Size / 1GB, 1)
            free_gb = [math]::Round($vol.SizeRemaining / 1GB, 1)
            health = "$($pd.HealthStatus)"
            pcie_link_speed = $speed
            pcie_link_width = $width
        }
    } catch {
        $res += [PSCustomObject]@{ drive = "${dl}:"; error = $_.Exception.Message }
    }
}
$res | ConvertTo-Json -Depth 3 -Compress
""".replace("__DRIVES__", "','".join(d.rstrip(":\\").upper() for d in drive_letters))
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=20,
        ).strip()
        if not out:
            return []
        data = json.loads(out)
        if isinstance(data, dict):
            return [data]
        return data
    except Exception as exc:
        return [{"error": str(exc)}]


def _create_temp_slab(path: Path, num_experts: int, record_bytes: int) -> None:
    """Write an uncompressible pseudo-random aligned slab file without cache pollution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk_bytes = record_bytes
    rng = random.Random(1337)
    # Build 4 distinct 3.1875 MiB blocks so NVMe controllers cannot dedup/compress to zero
    patterns = [rng.randbytes(chunk_bytes) for _ in range(4)]
    with open(path, "wb", buffering=0) as f:
        for i in range(num_experts):
            f.write(patterns[i & 3])
        f.flush()


def _bench_backend_on_paths(
    exp_c: Any,
    backend_mode: str,
    slab_paths: list[str],
    layout: str,
    record_bytes: int,
    num_slab_experts: int,
    k_values: list[int],
    io_threads: int,
    cuda_device: int,
    iters: int,
) -> dict[str, Any]:
    t_init0 = time.perf_counter()
    try:
        streamer = exp_c.ExpertDirectStreamer(
            mode=backend_mode,
            cuda_device=cuda_device,
            staging_bytes=256 * 1024 * 1024,
            io_threads_per_drive=io_threads,
            mcdm_fallback="ioring_mt",
        )
    except Exception as exc:
        return {
            "requested_mode": backend_mode,
            "actual_backend": "unavailable",
            "init_notes": str(exc),
            "is_true_vram_staging": False,
            "layout": layout,
            "num_drives": len(slab_paths),
            "error": str(exc),
            "results": {},
        }
    info: dict[str, Any] = {
        "requested_mode": backend_mode,
        "actual_backend": streamer.backend,
        "init_notes": streamer.init_notes,
        "is_true_vram_staging": bool(streamer.is_true_vram_staging),
        "layout": layout,
        "num_drives": len(slab_paths),
        "results": {},
    }
    try:
        streamer.attach_slabs(
            paths=slab_paths,
            layout=layout,
            slot_stride=record_bytes,
            num_experts_total=num_slab_experts,
            drive_weights=None,
            auto_calibrate=True,
        )
        streamer.set_split_max_experts(6)
        stats0 = streamer.get_stats()
        info["drive_bw_mbps"] = [round(float(x), 1) for x in stats0.get("drive_bw_mbps", [])]
        info["attach_ms"] = round((time.perf_counter() - t_init0) * 1000.0, 1)

        import torch
        max_k = max(k_values)
        host_buf = torch.empty(max_k * record_bytes, dtype=torch.uint8, pin_memory=True)
        host_ptr = host_buf.data_ptr()

        rng = random.Random(2026)
        for k in k_values:
            if k > num_slab_experts:
                continue
            lat_ms: list[float] = []
            # 2 warmups (OS metadata/driver queue warmup only; unbuffered I/O still reads NAND)
            for w in range(2 + iters):
                eids = rng.sample(range(num_slab_experts), k)
                t0 = time.perf_counter()
                streamer.read_experts_raw(
                    global_eids=eids,
                    dst_host_ptr=host_ptr,
                    dst_gpu_ptr=0,
                    cuda_stream=0,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if w >= 2:
                    lat_ms.append(dt_ms)
            lat_ms.sort()
            med_ms = lat_ms[len(lat_ms) // 2]
            p90_ms = lat_ms[min(len(lat_ms) - 1, int(0.9 * len(lat_ms)))]
            bytes_k = k * record_bytes
            bw_gbps = (bytes_k / 1e9) / max(med_ms / 1000.0, 1e-6)
            info["results"][str(k)] = {
                "k": k,
                "bytes_mib": round(bytes_k / (1024**2), 2),
                "median_ms": round(med_ms, 3),
                "p90_ms": round(p90_ms, 3),
                "ms_per_expert": round(med_ms / k, 3),
                "effective_gbps": round(bw_gbps, 2),
            }
    except Exception as exc:
        info["error"] = str(exc)
    finally:
        try:
            streamer.close()
        except Exception:
            pass
    return info


def _zipf_tail_miss_prob(num_total: int, num_cached: int, alpha: float) -> float:
    """Fraction of routed expert accesses that miss a cache holding the hottest `num_cached` experts."""
    if num_cached >= num_total:
        return 0.0
    if num_cached <= 0:
        return 1.0
    # Continuous approximation for Zipf(alpha) over [1..N]: fast and accurate for N >= 100
    if abs(alpha - 1.0) < 1e-4:
        return math.log(num_total / num_cached) / math.log(num_total)
    p = 1.0 - alpha
    return (num_total**p - num_cached**p) / (num_total**p - 1.0)


def _solve_ssd_curve(
    bw_gbps: float,
    base_lat_ms: float,
    h2d_gbps: float,
    record_bytes: int,
    total_experts: int,
    num_moe_layers: int,
    topk_per_layer: int,
    base_step_ms: float,
    t_overlap_ms: float,
    zipf_alpha: float,
    ram_cache_gib: float,
    vram_cache_gib: float,
    tok_per_step: float,
) -> dict[str, Any]:
    expert_gib = record_bytes / (1024**3)
    vram_experts = int(min(total_experts, vram_cache_gib / expert_gib))
    ram_experts = int(min(total_experts - vram_experts, ram_cache_gib / expert_gib))
    total_mem_experts = vram_experts + ram_experts

    # Per-expert SSD fetch + H2D transfer cost
    ssd_ms_per_exp = (record_bytes / 1e9) / max(bw_gbps, 0.1) * 1000.0
    h2d_ms_per_exp = (record_bytes / 1e9) / max(h2d_gbps, 1.0) * 1000.0
    base_tok_s = tok_per_step / (base_step_ms / 1000.0)

    # Sweep SSD offload fraction 0%..100% (i.e. experts NOT resident in VRAM+RAM)
    curve: list[dict[str, Any]] = []
    thresholds: dict[str, dict[str, Any] | None] = {
        "zero_slowdown": None,
        "lt_5pct": None,
        "lt_10pct": None,
        "lt_25pct": None,
        "lt_50pct": None,
    }
    for pct in range(0, 101, 5):
        ssd_experts = int(round(total_experts * pct / 100.0))
        cached_experts = total_experts - ssd_experts
        # Miss probability per routed expert pick under Zipf(alpha)
        # Apply per-layer rank distribution across `num_moe_layers`
        per_layer_total = max(1, total_experts // num_moe_layers)
        per_layer_cached = max(0, min(per_layer_total, int(round(cached_experts / num_moe_layers))))
        p_miss = _zipf_tail_miss_prob(per_layer_total, per_layer_cached, zipf_alpha)
        # Expected cold SSD experts per MoE layer per decode step
        exp_miss_per_layer = topk_per_layer * p_miss
        # Expected SSD fetch time per layer (base launch latency only when expected misses > 0)
        if exp_miss_per_layer <= 1e-4:
            fetch_ms_layer = 0.0
            exposed_ms_layer = 0.0
        else:
            # Probability at least 1 miss in the layer: 1 - (1 - p_miss)^K
            p_any = 1.0 - (1.0 - p_miss) ** topk_per_layer
            fetch_ms_layer = p_any * base_lat_ms + exp_miss_per_layer * (ssd_ms_per_exp + h2d_ms_per_exp)
            exposed_ms_layer = max(0.0, fetch_ms_layer - p_any * t_overlap_ms)

        added_step_ms = exposed_ms_layer * num_moe_layers
        pred_step_ms = base_step_ms + added_step_ms
        slowdown_pct = (pred_step_ms / base_step_ms - 1.0) * 100.0
        pred_tok_s = tok_per_step / (pred_step_ms / 1000.0)
        pt = {
            "ssd_pct": pct,
            "ssd_experts": ssd_experts,
            "ssd_gib": round(ssd_experts * expert_gib, 2),
            "cached_experts": cached_experts,
            "cached_gib": round(cached_experts * expert_gib, 2),
            "miss_prob_pct": round(p_miss * 100.0, 3),
            "exp_misses_per_step": round(exp_miss_per_layer * num_moe_layers, 2),
            "exposed_io_ms_per_step": round(added_step_ms, 3),
            "pred_step_ms": round(pred_step_ms, 2),
            "slowdown_pct": round(slowdown_pct, 1),
            "pred_tok_s": round(pred_tok_s, 1),
        }
        curve.append(pt)
        if slowdown_pct <= 0.1:
            thresholds["zero_slowdown"] = pt
        if slowdown_pct <= 5.0:
            thresholds["lt_5pct"] = pt
        if slowdown_pct <= 10.0:
            thresholds["lt_10pct"] = pt
        if slowdown_pct <= 25.0:
            thresholds["lt_25pct"] = pt
        if slowdown_pct <= 50.0:
            thresholds["lt_50pct"] = pt

    # Analytic exact zero-slowdown limit per layer
    max_exp_hidden_per_layer = max(0.0, (t_overlap_ms - base_lat_ms) / max(ssd_ms_per_exp + h2d_ms_per_exp, 1e-6))
    return {
        "model_assumptions": {
            "num_moe_layers": num_moe_layers,
            "total_experts": total_experts,
            "record_bytes": record_bytes,
            "expert_mib": round(record_bytes / (1024**2), 4),
            "total_experts_gib": round(total_experts * expert_gib, 2),
            "topk_per_layer": topk_per_layer,
            "base_step_ms": base_step_ms,
            "base_tok_s": round(base_tok_s, 1),
            "t_overlap_ms_per_layer": t_overlap_ms,
            "zipf_alpha": zipf_alpha,
            "effective_ssd_bw_gbps": round(bw_gbps, 2),
            "ssd_base_latency_ms": round(base_lat_ms, 3),
            "h2d_pinned_gbps": round(h2d_gbps, 2),
            "vram_cache_gib": vram_cache_gib,
            "ram_cache_gib": ram_cache_gib,
            "total_mem_experts": total_mem_experts,
            "max_experts_hidden_per_layer_overlap": round(max_exp_hidden_per_layer, 3),
        },
        "thresholds": thresholds,
        "curve": curve,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NVMe SSD Expert Limit & DirectStorage/DirectIO Calibrator")
    ap.add_argument("--drives", default="O;C;D", help="Semicolon-separated drive letters to benchmark")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index for H2D benchmark")
    ap.add_argument("--num-experts", type=int, default=64, help="Temp slab experts per drive (64 x 3.1875 MiB = 204 MiB)")
    ap.add_argument("--record-bytes", type=int, default=DEFAULT_RECORD_BYTES)
    ap.add_argument("--io-threads", type=int, default=6)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--zipf-alpha", type=float, default=1.18, help="MoE routing skew (typical 1.15-1.25)")
    ap.add_argument("--vram-cache-gib", type=float, default=12.0)
    ap.add_argument("--ram-cache-gib", type=float, default=32.0)
    ap.add_argument("--t-overlap-ms", type=float, default=0.14, help="Async compute overlap window per MoE layer (ms)")
    ap.add_argument("--base-step-ms", type=float, default=DEFAULT_BASE_STEP_MS)
    ap.add_argument("--tok-per-step", type=float, default=2.26, help="MTP avg accepted tokens/step (BS=1 non-greedy)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "ssd_expert_limit_report.json"))
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    import torch
    import vllm._expert_direct_C as exp_c

    drives = [d.strip().rstrip(":\\").upper() for d in args.drives.split(";") if d.strip()]
    k_values = [1, 2, 4, 6, 8, 10, 16, 32]
    print(f"=== Aiko SSD Expert Offload Limit Calibrator (drives={drives}) ===")
    print(f"  Expert record size: {args.record_bytes} B ({args.record_bytes / (1024**2):.4f} MiB) | Temp slab: {args.num_experts} experts/drive ({args.num_experts * args.record_bytes / (1024**2):.1f} MiB)")

    nvme_topo = _query_windows_nvme_topology(drives)
    print("  Windows NVMe Topology:")
    for item in nvme_topo:
        warn = ""
        w = item.get("pcie_link_width")
        bus = str(item.get("bus_type", ""))
        if bus and "NVMe" not in bus:
            warn = " [WARN: non-NVMe bus!]"
        elif isinstance(w, int) and 0 < w < 4:
            warn = f" [WARN: narrow PCIe x{w} link!]"
        print(f"    {item.get('drive')}: {item.get('model')} ({bus}, {item.get('size_gb')} GB, {item.get('free_gb')} GB free, PCIe Gen{item.get('pcie_link_speed')} x{w}){warn}")

    # Measure H2D pinned BW on GPU
    dev = torch.device("cuda:0")
    nbytes = 128 * 1024 * 1024
    host_p = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    gpu_p = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    gpu_p.copy_(host_p, non_blocking=False)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(4):
        gpu_p.copy_(host_p, non_blocking=True)
    e.record()
    torch.cuda.synchronize()
    h2d_gbps = round((4 * nbytes / 1e9) / max(s.elapsed_time(e) / 1000.0, 1e-6), 2)
    print(f"  GPU pinned H2D BW: {h2d_gbps} GB/s")
    del host_p, gpu_p
    torch.cuda.empty_cache()

    temp_dirs: list[Path] = []
    temp_files: dict[str, str] = {}
    single_results: dict[str, dict[str, Any]] = {}
    multi_results: dict[str, Any] = {}

    try:
        # 1. Create temp slab files
        for dl in drives:
            td = Path(f"{dl}:\\_aiko_ssd_bench_tmp_{os.getpid()}")
            tf = td / "slab.bin"
            temp_dirs.append(td)
            print(f"  Creating temp slab on {dl}:\\ ({tf})...")
            _create_temp_slab(tf, args.num_experts, args.record_bytes)
            temp_files[dl] = str(tf)

        # 2. Benchmark each individual drive across Direct I/O (ioring_mt) & DirectStorage (dstorage_mem, dstorage_gpu)
        for dl in drives:
            print(f"\n  --- Drive {dl}:\\ ---")
            single_results[dl] = {}
            for mode in ("ioring_mt", "dstorage_mem", "dstorage_gpu"):
                res = _bench_backend_on_paths(
                    exp_c, mode, [temp_files[dl]], "single",
                    args.record_bytes, args.num_experts, k_values,
                    args.io_threads, args.device, args.iters,
                )
                single_results[dl][mode] = res
                actual = res.get("actual_backend")
                r_str = ", ".join(
                    f"K={k}:{v['effective_gbps']:.2f}GB/s({v['median_ms']:.2f}ms)"
                    for k, v in res.get("results", {}).items()
                )
                note = f" [{res['init_notes'].strip()}]" if res.get("init_notes") else ""
                print(f"    {mode:12} -> {actual:12} | {r_str}{note}")

        # 3. Multi-drive mirrored (all drives) & dual Samsung Gen5 (C+D)
        if len(drives) >= 2:
            all_paths = [temp_files[d] for d in drives]
            print(f"\n  --- Multi-Drive Mirrored ({'+'.join(drives)}) ---")
            for mode in ("ioring_mt", "dstorage_mem"):
                key = f"mirrored_{'_'.join(drives)}_{mode}"
                res = _bench_backend_on_paths(
                    exp_c, mode, all_paths, "mirrored",
                    args.record_bytes, args.num_experts, k_values,
                    args.io_threads, args.device, args.iters,
                )
                multi_results[key] = res
                r_str = ", ".join(
                    f"K={k}:{v['effective_gbps']:.2f}GB/s({v['median_ms']:.2f}ms)"
                    for k, v in res.get("results", {}).items()
                )
                print(f"    {mode:12} -> {res.get('actual_backend'):12} | {r_str}")

        if "C" in temp_files and "D" in temp_files:
            print(f"\n  --- Dual Gen5 Mirrored (C+D) ---")
            for mode in ("ioring_mt", "dstorage_mem"):
                key = f"mirrored_C_D_{mode}"
                res = _bench_backend_on_paths(
                    exp_c, mode, [temp_files["C"], temp_files["D"]], "mirrored",
                    args.record_bytes, args.num_experts, k_values,
                    args.io_threads, args.device, args.iters,
                )
                multi_results[key] = res
                r_str = ", ".join(
                    f"K={k}:{v['effective_gbps']:.2f}GB/s({v['median_ms']:.2f}ms)"
                    for k, v in res.get("results", {}).items()
                )
                print(f"    {mode:12} -> {res.get('actual_backend'):12} | {r_str}")
    finally:
        for td in temp_dirs:
            try:
                if td.exists():
                    shutil.rmtree(td, ignore_errors=True)
            except Exception:
                pass
        print("\n  Cleaned up all temporary SSD slab files.")

    # 4. Fit saturation curves & compute expert offload limits for best single & multi configs
    def _extract_bw_and_lat(res: dict[str, Any]) -> tuple[float, float, int]:
        pts = res.get("results", {})
        if not pts:
            return 0.0, 1.0, 1
        peak_k = max(pts.values(), key=lambda x: x["effective_gbps"])
        k1 = pts.get("1")
        bw = float(peak_k["effective_gbps"])
        if k1:
            t_xfer = (args.record_bytes / 1e9) / max(bw, 0.1) * 1000.0
            base_lat = max(0.01, float(k1["median_ms"]) - t_xfer)
        else:
            base_lat = 0.05
        return bw, base_lat, int(peak_k["k"])

    models: dict[str, Any] = {}
    for dl, by_mode in single_results.items():
        # Pick fastest valid backend for this drive
        best_mode, best_res = max(
            by_mode.items(),
            key=lambda kv: max((v["effective_gbps"] for v in kv[1].get("results", {}).values()), default=0.0),
        )
        bw, lat, sat_k = _extract_bw_and_lat(best_res)
        if bw > 0:
            sol = _solve_ssd_curve(
                bw_gbps=bw, base_lat_ms=lat, h2d_gbps=h2d_gbps,
                record_bytes=args.record_bytes, total_experts=DEFAULT_TOTAL_EXPERTS,
                num_moe_layers=DEFAULT_NUM_MOE_LAYERS, topk_per_layer=DEFAULT_TOPK_PER_LAYER,
                base_step_ms=args.base_step_ms, t_overlap_ms=args.t_overlap_ms,
                zipf_alpha=args.zipf_alpha, ram_cache_gib=args.ram_cache_gib,
                vram_cache_gib=args.vram_cache_gib, tok_per_step=args.tok_per_step,
            )
            sol["best_backend"] = best_mode
            sol["saturation_cliff_k"] = sat_k
            models[f"single_{dl}"] = sol

    for key, res in multi_results.items():
        bw, lat, sat_k = _extract_bw_and_lat(res)
        if bw > 0:
            sol = _solve_ssd_curve(
                bw_gbps=bw, base_lat_ms=lat, h2d_gbps=h2d_gbps,
                record_bytes=args.record_bytes, total_experts=DEFAULT_TOTAL_EXPERTS,
                num_moe_layers=DEFAULT_NUM_MOE_LAYERS, topk_per_layer=DEFAULT_TOPK_PER_LAYER,
                base_step_ms=args.base_step_ms, t_overlap_ms=args.t_overlap_ms,
                zipf_alpha=args.zipf_alpha, ram_cache_gib=args.ram_cache_gib,
                vram_cache_gib=args.vram_cache_gib, tok_per_step=args.tok_per_step,
            )
            sol["best_backend"] = res.get("actual_backend")
            sol["saturation_cliff_k"] = sat_k
            models[key] = sol

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": platform.node(),
        "record_bytes": args.record_bytes,
        "h2d_pinned_gbps": h2d_gbps,
        "nvme_topology": nvme_topo,
        "single_drive_benchmarks": single_results,
        "multi_drive_benchmarks": multi_results,
        "expert_limit_models": models,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Report saved to {out_path} ===")
    for name, m in models.items():
        th = m["thresholds"]
        print(
            f"  {name:34} | peak={m['model_assumptions']['effective_ssd_bw_gbps']:5.2f} GB/s "
            f"(sat K={m['saturation_cliff_k']:2}) | "
            f"0%={th['zero_slowdown']['ssd_pct'] if th['zero_slowdown'] else 0:2}% "
            f"<5%={th['lt_5pct']['ssd_pct'] if th['lt_5pct'] else 0:2}% "
            f"<10%={th['lt_10pct']['ssd_pct'] if th['lt_10pct'] else 0:2}% "
            f"<25%={th['lt_25pct']['ssd_pct'] if th['lt_25pct'] else 0:2}% "
            f"<50%={th['lt_50pct']['ssd_pct'] if th['lt_50pct'] else 0:2}%"
        )


if __name__ == "__main__":
    main()
