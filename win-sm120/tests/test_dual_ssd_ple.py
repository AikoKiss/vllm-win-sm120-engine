# SPDX-License-Identifier: Apache-2.0
r"""Live Dual-Gen5 SSD DirectStorage 1.4 / IoRing PLE Benchmark & Bit-Exact Verification.

Tests Single Gen5 (C:\) vs Dual Gen5 Striped (C:\ + D:\) vs Dual Gen5 Mirrored Hedged
(C:\ + D:\) + Pinned C++ Hot-Row Cache + Async Layer 0-1 Overlap on real NVMe hardware.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from vllm.models.qwen4_exp.nvidia.ple_direct_storage import (
    DirectStoragePLEBackend,
    SECTOR_SIZE,
    SLAB_DATA,
    SLAB_MANIFEST,
)

# 131,072 rows * 4096 B = 512 MiB per full slab (large enough for realistic random NVMe seeks
# while fast to build and clean up on C:\ and D:\)
NUM_ROWS = 131_072
WEIGHT_BYTES = 1024
SCALE_OFFSET = 1024
SCALE_BYTES = 64
REC_BYTES = SCALE_OFFSET + SCALE_BYTES  # 1088 B
SLOT_STRIDE = SECTOR_SIZE  # 4096 B

TMP_C = Path(r"C:\_vllm_ple_bench_c")
TMP_D = Path(r"D:\_vllm_ple_bench_d")


def make_expected_records(row_ids: np.ndarray) -> np.ndarray:
    """Deterministic verifiable byte pattern [N, REC_BYTES] for any array of row_ids."""
    r = np.asarray(row_ids, dtype=np.uint64)
    n = r.shape[0]
    out = np.empty((n, REC_BYTES), dtype=np.uint8)
    # Fill using fast 64-bit mixing pattern: word j of row r = (r * 0x9E3779B97F4A7C15 + j)
    words_per_rec = REC_BYTES // 8
    j = np.arange(words_per_rec, dtype=np.uint64)[None, :]
    vals = (r[:, None] * np.uint64(0x9E3779B97F4A7C15)) ^ (j * np.uint64(0xBF58476D1CE4E5B9))
    vals = vals ^ (vals >> np.uint64(31))
    out_u64 = out.view(np.uint64)
    out_u64[:] = vals
    return out


def build_test_slabs() -> tuple[Path, list[Path], list[Path]]:
    """Build Single (C:), Dual Striped (C:+D:), and Dual Mirrored (C:+D:) slabs."""
    single_dir = TMP_C / "single"
    striped_dirs = [TMP_C / "striped", TMP_D / "striped"]
    mirrored_dirs = [TMP_C / "mirrored", TMP_D / "mirrored"]
    for d in [single_dir, *striped_dirs, *mirrored_dirs]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"Building 4KB-aligned PLE test slabs ({NUM_ROWS:,} rows x {SLOT_STRIDE} B = "
        f"{NUM_ROWS * SLOT_STRIDE / (1024**2):.0f} MiB full slab) on C:\\ and D:\\ ..."
    )
    t0 = time.perf_counter()
    chunk = 16_384  # 64 MiB chunks
    buf = np.zeros((chunk, SLOT_STRIDE), dtype=np.uint8)

    f_single = open(single_dir / SLAB_DATA, "wb")
    f_mir0 = open(mirrored_dirs[0] / SLAB_DATA, "wb")
    f_mir1 = open(mirrored_dirs[1] / SLAB_DATA, "wb")
    f_str0 = open(striped_dirs[0] / "ple_slab_shard0.bin", "wb")
    f_str1 = open(striped_dirs[1] / "ple_slab_shard1.bin", "wb")
    try:
        for start in range(0, NUM_ROWS, chunk):
            end = min(start + chunk, NUM_ROWS)
            cnt = end - start
            rids = np.arange(start, end, dtype=np.uint64)
            view = buf[:cnt]
            view.fill(0)
            view[:, :REC_BYTES] = make_expected_records(rids)
            raw = view.tobytes()
            f_single.write(raw)
            f_mir0.write(raw)
            f_mir1.write(raw)
            f_str0.write(np.ascontiguousarray(view[0::2]).tobytes())
            f_str1.write(np.ascontiguousarray(view[1::2]).tobytes())
    finally:
        for f in (f_single, f_mir0, f_mir1, f_str0, f_str1):
            f.flush()
            os.fsync(f.fileno())
            f.close()

    base_meta = {
        "format": "vllm-win-ple-direct-slab/2",
        "num_rows": NUM_ROWS,
        "weight_bytes": WEIGHT_BYTES,
        "scale_offset_bytes": SCALE_OFFSET,
        "scale_bytes": SCALE_BYTES,
        "slot_stride_bytes": SLOT_STRIDE,
        "sector_aligned": True,
    }
    (single_dir / SLAB_MANIFEST).write_text(
        json.dumps({**base_meta, "layout": "single", "num_shards": 1, "shard_index": 0, "data_file": SLAB_DATA}, indent=2),
        encoding="utf-8",
    )
    for d in mirrored_dirs:
        (d / SLAB_MANIFEST).write_text(
            json.dumps({**base_meta, "layout": "mirrored", "num_shards": 1, "shard_index": 0, "data_file": SLAB_DATA}, indent=2),
            encoding="utf-8",
        )
    for idx, d in enumerate(striped_dirs):
        (d / SLAB_MANIFEST).write_text(
            json.dumps(
                {
                    **base_meta,
                    "layout": "striped",
                    "num_shards": 2,
                    "shard_index": idx,
                    "data_file": f"ple_slab_shard{idx}.bin",
                    "local_rows": NUM_ROWS // 2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Slabs created & fsync'd in {time.perf_counter() - t0:.2f}s. Waiting 2s for NVMe SLC write-commit settle...\n")
    time.sleep(2.0)
    return single_dir, striped_dirs, mirrored_dirs


def verify_bit_exact(
    label: str,
    be: DirectStoragePLEBackend,
    row_ids: np.ndarray,
    *,
    hedge_delay_us: int | None = None,
    use_async: bool = False,
) -> None:
    n = int(row_ids.shape[0])
    dst_gpu = torch.empty((n, REC_BYTES), dtype=torch.uint8, device="cuda:0")
    stream = torch.cuda.current_stream()
    if use_async:
        be.start_async_slab_read(
            row_ids,
            dst_gpu_u8=dst_gpu,
            cuda_stream=stream.cuda_stream,
            hedge_delay_us=hedge_delay_us,
        )
        be.wait_async_slab_read()
    else:
        be.read_slab_rows_direct_to_gpu(
            row_ids,
            dst_gpu,
            cuda_stream=stream.cuda_stream,
            hedge_delay_us=hedge_delay_us,
        )
    torch.cuda.synchronize()
    got = dst_gpu.cpu().numpy()
    exp = make_expected_records(row_ids)
    if not np.array_equal(got, exp):
        bad = np.where(np.any(got != exp, axis=1))[0]
        raise AssertionError(
            f"[{label}] BIT-EXACT MISMATCH on {len(bad)}/{n} rows! First bad idx={bad[0]} row_id={row_ids[bad[0]]}"
        )


def bench_decode(
    label: str,
    mode: str,
    dirs: list[Path],
    batch_size: int,
    iters: int = 200,
    hedge_delay_us: int = 0,
    hot_cache_mb: int = 0,
    zipf_hot_frac: float = 0.0,
) -> dict[str, float]:
    be = DirectStoragePLEBackend(
        cuda_device=0,
        mode=mode,
        hot_cache_mb=hot_cache_mb,
        hedge_delay_us=hedge_delay_us,
    )
    assert be.attach_slab(dirs, NUM_ROWS), f"Failed to attach {dirs}"
    dst_gpu = torch.empty((batch_size, REC_BYTES), dtype=torch.uint8, device="cuda:0")
    stream = torch.cuda.current_stream()
    rng = np.random.default_rng(12345 + batch_size)

    # Pre-generate non-repeating cold row batches (or Zipfian hot+cold batches)
    if zipf_hot_frac > 0.0:
        # 4096 hot rows (fits in 16 MiB cache) sampled with probability zipf_hot_frac
        hot_pool = np.arange(0, 4096, dtype=np.int64)
        # Warm up the hot pool into the cache first
        for s in range(0, len(hot_pool), 256):
            tmp_gpu = torch.empty((256, REC_BYTES), dtype=torch.uint8, device="cuda:0")
            be.read_slab_rows_direct_to_gpu(hot_pool[s : s + 256], tmp_gpu, stream.cuda_stream)
        torch.cuda.synchronize()
        batches = []
        for _ in range(iters):
            n_hot = int(round(batch_size * zipf_hot_frac))
            n_cold = batch_size - n_hot
            h = rng.choice(hot_pool, size=n_hot, replace=False)
            c = rng.integers(4096, NUM_ROWS, size=n_cold, dtype=np.int64)
            b = np.concatenate([h, c])
            rng.shuffle(b)
            batches.append(b)
    else:
        # Completely unique random cold rows across all iterations!
        perm = rng.permutation(NUM_ROWS).astype(np.int64)
        batches = [perm[i * batch_size : (i + 1) * batch_size] for i in range(iters)]

    # 5 warmup steps
    for w in range(5):
        be.read_slab_rows_direct_to_gpu(
            rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64),
            dst_gpu,
            stream.cuda_stream,
        )
    torch.cuda.synchronize()
    pre_stats = be.get_stats()

    lat_us: list[float] = []
    for b in batches:
        t0 = time.perf_counter()
        be.read_slab_rows_direct_to_gpu(b, dst_gpu, stream.cuda_stream)
        torch.cuda.synchronize()
        lat_us.append((time.perf_counter() - t0) * 1e6)

    stats = be.get_stats()
    be.close()
    arr = np.array(lat_us, dtype=np.float64)
    res = {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "channels": stats["num_channels"],
        "cache_hits": stats["hot_cache_hits"] - pre_stats["hot_cache_hits"],
        "cache_misses": stats["hot_cache_misses"] - pre_stats["hot_cache_misses"],
        "wins_primary": stats["hedged_wins_primary"] - pre_stats["hedged_wins_primary"],
        "wins_mirror": stats["hedged_wins_mirror"] - pre_stats["hedged_wins_mirror"],
    }
    extra = ""
    if res["wins_primary"] + res["wins_mirror"] > 0:
        extra += f" | hedge wins P/M={res['wins_primary']}/{res['wins_mirror']}"
    if res["cache_hits"] + res["cache_misses"] > 0:
        hr = 100.0 * res["cache_hits"] / (res["cache_hits"] + res["cache_misses"])
        extra += f" | cache_hit={hr:.1f}%"
    print(
        f"  {label:<44s} ch={res['channels']} | p50={res['p50']:6.1f} us  p95={res['p95']:6.1f} us  p99={res['p99']:6.1f} us{extra}"
    )
    return res


def bench_prefill(
    label: str,
    mode: str,
    dirs: list[Path],
    batch_size: int = 4096,
    iters: int = 12,
) -> dict[str, float]:
    be = DirectStoragePLEBackend(cuda_device=0, mode=mode)
    assert be.attach_slab(dirs, NUM_ROWS)
    dst_gpu = torch.empty((batch_size, REC_BYTES), dtype=torch.uint8, device="cuda:0")
    stream = torch.cuda.current_stream()
    rng = np.random.default_rng(777)

    # Warmup
    be.read_slab_rows_direct_to_gpu(
        rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64),
        dst_gpu,
        stream.cuda_stream,
    )
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        rids = rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64)
        t0 = time.perf_counter()
        be.read_slab_rows_direct_to_gpu(rids, dst_gpu, stream.cuda_stream)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1e3)

    stats = be.get_stats()
    be.close()
    med_ms = float(np.median(times_ms))
    iops = batch_size / (med_ms / 1e3)
    gbps = (batch_size * SLOT_STRIDE) / (med_ms / 1e3) / (1024**3)
    print(
        f"  {label:<44s} ch={stats['num_channels']} | med={med_ms:6.2f} ms | {iops:9,.0f} 4K IOPS | {gbps:5.2f} GB/s"
    )
    return {"med_ms": med_ms, "iops": iops, "gbps": gbps}


def bench_async_overlap(mode: str, dirs: list[Path]) -> None:
    print(f"\n=== [5] Async Layer 0-1 GPU Compute Overlap Test ({mode}, Dual Gen5 Striped) ===")
    be = DirectStoragePLEBackend(cuda_device=0, mode=mode)
    assert be.attach_slab(dirs, NUM_ROWS)
    batch_size = 64
    dst_gpu = torch.empty((batch_size, REC_BYTES), dtype=torch.uint8, device="cuda:0")
    # Synthetic Layers 0-1 compute (~350-450 us on RTX PRO 6000, matching 2 transformer layers)
    a = torch.randn((512, 4096), dtype=torch.bfloat16, device="cuda:0")
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda:0")
    rng = np.random.default_rng(999)
    s_main = torch.cuda.current_stream()
    s_ple = torch.cuda.Stream(device="cuda:0")

    # Warmup
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()

    iters = 50
    serial_us = []
    overlap_us = []
    gpu_only_us = []
    for _ in range(iters):
        rids = rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64)
        t0 = time.perf_counter()
        for _k in range(6):
            c = a @ b
        torch.cuda.synchronize()
        gpu_only_us.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        be.read_slab_rows_direct_to_gpu(rids, dst_gpu, s_main.cuda_stream)
        for _k in range(6):
            c = a @ b
        torch.cuda.synchronize()
        serial_us.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        be.start_async_slab_read(rids, dst_gpu_u8=dst_gpu, cuda_stream=s_ple.cuda_stream)
        for _k in range(6):
            c = a @ b
        be.wait_async_slab_read()
        s_main.wait_stream(s_ple)
        torch.cuda.synchronize()
        overlap_us.append((time.perf_counter() - t0) * 1e6)

    be.close()
    g = float(np.median(gpu_only_us))
    s = float(np.median(serial_us))
    o = float(np.median(overlap_us))
    saved = max(0.0, s - o)
    pct_hidden = min(100.0, 100.0 * saved / max(1.0, s - g))
    print(f"  Synthetic Layers 0-1 GPU compute only : {g:6.1f} us")
    print(f"  Serial (PLE read -> Layers 0-1)       : {s:6.1f} us  (PLE stall = +{s - g:.1f} us)")
    print(f"  Async Overlapped (PLE || Layers 0-1)  : {o:6.1f} us  (PLE stall = +{max(0.0, o - g):.1f} us, {pct_hidden:.0f}% hidden!)")


def main() -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    single_dir, striped_dirs, mirrored_dirs = build_test_slabs()
    try:
        print("=== [1] 100% Bit-Exact Verification (All Modes, Layouts, Hot-Cache & Async) ===")
        rng = np.random.default_rng(42)
        for mode in ("ioring_mt", "dstorage_mem"):
            # Single
            be = DirectStoragePLEBackend(cuda_device=0, mode=mode)
            assert be.attach_slab([single_dir], NUM_ROWS)
            assert be.num_channels == 1
            verify_bit_exact(f"{mode}/single", be, rng.integers(0, NUM_ROWS, size=64, dtype=np.int64))
            be.close()

            # Dual Striped
            be = DirectStoragePLEBackend(cuda_device=0, mode=mode, hot_cache_mb=32)
            assert be.attach_slab(striped_dirs, NUM_ROWS)
            assert be.num_channels == 2, f"Expected 2 drive channels, got {be.num_channels}"
            rids = rng.integers(0, NUM_ROWS, size=64, dtype=np.int64)
            verify_bit_exact(f"{mode}/striped/cold", be, rids)
            verify_bit_exact(f"{mode}/striped/hot_hit", be, rids)
            stats = be.get_stats()
            assert stats["hot_cache_hits"] == 64 and stats["hot_cache_misses"] == 64, stats
            verify_bit_exact(f"{mode}/striped/async", be, rng.integers(0, NUM_ROWS, size=32, dtype=np.int64), use_async=True)
            be.close()

            # Dual Mirrored (immediate race, timed hedge, high-QD prefill 50/50)
            be = DirectStoragePLEBackend(cuda_device=0, mode=mode, hedge_delay_us=0)
            assert be.attach_slab(mirrored_dirs, NUM_ROWS)
            assert be.num_channels == 2
            verify_bit_exact(f"{mode}/mirrored/hedge0", be, rng.integers(0, NUM_ROWS, size=16, dtype=np.int64), hedge_delay_us=0)
            verify_bit_exact(f"{mode}/mirrored/hedge40", be, rng.integers(0, NUM_ROWS, size=32, dtype=np.int64), hedge_delay_us=40)
            verify_bit_exact(f"{mode}/mirrored/prefill512", be, rng.integers(0, NUM_ROWS, size=512, dtype=np.int64))
            for _ in range(12):
                verify_bit_exact(f"{mode}/mirrored/ring", be, rng.integers(0, NUM_ROWS, size=16, dtype=np.int64), hedge_delay_us=0)
            be.close()
            print(f"  [PASS] {mode}: single, dual-striped (2 ch), dual-mirrored (hedged + ring wrap + prefill), hot-cache, async -> 100% BIT-EXACT!")

        print("\n=== [2] Cold Decode Tail Latency (N=16 rows -> RTX PRO 6000 VRAM, 200 cold waves) ===")
        for mode in ("ioring_mt", "dstorage_mem"):
            bench_decode(f"{mode} | Single Gen5 (C:\\)", mode, [single_dir], batch_size=16)
            bench_decode(f"{mode} | Dual Gen5 Striped (C:+D:)", mode, striped_dirs, batch_size=16)
            bench_decode(f"{mode} | Dual Gen5 Mirrored Race (0us)", mode, mirrored_dirs, batch_size=16, hedge_delay_us=0)
            bench_decode(f"{mode} | Dual Gen5 Mirrored Hedge (40us)", mode, mirrored_dirs, batch_size=16, hedge_delay_us=40)

        print("\n=== [3] Cold MTP/Batch Decode Tail Latency (N=64 rows -> RTX PRO 6000 VRAM, 150 cold waves) ===")
        for mode in ("ioring_mt", "dstorage_mem"):
            bench_decode(f"{mode} | Single Gen5 (C:\\)", mode, [single_dir], batch_size=64, iters=150)
            bench_decode(f"{mode} | Dual Gen5 Striped (C:+D:)", mode, striped_dirs, batch_size=64, iters=150)
            bench_decode(f"{mode} | Dual Gen5 Mirrored Race (0us)", mode, mirrored_dirs, batch_size=64, iters=150, hedge_delay_us=0)
            bench_decode(f"{mode} | Dual Gen5 Mirrored Hedge (40us)", mode, mirrored_dirs, batch_size=64, iters=150, hedge_delay_us=40)

        print("\n=== [4] Zipfian Hot-Row Cache Decode (VirtualLock'd RAM, 85% & 100% Hit Rate, N=16) ===")
        bench_decode("ioring_mt | Dual Striped + 85% Hot Cache", "ioring_mt", striped_dirs, batch_size=16, iters=200, hot_cache_mb=64, zipf_hot_frac=0.85)
        bench_decode("ioring_mt | Dual Mirrored Race + 85% Hot", "ioring_mt", mirrored_dirs, batch_size=16, iters=200, hedge_delay_us=0, hot_cache_mb=64, zipf_hot_frac=0.85)
        bench_decode("ioring_mt | Dual Striped + 100% Hot Hit", "ioring_mt", striped_dirs, batch_size=16, iters=200, hot_cache_mb=64, zipf_hot_frac=1.0)

        bench_async_overlap("ioring_mt", striped_dirs)

        print("\n=== [6] Cold Prefill Random 4K IOPS (N=4,096 rows/batch -> RTX PRO 6000 VRAM) ===")
        for mode in ("ioring_mt", "dstorage_mem"):
            r1 = bench_prefill(f"{mode} | Single Gen5 (C:\\)", mode, [single_dir], batch_size=4096)
            r2 = bench_prefill(f"{mode} | Dual Gen5 Striped (C:+D:)", mode, striped_dirs, batch_size=4096)
            r3 = bench_prefill(f"{mode} | Dual Gen5 Mirrored (auto 50/50)", mode, mirrored_dirs, batch_size=4096)
            print(f"    -> {mode} Dual-SSD scaling: Striped={r2['iops']/r1['iops']:.2f}x, Mirrored={r3['iops']/r1['iops']:.2f}x")
    finally:
        gc.collect()
        for p in (TMP_C, TMP_D):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        print("\nCleaned up temporary benchmark slabs on C:\\ and D:\\.")


if __name__ == "__main__":
    main()
