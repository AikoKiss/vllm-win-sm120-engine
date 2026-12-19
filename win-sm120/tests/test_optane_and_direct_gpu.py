r"""Live All-Drives Zero-Copy Direct-to-GPU & DirectStorage 1.4 GPU PLE Benchmark.

Tests across:
  - Intel Optane P5801X 400GB (O:\)
  - Dual Samsung 9100 PRO 8TB Gen5 (C:\ + D:\) — Striped & Mirrored Hedged
  - Triple NVMe Striped (O:\ + C:\ + D:\) — 24 parallel NVMe queues
  - RTX PRO 6000 Blackwell (cuda:0, MCDM): Zero-Bounce Pre-Registered IoRing -> CUDA-Mapped GPU Tensor
  - RTX 5080 (cuda:1, WDDM): Native Hardware DirectStorage 1.4 FILE -> D3D12 VRAM -> CUDA External Semaphore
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

NUM_ROWS = 131_072  # 512 MiB full 4KB slab
WEIGHT_BYTES = 1024
SCALE_OFFSET = 1024
SCALE_BYTES = 64
REC_BYTES = SCALE_OFFSET + SCALE_BYTES  # 1088 B
SLOT_STRIDE = SECTOR_SIZE  # 4096 B

TMP_O = Path(r"O:\_vllm_ple_bench_o")
TMP_C = Path(r"C:\_vllm_ple_bench_c")
TMP_D = Path(r"D:\_vllm_ple_bench_d")


def make_expected_records(row_ids: np.ndarray) -> np.ndarray:
    r = np.asarray(row_ids, dtype=np.uint64)
    n = r.shape[0]
    out = np.empty((n, REC_BYTES), dtype=np.uint8)
    words = REC_BYTES // 8
    j = np.arange(words, dtype=np.uint64)[None, :]
    vals = (r[:, None] * np.uint64(0x9E3779B97F4A7C15)) ^ (j * np.uint64(0xBF58476D1CE4E5B9))
    vals = vals ^ (vals >> np.uint64(31))
    out.view(np.uint64)[:] = vals
    return out


def build_slabs():
    optane_dir = TMP_O / "single"
    single_c_dir = TMP_C / "single"
    striped_cd = [TMP_C / "striped2", TMP_D / "striped2"]
    mirrored_cd = [TMP_C / "mirrored2", TMP_D / "mirrored2"]
    striped_ocd = [TMP_O / "striped3", TMP_C / "striped3", TMP_D / "striped3"]

    for d in [optane_dir, single_c_dir, *striped_cd, *mirrored_cd, *striped_ocd]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"Building 4KB-aligned PLE slabs ({NUM_ROWS:,} rows x 4096 B = 512 MiB full slab) "
        f"on O:\\ (Optane), C:\\ (Gen5 #1), D:\\ (Gen5 #2)..."
    )
    t0 = time.perf_counter()
    chunk = 16_384
    buf = np.zeros((chunk, SLOT_STRIDE), dtype=np.uint8)

    files = {
        "o": open(optane_dir / SLAB_DATA, "wb"),
        "c": open(single_c_dir / SLAB_DATA, "wb"),
        "m0": open(mirrored_cd[0] / SLAB_DATA, "wb"),
        "m1": open(mirrored_cd[1] / SLAB_DATA, "wb"),
        "s2_0": open(striped_cd[0] / "ple_slab_shard0.bin", "wb"),
        "s2_1": open(striped_cd[1] / "ple_slab_shard1.bin", "wb"),
        "s3_0": open(striped_ocd[0] / "ple_slab_shard0.bin", "wb"),
        "s3_1": open(striped_ocd[1] / "ple_slab_shard1.bin", "wb"),
        "s3_2": open(striped_ocd[2] / "ple_slab_shard2.bin", "wb"),
    }
    try:
        for start in range(0, NUM_ROWS, chunk):
            end = min(start + chunk, NUM_ROWS)
            cnt = end - start
            rids = np.arange(start, end, dtype=np.uint64)
            view = buf[:cnt]
            view.fill(0)
            view[:, :REC_BYTES] = make_expected_records(rids)
            raw = view.tobytes()
            files["o"].write(raw)
            files["c"].write(raw)
            files["m0"].write(raw)
            files["m1"].write(raw)
            files["s2_0"].write(np.ascontiguousarray(view[0::2]).tobytes())
            files["s2_1"].write(np.ascontiguousarray(view[1::2]).tobytes())
            for d_idx, key in enumerate(("s3_0", "s3_1", "s3_2")):
                rem = (d_idx - (start % 3)) % 3
                sl = view[rem::3]
                if sl.shape[0] > 0:
                    files[key].write(np.ascontiguousarray(sl).tobytes())
    finally:
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()

    base = {
        "format": "vllm-win-ple-direct-slab/2",
        "num_rows": NUM_ROWS,
        "weight_bytes": WEIGHT_BYTES,
        "scale_offset_bytes": SCALE_OFFSET,
        "scale_bytes": SCALE_BYTES,
        "slot_stride_bytes": SLOT_STRIDE,
        "sector_aligned": True,
    }
    for d in (optane_dir, single_c_dir):
        (d / SLAB_MANIFEST).write_text(
            json.dumps({**base, "layout": "single", "num_shards": 1, "shard_index": 0, "data_file": SLAB_DATA}, indent=2)
        )
    for d in mirrored_cd:
        (d / SLAB_MANIFEST).write_text(
            json.dumps({**base, "layout": "mirrored", "num_shards": 1, "shard_index": 0, "data_file": SLAB_DATA}, indent=2)
        )
    for idx, d in enumerate(striped_cd):
        (d / SLAB_MANIFEST).write_text(
            json.dumps({**base, "layout": "striped", "num_shards": 2, "shard_index": idx, "data_file": f"ple_slab_shard{idx}.bin"}, indent=2)
        )
    for idx, d in enumerate(striped_ocd):
        (d / SLAB_MANIFEST).write_text(
            json.dumps({**base, "layout": "striped", "num_shards": 3, "shard_index": idx, "data_file": f"ple_slab_shard{idx}.bin"}, indent=2)
        )
    print(f"Slabs created & fsync'd in {time.perf_counter() - t0:.2f}s. Waiting 2s for NVMe SLC settle...\n")
    time.sleep(2.0)
    return optane_dir, single_c_dir, striped_cd, mirrored_cd, striped_ocd


def verify_zerocopy_gpu_gather(
    label: str,
    be: DirectStoragePLEBackend,
    row_ids: np.ndarray,
    cuda_device: int = 0,
    *,
    hedge_delay_us: int | None = None,
    use_async: bool = False,
) -> None:
    dev = torch.device(f"cuda:{cuda_device}")
    n = int(row_ids.shape[0])
    stream = torch.cuda.current_stream(dev)
    if use_async:
        gpu_slab, wb, so, sb = be.start_async_slab_read_zerocopy(
            row_ids, cuda_stream=stream.cuda_stream, hedge_delay_us=hedge_delay_us
        )
        be.wait_async_slab_read()
    else:
        gpu_slab, wb, so, sb = be.read_slab_rows_zerocopy(
            row_ids, cuda_stream=stream.cuda_stream, hedge_delay_us=hedge_delay_us
        )
    # GPU-side gather directly from zero-copy staging tensor into final weight & scale VRAM buffers
    inv = torch.arange(n, device=dev, dtype=torch.long)
    w_out = torch.empty((n, wb), dtype=torch.uint8, device=dev)
    s_out = torch.empty((n, sb), dtype=torch.uint8, device=dev)
    torch.index_select(gpu_slab[:, :wb], 0, inv, out=w_out)
    torch.index_select(gpu_slab[:, so : so + sb], 0, inv, out=s_out)
    torch.cuda.synchronize(dev)

    exp = make_expected_records(row_ids)
    got_w = w_out.cpu().numpy()
    got_s = s_out.cpu().numpy()
    if not (np.array_equal(got_w, exp[:, :wb]) and np.array_equal(got_s, exp[:, so : so + sb])):
        raise AssertionError(f"[{label}] BIT-EXACT MISMATCH!")


def bench_zerocopy_decode(
    label: str,
    mode: str,
    dirs: list[Path],
    batch_size: int,
    *,
    cuda_device: int = 0,
    iters: int = 200,
    hedge_delay_us: int = 40,
    hot_cache_mb: int = 0,
    zipf_hot_frac: float = 0.0,
) -> dict[str, float]:
    dev = torch.device(f"cuda:{cuda_device}")
    be = DirectStoragePLEBackend(
        cuda_device=cuda_device,
        mode=mode,
        staging_bytes=64 * 1024 * 1024,
        hot_cache_mb=hot_cache_mb,
        hedge_delay_us=hedge_delay_us,
    )
    assert be.attach_slab(dirs, NUM_ROWS)
    stream = torch.cuda.current_stream(dev)
    inv = torch.arange(batch_size, device=dev, dtype=torch.long)
    w_out = torch.empty((batch_size, WEIGHT_BYTES), dtype=torch.uint8, device=dev)
    s_out = torch.empty((batch_size, SCALE_BYTES), dtype=torch.uint8, device=dev)
    rng = np.random.default_rng(1001 + batch_size)

    if zipf_hot_frac > 0.0:
        hot_pool = np.arange(0, 4096, dtype=np.int64)
        for s in range(0, len(hot_pool), 256):
            be.read_slab_rows_zerocopy(hot_pool[s : s + 256], stream.cuda_stream)
        torch.cuda.synchronize(dev)
        batches = []
        for _ in range(iters):
            nh = int(round(batch_size * zipf_hot_frac))
            nc = batch_size - nh
            b = np.concatenate([rng.choice(hot_pool, size=nh, replace=False), rng.integers(4096, NUM_ROWS, size=nc, dtype=np.int64)])
            rng.shuffle(b)
            batches.append(b)
    else:
        perm = rng.permutation(NUM_ROWS).astype(np.int64)
        batches = [perm[i * batch_size : (i + 1) * batch_size] for i in range(iters)]

    for _ in range(5):
        g, wb, so, sb = be.read_slab_rows_zerocopy(
            rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64), stream.cuda_stream
        )
        torch.index_select(g[:, :wb], 0, inv, out=w_out)
        torch.index_select(g[:, so : so + sb], 0, inv, out=s_out)
    torch.cuda.synchronize(dev)
    pre = be.get_stats()

    cpu_us, tot_us = [], []
    for b in batches:
        t0 = time.perf_counter()
        g, wb, so, sb = be.read_slab_rows_zerocopy(b, stream.cuda_stream)
        torch.index_select(g[:, :wb], 0, inv, out=w_out)
        torch.index_select(g[:, so : so + sb], 0, inv, out=s_out)
        t1 = time.perf_counter()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        cpu_us.append((t1 - t0) * 1e6)
        tot_us.append((t2 - t0) * 1e6)

    st = be.get_stats()
    be.close()
    ca, ta = np.array(cpu_us), np.array(tot_us)
    extra = ""
    h_hits = st["hot_cache_hits"] - pre["hot_cache_hits"]
    h_miss = st["hot_cache_misses"] - pre["hot_cache_misses"]
    if h_hits + h_miss > 0:
        extra += f" | hit={100.0 * h_hits / (h_hits + h_miss):.1f}%"
    wp = st["hedged_wins_primary"] - pre["hedged_wins_primary"]
    wm = st["hedged_wins_mirror"] - pre["hedged_wins_mirror"]
    if wp + wm > 0:
        extra += f" | hedge P/M={wp}/{wm}"
    print(
        f"  {label:<44s} ch={st['num_channels']} | CPU={np.percentile(ca,50):5.1f} us | "
        f"GPU_ready p50={np.percentile(ta,50):5.1f} us  p95={np.percentile(ta,95):5.1f} us  p99={np.percentile(ta,99):5.1f} us{extra}"
    )
    return {"p50": float(np.percentile(ta, 50)), "p99": float(np.percentile(ta, 99)), "cpu_p50": float(np.percentile(ca, 50))}


def bench_zerocopy_prefill(
    label: str,
    mode: str,
    dirs: list[Path],
    batch_size: int = 4096,
    *,
    cuda_device: int = 0,
    iters: int = 12,
) -> dict[str, float]:
    dev = torch.device(f"cuda:{cuda_device}")
    be = DirectStoragePLEBackend(
        cuda_device=cuda_device,
        mode=mode,
        staging_bytes=64 * 1024 * 1024,
    )
    assert be.attach_slab(dirs, NUM_ROWS)
    stream = torch.cuda.current_stream(dev)
    inv = torch.arange(batch_size, device=dev, dtype=torch.long)
    w_out = torch.empty((batch_size, WEIGHT_BYTES), dtype=torch.uint8, device=dev)
    s_out = torch.empty((batch_size, SCALE_BYTES), dtype=torch.uint8, device=dev)
    rng = np.random.default_rng(777)

    # Warmup
    g, wb, so, sb = be.read_slab_rows_zerocopy(
        rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64), stream.cuda_stream
    )
    torch.index_select(g[:, :wb], 0, inv, out=w_out)
    torch.index_select(g[:, so : so + sb], 0, inv, out=s_out)
    torch.cuda.synchronize(dev)

    cpu_ms, tot_ms = [], []
    for _ in range(iters):
        rids = rng.integers(0, NUM_ROWS, size=batch_size, dtype=np.int64)
        t0 = time.perf_counter()
        g, wb, so, sb = be.read_slab_rows_zerocopy(rids, stream.cuda_stream)
        torch.index_select(g[:, :wb], 0, inv, out=w_out)
        torch.index_select(g[:, so : so + sb], 0, inv, out=s_out)
        t1 = time.perf_counter()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        cpu_ms.append((t1 - t0) * 1e3)
        tot_ms.append((t2 - t0) * 1e3)

    st = be.get_stats()
    be.close()
    med_ms = float(np.median(tot_ms))
    med_cpu = float(np.median(cpu_ms))
    iops = batch_size / (med_ms / 1e3)
    gbps = (batch_size * SLOT_STRIDE) / (med_ms / 1e3) / (1024**3)
    print(
        f"  {label:<44s} ch={st['num_channels']} | CPU={med_cpu:5.2f} ms | "
        f"GPU_ready={med_ms:5.2f} ms | {iops:9,.0f} 4K IOPS | {gbps:5.2f} GB/s"
    )
    return {"med_ms": med_ms, "iops": iops, "gbps": gbps}


def main() -> None:
    print(f"GPU 0: {torch.cuda.get_device_name(0)}")
    if torch.cuda.device_count() > 1:
        print(f"GPU 1: {torch.cuda.get_device_name(1)}")
    optane_dir, single_c_dir, striped_cd, mirrored_cd, striped_ocd = build_slabs()
    try:
        rng = np.random.default_rng(42)
        print("=== [1] 100% Bit-Exact Zero-Copy GPU Gather Verification ===")
        for label, dirs, mode, dev, h_us in [
            ("cuda:0 ioring_mt | Optane O:", [optane_dir], "ioring_mt", 0, 0),
            ("cuda:0 ioring_mt | Dual Gen5 Striped", striped_cd, "ioring_mt", 0, 0),
            ("cuda:0 ioring_mt | Dual Gen5 Mirrored 40us", mirrored_cd, "ioring_mt", 0, 40),
            ("cuda:0 ioring_mt | Triple NVMe O:+C:+D:", striped_ocd, "ioring_mt", 0, 0),
            ("cuda:0 direct_gpu (auto MCDM fallback)", striped_cd, "direct_gpu", 0, 0),
            ("cuda:1 dstorage_gpu | Optane O: (TRUE VRAM)", [optane_dir], "dstorage_gpu", 1, 0),
            ("cuda:1 dstorage_gpu | Dual Gen5 Striped", striped_cd, "dstorage_gpu", 1, 0),
            ("cuda:1 dstorage_gpu | Triple NVMe O:+C:+D:", striped_ocd, "dstorage_gpu", 1, 0),
        ]:
            be = DirectStoragePLEBackend(cuda_device=dev, mode=mode, hot_cache_mb=32 if mode == "ioring_mt" else 0, hedge_delay_us=h_us)
            assert be.attach_slab(dirs, NUM_ROWS), f"attach failed for {label}"
            verify_zerocopy_gpu_gather(label, be, rng.integers(0, NUM_ROWS, size=64, dtype=np.int64), cuda_device=dev)
            if mode == "ioring_mt":
                verify_zerocopy_gpu_gather(label + "/async", be, rng.integers(0, NUM_ROWS, size=32, dtype=np.int64), cuda_device=dev, use_async=True)
            print(f"  [PASS] {label:<44s} backend={be.backend:<12s} true_vram={str(be.is_true_vram_staging):<5s} ch={be.num_channels}")
            be.close()

        print("\n=== [2] Cold Decode N=16 -> RTX PRO 6000 VRAM (Zero-Bounce, Zero-Copy GPU Gather) ===")
        bench_zerocopy_decode("Optane P5801X (O:\\) Zero-Copy", "ioring_mt", [optane_dir], 16)
        bench_zerocopy_decode("Single Gen5 (C:\\) Zero-Copy", "ioring_mt", [single_c_dir], 16)
        bench_zerocopy_decode("Dual Gen5 Striped (C:+D:) Zero-Copy", "ioring_mt", striped_cd, 16)
        bench_zerocopy_decode("Dual Gen5 Mirrored Hedge (40us) ZC", "ioring_mt", mirrored_cd, 16, hedge_delay_us=40)
        bench_zerocopy_decode("Dual Gen5 Mirrored Race (0us) ZC", "ioring_mt", mirrored_cd, 16, hedge_delay_us=0)
        bench_zerocopy_decode("Triple NVMe Striped (O:+C:+D:) ZC", "ioring_mt", striped_ocd, 16)
        bench_zerocopy_decode("Optane (O:\\) + 87.5% Hot Cache ZC", "ioring_mt", [optane_dir], 16, hot_cache_mb=64, zipf_hot_frac=0.85)

        print("\n=== [3] Cold MTP Decode N=64 -> RTX PRO 6000 VRAM (Zero-Bounce, Zero-Copy GPU Gather) ===")
        bench_zerocopy_decode("Optane P5801X (O:\\) Zero-Copy", "ioring_mt", [optane_dir], 64, iters=150)
        bench_zerocopy_decode("Single Gen5 (C:\\) Zero-Copy", "ioring_mt", [single_c_dir], 64, iters=150)
        bench_zerocopy_decode("Dual Gen5 Striped (C:+D:) Zero-Copy", "ioring_mt", striped_cd, 64, iters=150)
        bench_zerocopy_decode("Dual Gen5 Mirrored Hedge (40us) ZC", "ioring_mt", mirrored_cd, 64, iters=150, hedge_delay_us=40)
        bench_zerocopy_decode("Triple NVMe Striped (O:+C:+D:) ZC", "ioring_mt", striped_ocd, 64, iters=150)

        print("\n=== [4] Cold Prefill N=4,096 -> RTX PRO 6000 VRAM (Zero-Bounce Pre-Registered IoRing) ===")
        r_o = bench_zerocopy_prefill("Optane P5801X (O:\\) Zero-Copy", "ioring_mt", [optane_dir], 4096)
        r_c = bench_zerocopy_prefill("Single Gen5 (C:\\) Zero-Copy", "ioring_mt", [single_c_dir], 4096)
        r_cd = bench_zerocopy_prefill("Dual Gen5 Striped (C:+D:) Zero-Copy", "ioring_mt", striped_cd, 4096)
        r_cdm = bench_zerocopy_prefill("Dual Gen5 Mirrored (auto 50/50) ZC", "ioring_mt", mirrored_cd, 4096)
        r_ocd = bench_zerocopy_prefill("Triple NVMe Striped (O:+C:+D:) ZC", "ioring_mt", striped_ocd, 4096)
        print(f"    -> Dual Gen5 scaling vs 1x Gen5: {r_cd['iops']/r_c['iops']:.2f}x | Triple (O+C+D) vs 1x Gen5: {r_ocd['iops']/r_c['iops']:.2f}x")

        if torch.cuda.device_count() > 1:
            print("\n=== [5] Native Hardware DirectStorage 1.4 GPU (dstorage_gpu -> D3D12 VRAM on RTX 5080 cuda:1) ===")
            bench_zerocopy_decode("dstorage_gpu | Optane O: N=16", "dstorage_gpu", [optane_dir], 16, cuda_device=1, iters=150)
            bench_zerocopy_decode("dstorage_gpu | Single Gen5 C: N=16", "dstorage_gpu", [single_c_dir], 16, cuda_device=1, iters=150)
            bench_zerocopy_decode("dstorage_gpu | Dual Gen5 Striped N=16", "dstorage_gpu", striped_cd, 16, cuda_device=1, iters=150)
            bench_zerocopy_decode("dstorage_gpu | Optane O: N=64", "dstorage_gpu", [optane_dir], 64, cuda_device=1, iters=100)
            bench_zerocopy_decode("dstorage_gpu | Dual Gen5 Striped N=64", "dstorage_gpu", striped_cd, 64, cuda_device=1, iters=100)
            bench_zerocopy_prefill("dstorage_gpu | Optane O: N=4096", "dstorage_gpu", [optane_dir], 4096, cuda_device=1)
            bench_zerocopy_prefill("dstorage_gpu | Single Gen5 C: N=4096", "dstorage_gpu", [single_c_dir], 4096, cuda_device=1)
            bench_zerocopy_prefill("dstorage_gpu | Dual Gen5 Striped N=4096", "dstorage_gpu", striped_cd, 4096, cuda_device=1)
            bench_zerocopy_prefill("dstorage_gpu | Triple NVMe O+C+D N=4096", "dstorage_gpu", striped_ocd, 4096, cuda_device=1)
    finally:
        gc.collect()
        for p in (TMP_O, TMP_C, TMP_D):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        print("\nCleaned up temporary benchmark slabs on O:\\, C:\\, and D:\\.")


if __name__ == "__main__":
    main()
