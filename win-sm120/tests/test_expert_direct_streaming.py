# SPDX-License-Identifier: Apache-2.0
"""Verification & Live Dual-SSD Benchmark Suite for NemoChonk Expert Streaming.

Matches the friend's modded RTX 4080 Super 32 GB (MCDM) + dual internal Gen4 NVMe
topology (Crucial P5 Plus + Seagate FireCuda 520; Solidigm P41 Plus USB enclosure excluded).

Tests:
  1. Bit-exact conversion of 2 real NemoChonk MoE layers (1,024 experts = 3.19 GiB)
     into read-only 4KB-aligned mirrored & striped slabs on C:\\ and D:\\.
  2. Bit-exact MXFP4 MoE compute (Decode M=1, M=4 + Prefill M=128) using zero-copy
     `as_strided` packed VRAM pool views vs contiguous reference tensors.
  3. Exclusive Tier 0 VRAM <-> Tier 1 RAM <-> Tier 2 Dual-SSD Read-Only cache
     verification (Tier 0 hit, eviction spill -> Tier 1 hit with 0 SSD reads, both
     SSDs contributing to cold misses).
  4. Live dual-SSD benchmark on cuda:0 (MCDM):
       - 1 SSD (C:\\) vs Dual SSD Striped (C:\\+D:\\) vs Dual SSD Mirrored Split+EFT
       - Both `ioring_mt` and `dstorage_mem` (DirectStorage 1.4 BypassIO)
       - K = 1, 2, 4, 10, 32, 64 cold experts + async shortcut_moe_pos1 overlap
  5. Live cuda:1 (WDDM) native hardware `dstorage_gpu` bit-exact dual-SSD check.
  6. Cleanup of temporary test slabs.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np
import torch

import vllm._expert_direct_C as exp_c
from vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage import (
    SLAB_DATA,
    SLAB_MANIFEST,
    ML5ExpertStreamManager,
    convert_ml5_experts_to_slabs,
)

MODEL_DIR = Path(r"D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Preview")
MIRROR_C = Path(r"C:\_vllm_exp_test_m0")
MIRROR_D = Path(r"D:\_vllm_exp_test_m1")
STRIPE_C = Path(r"C:\_vllm_exp_test_s0")
STRIPE_D = Path(r"D:\_vllm_exp_test_s1")


def _force_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
        except OSError:
            pass
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)


def _fmt_us(vals_ms: list[float]) -> tuple[float, float]:
    arr = np.array(vals_ms, dtype=np.float64) * 1000.0
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 99))


def test_1_convert_and_verify() -> dict:
    print("\n=== [1] Converting 2 real NemoChonk MoE layers (1,024 experts = 3.19 GiB) ===")
    _force_rmtree(MIRROR_C)
    _force_rmtree(MIRROR_D)
    _force_rmtree(STRIPE_C)
    _force_rmtree(STRIPE_D)

    manifest_m = convert_ml5_experts_to_slabs(
        MODEL_DIR,
        [MIRROR_C, MIRROR_D],
        layout="mirrored",
        max_layers=2,
        read_only=True,
        verify=True,
    )
    convert_ml5_experts_to_slabs(
        MODEL_DIR,
        [STRIPE_C, STRIPE_D],
        layout="striped",
        max_layers=2,
        read_only=True,
        verify=True,
    )
    return manifest_m


def test_2_bitexact_moe_compute(manifest: dict) -> None:
    print("\n=== [2] Bit-exact MXFP4 MoE Compute (Zero-Copy Strided VRAM Pool vs Contiguous Ref) ===")
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    mgr = ML5ExpertStreamManager(
        [MIRROR_C, MIRROR_D],
        cuda_device=0,
        gpu_cache_mb=256,   # ~80 slots
        ram_cache_mb=512,   # ~160 slots
        staging_mb=128,
        io_backend="ioring_mt",
        io_threads_per_drive=6,
    )
    slot_stride = manifest["slot_stride_bytes"]
    H = manifest["hidden_size"]
    N = manifest["intermediate_size"]
    clamp_scale = 16.0
    topk = 10

    # Fetch 16 real experts into pool slots 0..15 and extract contiguous reference tensors
    test_eids = list(range(16))
    vptrs = [mgr.slot_vram_ptr(i) for i in range(16)]
    mgr._streamer.fetch_experts_to_vram(test_eids, vptrs, int(mgr.copy_stream.cuda_stream), False)
    mgr.copy_stream.synchronize()

    ref_w1 = mgr.pool_w1[:16].contiguous()
    ref_w1s = mgr.pool_w1s[:16].contiguous()
    ref_w2 = mgr.pool_w2[:16].contiguous()
    ref_w2s = mgr.pool_w2s[:16].contiguous()

    # Decode M=1 & M=4
    for M in (1, 4):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.1
        topk_ids = torch.arange(M * topk, device=dev, dtype=torch.int32).view(M, topk) % 16
        topk_w = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=dev)

        out_pool = torch.empty_like(x)
        ws_pool = torch.empty((M * topk, N), dtype=x.dtype, device=dev)
        out_ref = torch.empty_like(x)
        ws_ref = torch.empty((M * topk, N), dtype=x.dtype, device=dev)
        meta_ws = torch.empty((3 * 512 + 8) + 32 * 4096, dtype=torch.int32, device=dev) if M >= 2 else None

        torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
            out_pool, ws_pool, x, mgr.pool_w1, mgr.pool_w1s, mgr.pool_w2, mgr.pool_w2s,
            topk_w, topk_ids, clamp_scale, meta_ws, False, None, 1e-6,
        )
        torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
            out_ref, ws_ref, x, ref_w1, ref_w1s, ref_w2, ref_w2s,
            topk_w, topk_ids, clamp_scale, meta_ws, False, None, 1e-6,
        )
        diff = (out_pool - out_ref).abs().max().item()
        print(f"  Decode M={M}: max_abs_diff={diff:.8f} (exact={diff == 0.0})")
        assert diff == 0.0, f"Decode M={M} mismatch: {diff}"

    # Prefill M=128 using mxfp4_dequant_experts_sm120 + torch._grouped_mm
    G = 8
    eids_g = torch.arange(G, dtype=torch.int32, device=dev)
    dq_pool = torch.empty((G, N, H), dtype=torch.bfloat16, device=dev)
    dq_ref = torch.empty((G, N, H), dtype=torch.bfloat16, device=dev)
    torch.ops._C.mxfp4_dequant_experts_sm120(dq_pool, mgr.pool_w1, mgr.pool_w1s, eids_g)
    torch.ops._C.mxfp4_dequant_experts_sm120(dq_ref, ref_w1, ref_w1s, eids_g)
    diff_dq = (dq_pool - dq_ref).abs().max().item()
    print(f"  Prefill dequant G={G}: max_abs_diff={diff_dq:.8f} (exact={diff_dq == 0.0})")
    assert diff_dq == 0.0, f"Dequant mismatch: {diff_dq}"

    # Verify torch._grouped_mm works with dequantized weights
    a_chunk = torch.randn((128, H), dtype=torch.bfloat16, device=dev) * 0.1
    offs = torch.arange(16, 129, 16, dtype=torch.int32, device=dev)
    h_pool = torch._grouped_mm(a_chunk, dq_pool.transpose(1, 2), offs=offs)
    h_ref = torch._grouped_mm(a_chunk, dq_ref.transpose(1, 2), offs=offs)
    diff_gm = (h_pool - h_ref).abs().max().item()
    print(f"  Prefill torch._grouped_mm M=128: max_abs_diff={diff_gm:.8f} (exact={diff_gm == 0.0})")
    assert diff_gm == 0.0, f"grouped_mm mismatch: {diff_gm}"
    mgr.close()


def test_3_exclusive_cache_hierarchy(manifest: dict) -> None:
    print("\n=== [3] Exclusive Tier 0 (VRAM) <-> Tier 1 (RAM) <-> Tier 2 (Dual Read-Only SSD) ===")
    dev = torch.device("cuda:0")
    mgr = ML5ExpertStreamManager(
        [MIRROR_C, MIRROR_D],
        cuda_device=0,
        gpu_cache_mb=128,   # ~40 VRAM slots (excl 64 scratch -> bumped to 64 slots)
        ram_cache_mb=512,   # ~160 RAM slots
        staging_mb=128,
        io_backend="ioring_mt",
        io_threads_per_drive=6,
    )
    cap = mgr.num_cache_slots
    print(f"  Tier 0 slots={cap}, Tier 1 slots={mgr.get_stats()['ram_cache_slots']}")

    # 3a. Cold fetch first 16 experts from Dual Read-Only SSDs
    t_ids0 = torch.arange(16, dtype=torch.int32, device=dev).view(1, 16)
    mgr.acquire_decode_sync(0, t_ids0)
    s1 = mgr.get_stats()
    assert s1["ssd_bytes"] == 16 * manifest["slot_stride_bytes"], f"Unexpected ssd_bytes: {s1}"
    assert s1["drive_bytes"][0] > 0 and s1["drive_bytes"][1] > 0, f"Expected both drives active: {s1['drive_bytes']}"
    print(
        f"  Cold fetch 16 experts: drive_MB={[round(x/1e6, 2) for x in s1['drive_bytes']]} "
        f"bw_est={[round(x, 0) for x in s1['drive_bw_mbps']]} MB/s (BOTH SSDs active!)"
    )

    # 3b. Re-request same 16 experts -> MUST be 100% Tier 0 VRAM hit (0 SSD reads)
    ssd_before = s1["ssd_bytes"]
    mgr.acquire_decode_sync(0, t_ids0)
    s2 = mgr.get_stats()
    assert s2["ssd_bytes"] == ssd_before and s2["tier0_hits"] >= 16
    print(f"  Repeat fetch (Tier 0 hit): +{s2['ssd_bytes'] - ssd_before} B SSD I/O (PASS)")

    # 3c. Fill beyond Tier 0 capacity to trigger eviction + exclusive spill to Tier 1 RAM
    # Fetch experts 16..(cap+15) so 0..15 get evicted and spilled to Tier 1 RAM
    for base in range(16, cap + 32, 16):
        batch = torch.arange(base, base + 16, dtype=torch.int32, device=dev).view(1, 16)
        mgr.acquire_decode_sync(0, batch)
    s3 = mgr.get_stats()
    assert s3["tier0_evictions"] > 0 and s3["tier0_spills"] > 0
    assert mgr._streamer.ram_contains(0), "Expected evicted expert 0 in Tier 1 RAM!"
    print(
        f"  Eviction spill: evictions={s3['tier0_evictions']} spills={s3['tier0_spills']} "
        f"ram_locked={bool(s3['ram_cache_locked'])} ram_cuda_reg={bool(s3['ram_cuda_registered'])}"
    )

    # 3d. Re-request expert 0..7 -> MUST promote from Tier 1 RAM with 0 SSD reads!
    ssd_before = s3["ssd_bytes"]
    ram_hits_before = s3["ram_cache_hits"]
    t_warm = torch.arange(8, dtype=torch.int32, device=dev).view(1, 8)
    slots_warm = mgr.acquire_decode_sync(0, t_warm)
    s4 = mgr.get_stats()
    assert s4["ssd_bytes"] == ssd_before, f"Expected 0 SSD bytes on Tier 1 RAM hit, got {s4['ssd_bytes'] - ssd_before}"
    assert s4["ram_cache_hits"] >= ram_hits_before + 8
    print(
        f"  Tier 1 RAM promotion (experts 0..7): +{s4['ssd_bytes'] - ssd_before} B SSD I/O, "
        f"+{s4['ram_cache_hits'] - ram_hits_before} RAM hits (PASS)"
    )

    # 3e. Verify data integrity of promoted expert 0 against direct SSD read!
    raw_host = torch.empty(manifest["slot_stride_bytes"], dtype=torch.uint8, pin_memory=True)
    mgr._streamer.read_experts_raw([0], raw_host.data_ptr(), 0, 0)
    slot0 = int(slots_warm[0, 0].item())
    vram_e0 = mgr.vram_pool[slot0].cpu()
    assert torch.equal(vram_e0, raw_host), "Promoted Tier 1 RAM expert 0 did not match SSD!"
    print("  Bit-exact Tier 0 -> Tier 1 spill -> Tier 0 promotion check: 100% EXACT!")
    mgr.close()


def _bench_config(
    label: str,
    paths: list[str],
    layout: str,
    backend: str,
    manifest: dict,
    cuda_device: int = 0,
    io_threads: int = 6,
    iters: int = 20,
) -> dict[int, tuple[float, float, float]]:
    stride = manifest["slot_stride_bytes"]
    total = manifest["num_experts_total"]
    s = exp_c.ExpertDirectStreamer(
        mode=backend,
        cuda_device=cuda_device,
        staging_bytes=256 * 1024 * 1024,
        io_threads_per_drive=io_threads,
    )
    s.attach_slabs(paths=paths, layout=layout, slot_stride=stride, num_experts_total=total, auto_calibrate=True)
    bws = [round(x, 0) for x in s.get_drive_bandwidths()]
    print(f"\n  [{label}] backend={s.backend} layout={layout} drives={len(paths)} cal_bw={bws} MB/s")

    out = {}
    rng = np.random.default_rng(1234)
    dst_gpu = torch.empty((64, stride), dtype=torch.uint8, device=f"cuda:{cuda_device}")
    stream = torch.cuda.Stream(device=f"cuda:{cuda_device}")

    for K in (1, 2, 4, 10, 32, 64):
        # Warmup
        warm_eids = rng.choice(total, size=K, replace=False).tolist()
        s.read_experts_raw(warm_eids, 0, dst_gpu.data_ptr(), int(stream.cuda_stream))
        stream.synchronize()

        times_ms = []
        for it in range(iters):
            eids = rng.choice(total, size=K, replace=False).tolist()
            t0 = time.perf_counter()
            s.read_experts_raw(eids, 0, dst_gpu.data_ptr(), int(stream.cuda_stream))
            stream.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50, p99 = _fmt_us(times_ms)
        gbs = (K * stride) / (p50 * 1e-6) / (1024**3)
        out[K] = (p50, p99, gbs)
        print(f"    K={K:2d} ({K*stride/1024**2:6.1f} MiB): p50={p50:7.1f} us | p99={p99:7.1f} us | {gbs:5.2f} GiB/s")

    # Measure async shortcut_moe_pos1 overlap (K=2 cold experts || real ~0.6 ms GPU compute)
    ma = torch.randn((4096, 2048), dtype=torch.bfloat16, device=f"cuda:{cuda_device}")
    mb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=f"cuda:{cuda_device}")
    _ = ma @ mb
    torch.cuda.synchronize(cuda_device)
    overlap_net_us = []
    overlap_tot_us = []
    t_compute_list = []
    for _ in range(15):
        eids = rng.choice(total, size=2, replace=False).tolist()
        vptrs = [dst_gpu.data_ptr() + i * stride for i in range(2)]
        t_ref0 = time.perf_counter()
        _ = ma @ mb
        _ = ma @ mb
        torch.cuda.synchronize(cuda_device)
        t_c = (time.perf_counter() - t_ref0) * 1000.0
        t_compute_list.append(t_c)

        t0 = time.perf_counter()
        s.start_fetch_async(eids, vptrs, int(stream.cuda_stream), False)
        _ = ma @ mb
        _ = ma @ mb
        s.wait_fetch_async()
        torch.cuda.current_stream(cuda_device).wait_stream(stream)
        torch.cuda.synchronize(cuda_device)
        t_ov_ms = (time.perf_counter() - t0) * 1000.0
        overlap_tot_us.append(t_ov_ms * 1000.0)
        overlap_net_us.append(max(0.0, (t_ov_ms - t_c) * 1000.0))
    t_compute_ms = float(np.median(t_compute_list))
    print(f"    Async overlap (K=2 cold || {t_compute_ms*1000:.0f} us real GPU): tot p50={np.median(overlap_tot_us):.1f} us | net stall p50={np.median(overlap_net_us):.1f} us")
    stats = s.get_stats()
    print(f"    Drive bytes: {[round(x/1024**2, 1) for x in stats['drive_bytes']]} MiB | splits={stats['ssd_split_experts']}")
    s.close()
    return out


def test_4_dual_ssd_benchmarks(manifest: dict) -> str:
    print("\n=== [4] Live Dual-SSD Benchmark on cuda:0 (MCDM — matches friend's 4080S 32GB!) ===")
    results = {}
    results["1ssd_ioring"] = _bench_config(
        "1-SSD C: ioring_mt", [str(MIRROR_C / SLAB_DATA)], "single", "ioring_mt", manifest, cuda_device=0
    )
    results["2ssd_strip_ioring"] = _bench_config(
        "2-SSD Striped C:+D: ioring_mt", [str(STRIPE_C / SLAB_DATA), str(STRIPE_D / SLAB_DATA)], "striped", "ioring_mt", manifest, cuda_device=0
    )
    results["2ssd_mir_ioring"] = _bench_config(
        "2-SSD Mirrored Split+EFT C:+D: ioring_mt", [str(MIRROR_C / SLAB_DATA), str(MIRROR_D / SLAB_DATA)], "mirrored", "ioring_mt", manifest, cuda_device=0
    )
    results["1ssd_dsmem"] = _bench_config(
        "1-SSD C: dstorage_mem", [str(MIRROR_C / SLAB_DATA)], "single", "dstorage_mem", manifest, cuda_device=0
    )
    results["2ssd_mir_dsmem"] = _bench_config(
        "2-SSD Mirrored Split+EFT C:+D: dstorage_mem", [str(MIRROR_C / SLAB_DATA), str(MIRROR_D / SLAB_DATA)], "mirrored", "dstorage_mem", manifest, cuda_device=0
    )
    results["2ssd_strip_dsmem"] = _bench_config(
        "2-SSD Striped C:+D: dstorage_mem", [str(STRIPE_C / SLAB_DATA), str(STRIPE_D / SLAB_DATA)], "striped", "dstorage_mem", manifest, cuda_device=0
    )

    # Pick MCDM winner by geometric mean across K=1,2,4,10
    ior_score = np.mean([results["2ssd_mir_ioring"][k][0] for k in (1, 2, 4, 10)])
    dsm_score = np.mean([results["2ssd_mir_dsmem"][k][0] for k in (1, 2, 4, 10)])
    winner = "ioring_mt" if ior_score <= dsm_score else "dstorage_mem"
    print(f"\n  >>> MCDM Mirrored avg latency (K=1,2,4,10): ioring_mt={ior_score:.1f} us vs dstorage_mem={dsm_score:.1f} us -> WINNER: {winner}")
    return winner


def test_5_wddm_dstorage_gpu(manifest: dict) -> None:
    if torch.cuda.device_count() < 2:
        print("\n=== [5] Skipping cuda:1 WDDM dstorage_gpu (only 1 GPU) ===")
        return
    print("\n=== [5] cuda:1 (RTX 5080 WDDM) Native Hardware dstorage_gpu Dual-SSD Verification ===")
    stride = manifest["slot_stride_bytes"]
    s = exp_c.ExpertDirectStreamer(
        mode="dstorage_gpu",
        cuda_device=1,
        staging_bytes=128 * 1024 * 1024,
    )
    s.attach_slabs(
        paths=[str(MIRROR_C / SLAB_DATA), str(MIRROR_D / SLAB_DATA)],
        layout="mirrored",
        slot_stride=stride,
        num_experts_total=manifest["num_experts_total"],
        auto_calibrate=True,
    )
    print(f"  backend={s.backend} true_vram={s.is_true_vram_staging} cal_bw={[round(x, 0) for x in s.get_drive_bandwidths()]} MB/s")

    # Bit-exact check on 4 experts (sub-expert split across both SSDs directly into VRAM!)
    eids = [0, 7, 513, 1000]
    dst_gpu = torch.empty((len(eids), stride), dtype=torch.uint8, device="cuda:1")
    stream = torch.cuda.Stream(device="cuda:1")
    s.read_experts_raw(eids, 0, dst_gpu.data_ptr(), int(stream.cuda_stream))
    stream.synchronize()

    with open(MIRROR_C / SLAB_DATA, "rb") as f:
        for i, eid in enumerate(eids):
            f.seek(eid * stride)
            expected = torch.frombuffer(bytearray(f.read(stride)), dtype=torch.uint8)
            got = dst_gpu[i].cpu()
            assert torch.equal(got, expected), f"dstorage_gpu mismatch for eid={eid}"
    print("  dstorage_gpu Dual-SSD split read directly into D3D12 VRAM: 100% BIT-EXACT!")

    # Quick latency check
    times_ms = []
    for K in (1, 4, 16):
        times_ms.clear()
        for _ in range(10):
            es = list(range(K))
            t0 = time.perf_counter()
            s.read_experts_raw(es, 0, dst_gpu[:1].data_ptr() if K == 1 else 0, int(stream.cuda_stream))
            stream.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50, p99 = _fmt_us(times_ms)
        gbs = (K * stride) / (p50 * 1e-6) / (1024**3)
        print(f"    K={K:2d} ({K*stride/1024**2:5.1f} MiB): p50={p50:7.1f} us | p99={p99:7.1f} us | {gbs:5.2f} GiB/s")
    s.close()


def test_6_config_smoke() -> None:
    print("\n=== [6] vLLM Config & OffloadingConnector Smoke Check ===")
    os.environ["VLLM_ML5_EXPERT_SLAB_DIRS"] = f"{MIRROR_C};{MIRROR_D}"
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
        MistralStreamingMxfp4MoEMethod,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import MistralSparseMQABackend
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

    assert MistralSparseMQABackend.supports_compute_capability(DeviceCapability(8, 9))
    assert MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_min_capability() <= 89
    pol = CachePolicyFactory.get_cache_policy_cls("sensitivity")
    print(f"  SM89 SparseMQA supported: True")
    print(f"  ML5 MXFP4 min_capability: {MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.get_min_capability()}")
    print(f"  Streaming method: {MistralStreamingMxfp4MoEMethod.__name__}")
    print(f"  KV sensitivity eviction policy: {pol.__name__}")
    os.environ.pop("VLLM_ML5_EXPERT_SLAB_DIRS", None)


def main() -> None:
    try:
        manifest = test_1_convert_and_verify()
        test_2_bitexact_moe_compute(manifest)
        test_3_exclusive_cache_hierarchy(manifest)
        winner = test_4_dual_ssd_benchmarks(manifest)
        test_5_wddm_dstorage_gpu(manifest)
        test_6_config_smoke()
        print(f"\n=== ALL TESTS PASSED! (MCDM default fallback winner: {winner}) ===")
    finally:
        print("\nCleaning up temporary test slabs...")
        for p in (MIRROR_C, MIRROR_D, STRIPE_C, STRIPE_D):
            _force_rmtree(p)
        print("Cleanup complete.")


if __name__ == "__main__":
    main()
