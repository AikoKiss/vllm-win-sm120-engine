import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import vllm.fs_io_C as fs_io_C
import vllm._net_kv_C as net_kv_C
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.io import probe_o_direct

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(dev)
print(f"=== GPU 0: {props.name} (SM {props.major}.{props.minor}) ===")
print(f"SecondaryTierFactory['fs']    = {SecondaryTierFactory.get_tier_class({'type': 'fs'}).__name__}")
print(f"SecondaryTierFactory['netkv'] = {SecondaryTierFactory.get_tier_class({'type': 'netkv'}).__name__}")

# Realistic KV chunk geometry: 64 chunks x 4 MiB = 256 MiB per sweep
NUM_CHUNKS = 64
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB (e.g. 16 blocks x 256 KB/block)
TOTAL_MB = (NUM_CHUNKS * CHUNK_BYTES) / (1024 * 1024)

# Generate realistic KV tensor on RTX PRO 6000 GPU 0 -> copy to 4KB-aligned pinned CPU RAM
torch.manual_seed(2026)
kv_gpu_src = torch.randint(0, 256, (NUM_CHUNKS, CHUNK_BYTES), device=dev, dtype=torch.uint8)
kv_pin_src = torch.empty((NUM_CHUNKS, CHUNK_BYTES), dtype=torch.uint8, pin_memory=True)
kv_pin_dst = torch.empty((NUM_CHUNKS, CHUNK_BYTES), dtype=torch.uint8, pin_memory=True)
kv_gpu_dst = torch.empty((NUM_CHUNKS, CHUNK_BYTES), device=dev, dtype=torch.uint8)

t0 = time.perf_counter()
kv_pin_src.copy_(kv_gpu_src, non_blocking=False)
torch.cuda.synchronize()
d2h_gbs = (NUM_CHUNKS * CHUNK_BYTES) / (time.perf_counter() - t0) / 1e9
print(f"\nPCIe D2H GPU0 -> Pinned RAM ({TOTAL_MB:.0f} MiB): {d2h_gbs:.2f} GB/s")
print(f"Pinned buffer 4KB aligned: src={kv_pin_src.data_ptr() % 4096 == 0}, dst={kv_pin_dst.data_ptr() % 4096 == 0}")

src_views = [memoryview(kv_pin_src[i].numpy()) for i in range(NUM_CHUNKS)]
dst_views = [memoryview(kv_pin_dst[i].numpy()) for i in range(NUM_CHUNKS)]

# =========================================================================
# TEST 1: Live 100 GbE TrueNAS Filesystem Tier (Z:\ = \\TRUENAS\Vaults)
# =========================================================================
print("\n=== [TEST 1] Live 100GbE TrueNAS SMB Tier (fs_io_C Win32 FILE_FLAG_NO_BUFFERING) ===")
truenas_tmp = Path(r"Z:\.vllm_kv_bench_tmp")
try:
    if truenas_tmp.exists():
        shutil.rmtree(truenas_tmp, ignore_errors=True)
    truenas_tmp.mkdir(parents=True, exist_ok=True)
    direct_ok = probe_o_direct(str(truenas_tmp))
    print(f"  probe_o_direct('{truenas_tmp}'): {direct_ok} (Win32 FILE_FLAG_NO_BUFFERING on SMB 3.1.1)")

    for mode_name, use_direct in [("Unbuffered (FILE_FLAG_NO_BUFFERING)", True), ("Buffered (Win32 cached)", False)]:
        sub = truenas_tmp / ("direct" if use_direct else "buffered")
        sub.mkdir(exist_ok=True)
        dests = [str(sub / f"blk_{i:04d}.bin") for i in range(NUM_CHUNKS)]
        tmps = [str(sub / f"blk_{i:04d}.tmp") for i in range(NUM_CHUNKS)]

        # Parallel 16-thread store (matches FileSystemTierManager n_write_threads=16)
        n_threads = 16
        per_t = NUM_CHUNKS // n_threads
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [
                ex.submit(
                    fs_io_C.batch_store_block,
                    tmps[t * per_t : (t + 1) * per_t],
                    dests[t * per_t : (t + 1) * per_t],
                    src_views[t * per_t : (t + 1) * per_t],
                    use_direct,
                )
                for t in range(n_threads)
            ]
            for f in futs:
                f.result()
        dt_w = time.perf_counter() - t0
        w_gbs = (NUM_CHUNKS * CHUNK_BYTES) / dt_w / 1e9

        # Batch lookup latency
        t0 = time.perf_counter()
        found = fs_io_C.batch_lookup(dests)
        dt_lkp_ms = (time.perf_counter() - t0) * 1e3
        assert all(found), "batch_lookup missed stored blocks!"

        # Parallel 16-thread load back into kv_pin_dst
        kv_pin_dst.zero_()
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [
                ex.submit(
                    fs_io_C.batch_load_block,
                    dests[t * per_t : (t + 1) * per_t],
                    dst_views[t * per_t : (t + 1) * per_t],
                    use_direct,
                )
                for t in range(n_threads)
            ]
            for f in futs:
                f.result()
        dt_r = time.perf_counter() - t0
        r_gbs = (NUM_CHUNKS * CHUNK_BYTES) / dt_r / 1e9

        # Copy back to GPU VRAM and verify 100% bit-exact match
        kv_gpu_dst.copy_(kv_pin_dst, non_blocking=False)
        torch.cuda.synchronize()
        assert torch.equal(kv_gpu_dst, kv_gpu_src), f"Bit mismatch in {mode_name}!"
        print(
            f"  {mode_name}: Write={w_gbs:.2f} GB/s ({dt_w*1e3:.0f} ms) | "
            f"Read={r_gbs:.2f} GB/s ({dt_r*1e3:.0f} ms) | "
            f"Lookup({NUM_CHUNKS})={dt_lkp_ms:.2f} ms | Bit-Exact GPU Round-Trip=PASS"
        )
finally:
    if truenas_tmp.exists():
        shutil.rmtree(truenas_tmp, ignore_errors=True)
        print("  Cleaned up Z:\\.vllm_kv_bench_tmp cleanly.")

# =========================================================================
# TEST 2: Zero-Copy Winsock2 netkv Tier + truenas-kv-server.exe
# =========================================================================
print("\n=== [TEST 2] Zero-Copy Winsock2 netkv Tier + truenas-kv-server (RAM + Disk Spill) ===")
server_exe = r"C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\truenas-kv-server\target\release\truenas-kv-server.exe"
host, port = "127.0.0.1", 19199

with tempfile.TemporaryDirectory(prefix="netkv_spill_") as spill_dir:
    proc = subprocess.Popen(
        [server_exe, "--bind", f"{host}:{port}", "--ram-gb", "2", "--disk-dir", spill_dir],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait briefly for server bind
        for _ in range(40):
            try:
                _ = net_kv_C.stats(host, port, 500)
                break
            except OSError:
                time.sleep(0.05)

        keys = [f"v1:qwen4_test:g0:chunk_{i:04d}".encode("ascii") for i in range(NUM_CHUNKS)]
        n_threads = 16
        per_t = NUM_CHUNKS // n_threads

        # Pre-check misses
        pre_found = net_kv_C.batch_lookup(host, port, keys)
        assert not any(pre_found), "Keys should not exist before store!"

        # Warm up connections (1 chunk) then measure parallel 16-stream PUT (256 MiB)
        net_kv_C.batch_store(host, port, [b"warmup"], [src_views[0][:4096]])
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [
                ex.submit(
                    net_kv_C.batch_store,
                    host,
                    port,
                    keys[t * per_t : (t + 1) * per_t],
                    src_views[t * per_t : (t + 1) * per_t],
                )
                for t in range(n_threads)
            ]
            for f in futs:
                f.result()
        dt_w = time.perf_counter() - t0
        w_gbs = (NUM_CHUNKS * CHUNK_BYTES) / dt_w / 1e9

        # Single-RPC batch lookup of all 64 keys
        t0 = time.perf_counter()
        post_found = net_kv_C.batch_lookup(host, port, keys)
        dt_lkp_us = (time.perf_counter() - t0) * 1e6
        assert all(post_found), "All 64 keys must be present after store!"

        # Parallel 16-stream zero-copy GET directly into kv_pin_dst -> GPU 0
        kv_pin_dst.zero_()
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [
                ex.submit(
                    net_kv_C.batch_load,
                    host,
                    port,
                    keys[t * per_t : (t + 1) * per_t],
                    dst_views[t * per_t : (t + 1) * per_t],
                )
                for t in range(n_threads)
            ]
            for f in futs:
                f.result()
        dt_r = time.perf_counter() - t0
        r_gbs = (NUM_CHUNKS * CHUNK_BYTES) / dt_r / 1e9

        kv_gpu_dst.copy_(kv_pin_dst, non_blocking=False)
        torch.cuda.synchronize()
        assert torch.equal(kv_gpu_dst, kv_gpu_src), "Bit mismatch in netkv round-trip!"

        # Verify partial-miss error contract (num_succeeded == 2 when 3rd key missing)
        try:
            net_kv_C.batch_load(
                host,
                port,
                [keys[0], keys[1], b"nonexistent_key", keys[2]],
                [dst_views[0], dst_views[1], dst_views[2], dst_views[3]],
            )
            raise AssertionError("Expected OSError on missing key!")
        except OSError as exc:
            assert getattr(exc, "num_succeeded", -1) == 2, f"Wrong num_succeeded={getattr(exc, 'num_succeeded', None)}"

        stats = json.loads(net_kv_C.stats(host, port))
        print(
            f"  netkv 16-stream TCP ({TOTAL_MB:.0f} MiB): Write={w_gbs:.2f} GB/s ({dt_w*1e3:.1f} ms) | "
            f"Read={r_gbs:.2f} GB/s ({dt_r*1e3:.1f} ms) | "
            f"BatchLookup({NUM_CHUNKS})={dt_lkp_us:.0f} us"
        )
        print(f"  Bit-Exact GPU Round-Trip=PASS | Partial-Miss num_succeeded=2 PASS")
        print(f"  Server stats: {stats}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)

print("\nALL 100GbE NETWORK KV CACHE TESTS PASSED!")
