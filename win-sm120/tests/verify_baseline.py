import os
import sys
import time
import tempfile
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import vllm._C_stable_libtorch  # noqa: F401
import vllm._moe_C_stable_libtorch  # noqa: F401
import vllm._ple_direct_C as ple_c

print("=== GPU Info ===")
dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(dev)
print(f"GPU 0: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs, {props.total_memory / 1024**3:.1f} GiB)")

print("\n=== SM120 CUTLASS Capability Flags ===")
fp4_ok = torch.ops._C.cutlass_scaled_mm_supports_fp4(120)
fp8_ok = torch.ops._C.cutlass_scaled_mm_supports_fp8(120)
bfp8_ok = torch.ops._C.cutlass_scaled_mm_supports_block_fp8(120)
print(f"cutlass_scaled_mm_supports_fp4(120)       = {fp4_ok}")
print(f"cutlass_scaled_mm_supports_fp8(120)       = {fp8_ok}")
print(f"cutlass_scaled_mm_supports_block_fp8(120) = {bfp8_ok}")
assert fp4_ok, "NVFP4 SM120 support must be True!"
assert fp8_ok, "FP8 SM120 support must be True!"

print("\n=== Live SM120 NVFP4 Tensor Core GEMM (scaled_fp4_quant + cutlass_scaled_fp4_mm) ===")
torch.manual_seed(42)
M, K, N = 16, 2048, 4096
a_bf16 = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
b_bf16 = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.5

def quant_nvfp4(x: torch.Tensor):
    amax = x.abs().max().float().clamp(min=1e-6)
    # NVFP4 global scale: (448 * 6) / amax
    gs = ((448.0 * 6.0) / amax).to(torch.float32).reshape(1)
    out, sf = torch.ops._C.scaled_fp4_quant(x, gs, True)
    sf = sf.view(torch.float8_e4m3fn)
    return out, sf, gs

a_fp4, a_sf, a_gs = quant_nvfp4(a_bf16)
b_fp4, b_sf, b_gs = quant_nvfp4(b_bf16)
alpha = (1.0 / (a_gs * b_gs)).to(torch.float32)
c_nvfp4 = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
torch.ops._C.cutlass_scaled_fp4_mm(c_nvfp4, a_fp4, b_fp4, a_sf, b_sf, alpha)
torch.cuda.synchronize()

c_ref = a_bf16 @ b_bf16.T
cos_sim = torch.nn.functional.cosine_similarity(
    c_nvfp4.float().flatten(), c_ref.float().flatten(), dim=0
).item()
rel_err = (c_nvfp4.float() - c_ref.float()).norm() / c_ref.float().norm()
print(f"NVFP4 GEMM ({M}x{K}x{N}): cos_sim={cos_sim:.6f}, rel_err={rel_err:.4f}, finite={torch.isfinite(c_nvfp4).all().item()}")
assert torch.isfinite(c_nvfp4).all().item() and cos_sim > 0.99

# Benchmark NVFP4 GEMM M=1 and M=16
for m_test in (1, 16, 128):
    ax = torch.randn((m_test, K), device=dev, dtype=torch.bfloat16) * 0.5
    af, asf, ags = quant_nvfp4(ax)
    alp = (1.0 / (ags * b_gs)).to(torch.float32)
    out = torch.empty((m_test, N), device=dev, dtype=torch.bfloat16)
    for _ in range(10):
        torch.ops._C.cutlass_scaled_fp4_mm(out, af, b_fp4, asf, b_sf, alp)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        torch.ops._C.cutlass_scaled_fp4_mm(out, af, b_fp4, asf, b_sf, alp)
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"  cutlass_scaled_fp4_mm M={m_test:3d} K={K} N={N}: {us:6.2f} us")

print("\n=== DirectStorage 1.4 PLE 4KB Slab Converter & Bit-Exact GPU Read Test ===")
from vllm.models.qwen4_exp.nvidia.ple_direct_storage import (
    DirectStoragePLEBackend,
    convert_ple_to_direct_slab,
)

with tempfile.TemporaryDirectory(prefix="ple_verify_") as tmp:
    tmp_path = Path(tmp)
    num_rows = 4096
    w_row_bytes = 2560  # e.g. 5120 FP4 values packed
    s_row_bytes = 320   # 320 FP8 block scales
    rng = torch.Generator().manual_seed(123)
    w_cpu = torch.randint(0, 256, (num_rows, w_row_bytes), dtype=torch.uint8, generator=rng)
    s_cpu = torch.randint(0, 256, (num_rows, s_row_bytes), dtype=torch.uint8, generator=rng)
    w_path = tmp_path / "weight.bin"
    s_path = tmp_path / "weight_scale.bin"
    w_path.write_bytes(w_cpu.numpy().tobytes())
    s_path.write_bytes(s_cpu.numpy().tobytes())

    import json
    import numpy as np
    slab_dir = tmp_path / "slab"
    manifest_path = convert_ple_to_direct_slab(
        weight_bin=w_path,
        scale_bin=s_path,
        out_dir=slab_dir,
        num_rows=num_rows,
        weight_row_bytes=w_row_bytes,
        scale_row_bytes=s_row_bytes,
    )
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"Slab created: stride={meta['slot_stride_bytes']} B (4KB aligned), rows={meta['num_rows']}")

    backend = DirectStoragePLEBackend(cuda_device=0, mode="auto")
    assert backend.attach_slab(slab_dir, expected_rows=num_rows)
    print(f"DirectStoragePLEBackend active backend: {backend.backend}")

    # Test 16 random rows bit-exact verification
    test_ids = np.array([0, 1, 7, 13, 255, 512, 1023, 1024, 1777, 2048, 3001, 3333, 3999, 4095, 42, 999], dtype=np.int64)
    w_pin = torch.empty((len(test_ids), w_row_bytes), dtype=torch.uint8, pin_memory=True)
    s_pin = torch.empty((len(test_ids), s_row_bytes), dtype=torch.uint8, pin_memory=True)
    w_gpu = torch.empty((len(test_ids), w_row_bytes), device=dev, dtype=torch.uint8)
    s_gpu = torch.empty((len(test_ids), s_row_bytes), device=dev, dtype=torch.uint8)
    backend.read_slab_rows_to_planes(test_ids, w_pin, s_pin)
    w_gpu.copy_(w_pin, non_blocking=True)
    s_gpu.copy_(s_pin, non_blocking=True)
    torch.cuda.synchronize()

    idx_t = torch.tensor(test_ids.tolist(), dtype=torch.long)
    assert torch.equal(w_gpu.cpu(), w_cpu[idx_t]), "Weight plane mismatch!"
    assert torch.equal(s_gpu.cpu(), s_cpu[idx_t]), "Scale plane mismatch!"
    print("Bit-exact DirectStorage PLE slab gather: PASS (0 byte diffs)")

    # Latency benchmark (16 scattered 4KB rows -> GPU VRAM)
    for _ in range(10):
        backend.read_slab_rows_to_planes(test_ids, w_pin, s_pin)
        w_gpu.copy_(w_pin, non_blocking=True)
        s_gpu.copy_(s_pin, non_blocking=True)
    torch.cuda.synchronize()
    iters = 100
    t0 = time.perf_counter()
    for i in range(iters):
        ids = np.array([(i * 37 + j * 131) % num_rows for j in range(16)], dtype=np.int64)
        backend.read_slab_rows_to_planes(ids, w_pin, s_pin)
        w_gpu.copy_(w_pin, non_blocking=True)
        s_gpu.copy_(s_pin, non_blocking=True)
    torch.cuda.synchronize()
    us_step = (time.perf_counter() - t0) * 1e6 / iters
    print(f"DirectStorage PLE 16x4KB scattered gather -> VRAM: {us_step:.1f} us/step ({us_step/16:.1f} us/row)")

print("\nALL BASELINE VERIFICATION CHECKS PASSED!")
