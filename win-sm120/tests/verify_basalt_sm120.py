import json
import os
import tempfile
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np
import torch
import torch.nn.functional as F

import vllm._C_stable_libtorch  # noqa: F401
import vllm._moe_C_stable_libtorch  # noqa: F401
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import run_cutlass_moe_fp4
from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
    QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    hc_gate_mix,
    hc_up_gate_mix,
    hc_up_gate_mix_supported,
)
from vllm.models.qwen4_exp.nvidia.ple_direct_storage import (
    DirectStoragePLEBackend,
    convert_ple_to_direct_slab,
    lock_host_tensor_windows,
)
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLEGroupedNorm
from vllm.models.qwen4_exp.nvidia.screened_lm_head import ScreenedBF16LMHead

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(dev)
print(f"=== GPU 0: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs) ===\n")

def bench_us(fn, warmup=15, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters

def quant_nvfp4_swizzled(x: torch.Tensor):
    amax = x.abs().max().float().clamp(min=1e-6)
    gs = ((448.0 * 6.0) / amax).to(torch.float32).reshape(1)
    out, sf = torch.ops._C.scaled_fp4_quant(x, gs, True)
    sf = sf.view(torch.float8_e4m3fn)
    return out, sf, gs

def dequant_nvfp4_ref(w_fp4: torch.Tensor, w_sf_swizzled: torch.Tensor, gscale: float, N: int, K: int):
    """Exact CPU/GPU reference dequantization of CUTLASS swizzled NVFP4 weights."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w_fp4.device, dtype=torch.float32,
    )
    lo = lut[(w_fp4[:N, :K // 2] & 0xF).long()]
    hi = lut[((w_fp4[:N, :K // 2] >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(N, K)
    # Unswizzle 128x4 scale layout
    rm = w_sf_swizzled.shape[0]
    rk = w_sf_swizzled.shape[1]
    sf = w_sf_swizzled.reshape(rm // 128, rk // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rm, rk)
    sf = sf[:N, :K // 16].float().repeat_interleave(16, dim=1)
    return vals * sf * gscale

# =========================================================================
# 1. SM120 NVFP4 W4A16 GEMV vs CUTLASS W4A4 GEMM
# =========================================================================
print("=== [1] Basalt SM120 NVFP4 W4A16 GEMV vs CUTLASS W4A4 GEMM (K=2048, N=4096) ===")
torch.manual_seed(7)
K, N = 2048, 4096
w_bf16 = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.5
w_fp4, w_sf, w_gs = quant_nvfp4_swizzled(w_bf16)
w_real_gscale = (1.0 / w_gs).to(torch.float32)
w_deq_fp32 = dequant_nvfp4_ref(w_fp4, w_sf, float(w_real_gscale.item()), N, K)
bias_t = torch.randn((N,), device=dev, dtype=torch.bfloat16) * 0.1

for M in (1, 2, 4, 8, 16):
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
    out_w4a16 = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    torch.ops._C.nvfp4_w4a16_gemv_sm120(out_w4a16, x, w_fp4, w_sf, w_real_gscale, bias_t)

    # Exact FP32 reference against true dequantized NVFP4 weights
    ref_exact = (x.float() @ w_deq_fp32.T + bias_t.float())
    cos_w4a16_exact = F.cosine_similarity(out_w4a16.float().flatten(), ref_exact.flatten(), dim=0).item()
    max_diff_exact = (out_w4a16.float() - ref_exact).abs().max().item()
    # Also compare vs unquantized BF16 reference
    ref_bf16 = (x.float() @ w_bf16.float().T + bias_t.float())
    cos_w4a16_bf16 = F.cosine_similarity(out_w4a16.float().flatten(), ref_bf16.flatten(), dim=0).item()

    # Baseline CUTLASS W4A4 (quant + gemm)
    a_amax = x.abs().max().float().clamp(min=1e-6)
    a_gs = ((448.0 * 6.0) / a_amax).to(torch.float32).reshape(1)
    alpha = (1.0 / (a_gs * w_gs)).to(torch.float32)
    out_cutlass = torch.empty((M, N), device=dev, dtype=torch.bfloat16)

    def run_cutlass():
        xf, xsf = torch.ops._C.scaled_fp4_quant(x, a_gs, True)
        torch.ops._C.cutlass_scaled_fp4_mm(out_cutlass, xf, w_fp4, xsf.view(torch.float8_e4m3fn), w_sf, alpha, bias_t)

    def run_basalt():
        torch.ops._C.nvfp4_w4a16_gemv_sm120(out_w4a16, x, w_fp4, w_sf, w_real_gscale, bias_t)

    run_cutlass()
    cos_cutlass_bf16 = F.cosine_similarity(out_cutlass.float().flatten(), ref_bf16.flatten(), dim=0).item()

    us_cutlass = bench_us(run_cutlass, warmup=10, iters=150)
    us_basalt = bench_us(run_basalt, warmup=10, iters=150)
    print(
        f"  M={M:2d}: CUTLASS W4A4={us_cutlass:6.1f} us (cos={cos_cutlass_bf16:.5f}) | "
        f"Basalt W4A16={us_basalt:5.1f} us (cos_bf16={cos_w4a16_bf16:.5f}, cos_exact={cos_w4a16_exact:.7f}, max_err={max_diff_exact:.4f}) "
        f"-> {us_cutlass/us_basalt:.2f}x faster!"
    )
    assert cos_w4a16_exact > 0.99995, f"W4A16 mismatch at M={M}!"

# =========================================================================
# 2. SM120 NVFP4 W4A16 Fused 2-Kernel PDL MoE vs 8-Kernel CUTLASS MoE
# =========================================================================
print("\n=== [2] Basalt SM120 NVFP4 W4A16 MoE vs CUTLASS W4A4 MoE (E=32, topk=8, K=2048, N=512) ===")
E, topk, Km, Nm = 32, 8, 2048, 512
w1_fp4_list, w1_sf_list, w1_gs_list = [], [], []
w2_fp4_list, w2_sf_list, w2_gs_list = [], [], []
w1_deq_list, w2_deq_list = [], []
for e in range(E):
    w1_b = torch.randn((2 * Nm, Km), device=dev, dtype=torch.bfloat16) * 0.3
    w2_b = torch.randn((Km, Nm), device=dev, dtype=torch.bfloat16) * 0.3
    p1, s1, g1 = quant_nvfp4_swizzled(w1_b)
    p2, s2, g2 = quant_nvfp4_swizzled(w2_b)
    w1_fp4_list.append(p1); w1_sf_list.append(s1); w1_gs_list.append(1.0 / g1)
    w2_fp4_list.append(p2); w2_sf_list.append(s2); w2_gs_list.append(1.0 / g2)
    w1_deq_list.append(dequant_nvfp4_ref(p1, s1, float((1.0 / g1).item()), 2 * Nm, Km))
    w2_deq_list.append(dequant_nvfp4_ref(p2, s2, float((1.0 / g2).item()), Km, Nm))

w1_fp4 = torch.stack(w1_fp4_list).contiguous()
w1_sf = torch.stack(w1_sf_list).contiguous()
w1_gscale = torch.cat(w1_gs_list).contiguous()
w2_fp4 = torch.stack(w2_fp4_list).contiguous()
w2_sf = torch.stack(w2_sf_list).contiguous()
w2_gscale = torch.cat(w2_gs_list).contiguous()

a1_gscale = torch.ones((E,), device=dev, dtype=torch.float32) * 10.0
a2_gscale = torch.ones((E,), device=dev, dtype=torch.float32) * 10.0
w1_alphas = (w1_gscale / a1_gscale).contiguous()
w2_alphas = (w2_gscale / a2_gscale).contiguous()

for M in (1, 4, 8):
    a_in = torch.randn((M, Km), device=dev, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(M)]).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((M, topk), device=dev, dtype=torch.float32), dim=-1)

    # Exact FP32 reference using exact dequantized NVFP4 expert weights
    ref_moe = torch.zeros((M, Km), device=dev, dtype=torch.float32)
    for m_i in range(M):
        for s_i in range(topk):
            eid = int(topk_ids[m_i, s_i].item())
            rw = float(topk_weights[m_i, s_i].item())
            gu = a_in[m_i].float() @ w1_deq_list[eid].T
            gate, up = gu[:Nm], gu[Nm:]
            inter_ref = F.silu(gate) * up
            ref_moe[m_i] += rw * (inter_ref @ w2_deq_list[eid].T)

    ws13 = torch.empty((M * topk, max(2 * Nm, Km)), device=dev, dtype=torch.bfloat16)
    ws2 = torch.empty((M * topk, Nm), device=dev, dtype=torch.bfloat16)
    out_basalt = torch.empty((M, Km), device=dev, dtype=torch.bfloat16)
    out_cutlass = torch.empty((M, Km), device=dev, dtype=torch.bfloat16)

    # Run Basalt fast path
    os.environ["VLLM_WIN_BASALT_NVFP4"] = "1"
    run_cutlass_moe_fp4(
        out_basalt, a_in, a1_gscale, w1_fp4, w1_sf, w1_alphas,
        a2_gscale, w2_fp4, w2_sf, w2_alphas, topk_weights, topk_ids,
        MoEActivation.SILU, ws13, ws2, M, Nm, Km, E, dev,
    )
    cos_b = F.cosine_similarity(out_basalt.float().flatten(), ref_moe.flatten(), dim=0).item()

    # Run baseline CUTLASS W4A4 MoE path
    os.environ["VLLM_WIN_BASALT_NVFP4"] = "0"
    run_cutlass_moe_fp4(
        out_cutlass, a_in, a1_gscale, w1_fp4, w1_sf, w1_alphas,
        a2_gscale, w2_fp4, w2_sf, w2_alphas, topk_weights, topk_ids,
        MoEActivation.SILU, ws13, ws2, M, Nm, Km, E, dev,
    )
    cos_c = F.cosine_similarity(out_cutlass.float().flatten(), ref_moe.flatten(), dim=0).item()

    os.environ["VLLM_WIN_BASALT_NVFP4"] = "0"
    us_cut = bench_us(lambda: run_cutlass_moe_fp4(
        out_cutlass, a_in, a1_gscale, w1_fp4, w1_sf, w1_alphas,
        a2_gscale, w2_fp4, w2_sf, w2_alphas, topk_weights, topk_ids,
        MoEActivation.SILU, ws13, ws2, M, Nm, Km, E, dev,
    ), warmup=10, iters=80)

    os.environ["VLLM_WIN_BASALT_NVFP4"] = "1"
    us_bas = bench_us(lambda: run_cutlass_moe_fp4(
        out_basalt, a_in, a1_gscale, w1_fp4, w1_sf, w1_alphas,
        a2_gscale, w2_fp4, w2_sf, w2_alphas, topk_weights, topk_ids,
        MoEActivation.SILU, ws13, ws2, M, Nm, Km, E, dev,
    ), warmup=10, iters=80)

    print(
        f"  M={M:2d}: CUTLASS W4A4 MoE={us_cut:6.1f} us (cos={cos_c:.5f}) | "
        f"Basalt W4A16 MoE={us_bas:5.1f} us (cos={cos_b:.6f}) -> {us_cut/us_bas:.2f}x faster!"
    )
    assert cos_b > 0.9999, f"Basalt MoE mismatch at M={M} (cos={cos_b})!"

# =========================================================================
# 3. 100% Bit-Exact Screened BF16 LM Head & 8-CTA Cluster Argmax (V=248320)
# =========================================================================
print("\n=== [3] Bit-Exact Screened BF16 LM Head & 8-CTA Cluster Argmax (V=248320, H=2048) ===")
V, H_lm = 248320, 2048
lm_w = torch.randn((V, H_lm), device=dev, dtype=torch.bfloat16) * 0.05
t_prep = time.perf_counter()
screened = ScreenedBF16LMHead(lm_w)
torch.cuda.synchronize()
print(f"  One-time GPU screen prep (248K x 2048): {(time.perf_counter()-t_prep)*1e3:.1f} ms")

# Verify 100% exact argmax across 32 random decode vectors
x_32 = torch.randn((32, H_lm), device=dev, dtype=torch.bfloat16)
exact_logits_32 = x_32.float() @ lm_w.float().T
exact_ids_32 = exact_logits_32.argmax(dim=-1)
exact_vals_32 = exact_logits_32.max(dim=-1).values
scr_ids_32, scr_vals_32 = screened.greedy_argmax(x_32)
matches = (scr_ids_32 == exact_ids_32).sum().item()
max_val_diff = (scr_vals_32 - exact_vals_32).abs().max().item()
print(f"  32-vector exactness test: {matches}/32 bit-exact argmax matches, max logit diff={max_val_diff:.6f}")
assert matches == 32 and max_val_diff < 1e-3, "Screened LM head argmax mismatch!"

for M in (1, 4):
    xh = torch.randn((M, H_lm), device=dev, dtype=torch.bfloat16)
    us_full = bench_us(lambda: F.linear(xh, lm_w).argmax(dim=-1), warmup=10, iters=60)
    us_scr = bench_us(lambda: screened.greedy_argmax(xh), warmup=10, iters=60)
    print(f"  M={M}: Full BF16 LM Head + argmax={us_full:6.1f} us | Screened Exact={us_scr:6.1f} us -> {us_full/us_scr:.2f}x faster!")

# Cluster argmax test (including deliberate ties)
logits_tie = torch.randn((4, V), device=dev, dtype=torch.float32)
logits_tie[0, 12345] = 99.0
logits_tie[0, 200000] = 99.0  # tie -> must pick lowest ID 12345!
out_arg = torch.empty((4,), device=dev, dtype=torch.int64)
torch.ops._C.cluster_argmax_sm120(logits_tie, out_arg)
ref_arg = logits_tie.argmax(dim=-1)
assert torch.equal(out_arg, ref_arg) and out_arg[0].item() == 12345
us_torch_arg = bench_us(lambda: logits_tie.argmax(dim=-1), warmup=10, iters=200)
us_clust_arg = bench_us(lambda: torch.ops._C.cluster_argmax_sm120(logits_tie, out_arg), warmup=10, iters=200)
print(f"  8-CTA Cluster Argmax (4x248K): torch.argmax={us_torch_arg:.1f} us | cluster_argmax={us_clust_arg:.1f} us (exact tie-break PASS)")

# =========================================================================
# 4. Native SM120 Fused hc_up_gate_mix vs Unfused F.linear + hc_gate_mix
# =========================================================================
print("\n=== [4] SM120 Fused hc_up_gate_mix vs Unfused (H=2560, R=320) ===")
H_hc, R_hc = 2560, 320
w_up = torch.randn((4 * H_hc, R_hc), device=dev, dtype=torch.bfloat16) * 0.2
assert hc_up_gate_mix_supported(w_up, 4), "hc_up_gate_mix_supported should be True on SM120!"
for M in (1, 4, 16):
    lr = torch.randn((M, R_hc), device=dev, dtype=torch.bfloat16) * 0.5
    xn = torch.randn((M, 4 * H_hc), device=dev, dtype=torch.bfloat16) * 0.5
    out_fused = hc_up_gate_mix(lr, xn, w_up)
    ref_hc = (torch.sigmoid(lr.float() @ w_up.float().T) * xn.float()).view(M, 4, H_hc).mean(dim=1)
    cos_hc = F.cosine_similarity(out_fused.float().flatten(), ref_hc.flatten(), dim=0).item()
    max_err_hc = (out_fused.float() - ref_hc).abs().max().item()
    us_unfused = bench_us(lambda: hc_gate_mix(xn, F.linear(lr, w_up), 4), warmup=10, iters=150)
    us_fused = bench_us(lambda: hc_up_gate_mix(lr, xn, w_up), warmup=10, iters=150)
    print(f"  M={M:2d}: Unfused={us_unfused:5.1f} us | SM120 Fused={us_fused:5.1f} us ({us_unfused/us_fused:.2f}x) | cos={cos_hc:.7f}, max_err={max_err_hc:.4f}")
    assert cos_hc > 0.99995

# =========================================================================
# 5. SM120 Skinny GEMM Plan Check + Fused PLE GroupedNorm + DirectStorage Upgrades
# =========================================================================
print("\n=== [5] SM120 Skinny GEMM Plans, Fused PLE Norm & DirectStorage Upgrades ===")
assert (12, 0) in QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY
print(f"  QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(12, 0)]: {len(QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY[(12, 0)])} shapes registered")

gn = Qwen4ExpPLEGroupedNorm(4 * 2048, 1e-6, 2048, torch.bfloat16).to(dev)
x_gn = torch.randn((4, 4 * 2048), device=dev, dtype=torch.bfloat16)
y_gn = gn(x_gn)
ref_gn = (x_gn.float().unflatten(-1, (4, 2048)) * torch.rsqrt(x_gn.float().unflatten(-1, (4, 2048)).square().mean(-1, keepdim=True) + 1e-6)).flatten(-2) * (1.0 + gn.weight.float())
assert F.cosine_similarity(y_gn.float().flatten(), ref_gn.flatten(), dim=0).item() > 0.99999
print("  Fused PDL Qwen4ExpPLEGroupedNorm: PASS (cos > 0.99999)")

pin_test = torch.empty((1024, 1024), dtype=torch.uint8)
locked = lock_host_tensor_windows(pin_test)
print(f"  Windows VirtualLock working-set pin (1 MiB): {locked}")

with tempfile.TemporaryDirectory(prefix="ple_v2_") as tmp:
    tp = Path(tmp)
    num_rows, wb, sb = 2048, 2560, 320
    w_cpu = torch.randint(0, 256, (num_rows, wb), dtype=torch.uint8)
    s_cpu = torch.randint(0, 256, (num_rows, sb), dtype=torch.uint8)
    (tp / "w.bin").write_bytes(w_cpu.numpy().tobytes())
    (tp / "s.bin").write_bytes(s_cpu.numpy().tobytes())
    convert_ple_to_direct_slab(
        weight_bin=tp / "w.bin", scale_bin=tp / "s.bin", out_dir=tp / "slab",
        num_rows=num_rows, weight_row_bytes=wb, scale_row_bytes=sb,
    )
    be = DirectStoragePLEBackend(cuda_device=0, mode="auto")
    assert be.attach_slab(tp / "slab", expected_rows=num_rows)
    ids = np.array([0, 5, 19, 128, 512, 1023, 1500, 2047] * 2, dtype=np.int64)
    meta = json.loads((tp / "slab" / "ple_slab.json").read_text())
    rec_bytes = meta["scale_offset_bytes"] + meta["scale_bytes"]
    gpu_buf = torch.empty((len(ids), rec_bytes), device=dev, dtype=torch.uint8)
    w_b, s_o, s_b = be.read_slab_rows_direct_to_gpu(ids, gpu_buf)
    torch.cuda.synchronize()
    idx_t = torch.tensor(ids.tolist())
    assert torch.equal(gpu_buf[:, :w_b].cpu(), w_cpu[idx_t])
    assert torch.equal(gpu_buf[:, s_o : s_o + s_b].cpu(), s_cpu[idx_t])
    us_dgpu = bench_us(lambda: be.read_slab_rows_direct_to_gpu(ids, gpu_buf), warmup=10, iters=100)
    print(f"  DirectStorage 1-hop read_slab_rows_direct_to_gpu (16x4KB): {us_dgpu:.1f} us/step ({us_dgpu/16:.1f} us/row) — BIT-EXACT PASS")
    be.close()

print("\nALL BASALT SM120 VERIFICATION & BENCHMARK CHECKS PASSED!")
