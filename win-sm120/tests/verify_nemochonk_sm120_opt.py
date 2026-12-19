import os
import sys
import time
import math
import torch

# Ensure vllm-source is imported first (before site-packages)
SRC = r"C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\vllm-source"
sys.path.insert(0, SRC)

# Load freshly built _C_stable_libtorch.pyd directly before importing vllm
BUILD_PYD = os.path.join(
    SRC, "build", "temp.win-amd64-cpython-313", "Release", "_C_stable_libtorch.pyd"
)
import shutil

LOCAL_PYD = os.path.join(SRC, "vllm", "_C_stable_libtorch.pyd")
if os.path.exists(BUILD_PYD):
    shutil.copy2(BUILD_PYD, LOCAL_PYD)
    print(f"Loaded fresh _C_stable_libtorch.pyd ({os.path.getsize(LOCAL_PYD)/1e6:.1f} MB)")

import vllm._C_stable_libtorch  # noqa: F401  registers torch.ops._C

DEV = torch.device("cuda:0")  # With CUDA_VISIBLE_DEVICES=1, cuda:0 is RTX 5080 (SM120)
print(f"Device: {torch.cuda.get_device_name(DEV)} cap={torch.cuda.get_device_capability(DEV)}")


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(DEV)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize(DEV)
    return s.elapsed_time(e) * 1000.0 / iters  # microseconds


def test_mxfp4_moe_grouped():
    print("\n=== 1. MXFP4 MoE Expert-Deduplicated Grouped Kernel ===")
    torch.manual_seed(42)
    M, K, N, E, topk = 4, 768, 4096, 512, 10
    clamp_scale = 16.0
    a = torch.randn((M, K), dtype=torch.bfloat16, device=DEV) * 0.25
    w1_fp4 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=DEV)
    w1_sf = torch.randint(120, 128, (E, N, K // 32), dtype=torch.uint8, device=DEV)
    w2_fp4 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8, device=DEV)
    w2_sf = torch.randint(120, 128, (E, K, N // 32), dtype=torch.uint8, device=DEV)
    topk_w = torch.softmax(torch.randn((M, topk), device=DEV), dim=-1).float()

    # Realistic 35% shared experts across the 4 MTP tokens
    base_e = torch.randperm(E, device=DEV)[:16].to(torch.int32)
    topk_ids = torch.stack(
        [base_e[torch.randperm(16, device=DEV)[:topk]] for _ in range(M)]
    ).contiguous()
    uniq_cnt = torch.unique(topk_ids).numel()

    ws = torch.empty((M * topk, N), dtype=torch.bfloat16, device=DEV)
    meta_ws = torch.empty((3 * 512 + 8) + 32 * 4096, dtype=torch.int32, device=DEV)
    out_ungrouped = torch.empty((M, K), dtype=torch.bfloat16, device=DEV)
    out_grouped = torch.empty((M, K), dtype=torch.bfloat16, device=DEV)

    torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_ungrouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, None
    )
    torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_grouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, meta_ws
    )
    torch.cuda.synchronize(DEV)

    diff = (out_ungrouped.float() - out_grouped.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out_ungrouped.float().flatten(), out_grouped.float().flatten(), dim=0
    ).item()
    print(f"  M={M}, topk={topk}, uniq_experts={uniq_cnt}/{M*topk}: max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}, cos={cos:.7f}")
    assert cos > 0.99999, f"MoE grouped accuracy mismatch: cos={cos}"

    t_ungrp = bench(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_ungrouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, None
    ))
    t_grp = bench(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_grouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, meta_ws
    ))
    print(f"  Latency warm-L2 ({uniq_cnt}/{M*topk} uniq): ungrouped={t_ungrp:.1f} us -> grouped={t_grp:.1f} us ({t_ungrp/t_grp:.2f}x)")

    # Cold-L2 benchmark (simulates 28 layers streaming cold from GDDR7)
    flush = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=DEV)
    def bench_cold(fn, iters=20):
        fn()
        torch.cuda.synchronize(DEV)
        total_ms = 0.0
        for _ in range(iters):
            flush.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(DEV)
            total_ms += s.elapsed_time(e)
        return total_ms * 1000.0 / iters

    tc_u = bench_cold(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_ungrouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, None
    ))
    tc_g = bench_cold(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_grouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, topk_ids, clamp_scale, meta_ws
    ))
    print(f"  Latency COLD-L2 ({uniq_cnt}/{M*topk} uniq): ungrouped={tc_u:.1f} us -> grouped={tc_g:.1f} us ({tc_u/tc_g:.2f}x)")

    # Also test realistic ~28/40 uniq (30% overlap) cold-L2
    ids30 = torch.stack(
        [torch.randperm(E, device=DEV)[:topk].to(torch.int32) for _ in range(M)]
    )
    # Force 3 shared experts across all 4 tokens -> ~28-31 unique
    ids30[:, :3] = torch.tensor([5, 17, 42], dtype=torch.int32, device=DEV)
    u30 = torch.unique(ids30).numel()
    tc_u30 = bench_cold(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_ungrouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, ids30, clamp_scale, None
    ))
    tc_g30 = bench_cold(lambda: torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
        out_grouped, ws, a, w1_fp4, w1_sf, w2_fp4, w2_sf, topk_w, ids30, clamp_scale, meta_ws
    ))
    print(f"  Latency COLD-L2 ({u30}/{M*topk} uniq): ungrouped={tc_u30:.1f} us -> grouped={tc_g30:.1f} us ({tc_u30/tc_g30:.2f}x)")


def test_mxfp8_gemv_fused_clamp():
    print("\n=== 2. MXFP8 W8A16 GEMV + Fused Clamped-ReLU2 Epilogue ===")
    from vllm.models.mistral.mistral_large5.nvidia.mlp import _clamped_relu2
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale

    torch.manual_seed(7)
    for M, N, K in [(1, 12288, 3072), (4, 12288, 3072), (4, 4096, 3072)]:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=DEV) * 0.2
        w_f = torch.randn((N, K), dtype=torch.bfloat16, device=DEV) * 0.5
        w_fp8 = w_f.to(torch.float8_e4m3fn)
        w_sf_lin = torch.randint(123, 129, (N, K // 32), dtype=torch.uint8, device=DEV)
        w_sf_swiz = swizzle_mxfp8_scale(w_sf_lin, M=N, K=K).view(torch.uint8).contiguous()

        out_plain = torch.empty((M, N), dtype=torch.bfloat16, device=DEV)
        out_fused = torch.empty((M, N), dtype=torch.bfloat16, device=DEV)
        torch.ops._C.mxfp8_w8a16_gemv_sm120(out_plain, x, w_fp8, w_sf_swiz, None, 0.0)
        ref_act = _clamped_relu2(out_plain, 16.0)
        torch.ops._C.mxfp8_w8a16_gemv_sm120(out_fused, x, w_fp8, w_sf_swiz, None, 16.0)
        torch.cuda.synchronize(DEV)

        # Also compare against exact FP32 reference
        sf_f32 = (w_sf_lin.to(torch.int32) << 23).view(torch.float32)
        w_deq = (w_fp8.float().view(N, K // 32, 32) * sf_f32.unsqueeze(-1)).reshape(N, K)
        ref_mm = (x.float() @ w_deq.T).to(torch.bfloat16)
        ref_mm_act = _clamped_relu2(ref_mm, 16.0)
        diff_vs_split = (out_fused.float() - ref_act.float()).abs().max().item()
        cos_vs_fp32 = torch.nn.functional.cosine_similarity(
            out_fused.float().flatten(), ref_mm_act.float().flatten(), dim=0
        ).item()

        t_split = bench(lambda: (
            torch.ops._C.mxfp8_w8a16_gemv_sm120(out_plain, x, w_fp8, w_sf_swiz, None, 0.0),
            _clamped_relu2(out_plain, 16.0),
        ))
        t_fused = bench(lambda: torch.ops._C.mxfp8_w8a16_gemv_sm120(
            out_fused, x, w_fp8, w_sf_swiz, None, 16.0
        ))
        print(f"  M={M}, N={N}, K={K}: max_diff_vs_split={diff_vs_split:.5f}, cos_vs_fp32={cos_vs_fp32:.7f}, split={t_split:.1f} us -> fused={t_fused:.1f} us ({t_split/t_fused:.2f}x)")
        assert cos_vs_fp32 > 0.9999


def test_rmsnorm_gated_silu():
    print("\n=== 3. PDL-Chained RMSNormGated(group_size=64, silu, post-gate) ===")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated

    torch.manual_seed(11)
    M, D, G = 4, 24 * 64, 64
    x = torch.randn((M, D), dtype=torch.bfloat16, device=DEV)
    gate = torch.randn((M, D), dtype=torch.bfloat16, device=DEV)
    with set_current_vllm_config(VllmConfig()):
        norm = RMSNormGated(D, eps=1e-5, group_size=G, norm_before_gate=False, activation="silu", device=DEV, dtype=torch.bfloat16)
    norm.weight.data.uniform_(0.5, 1.5)

    ref = norm(x, gate)
    out = torch.empty_like(x)
    torch.ops._C.rmsnorm_gated_silu_sm120(out, x, gate, norm.weight, 1e-5, G)
    torch.cuda.synchronize(DEV)

    diff = (out.float() - ref.float()).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    t_ref = bench(lambda: norm(x, gate))
    t_sm120 = bench(lambda: torch.ops._C.rmsnorm_gated_silu_sm120(out, x, gate, norm.weight, 1e-5, G))
    print(f"  M={M}, D={D}: max_diff={diff:.6f}, cos={cos:.7f}, Triton={t_ref:.1f} us -> SM120={t_sm120:.1f} us ({t_ref/t_sm120:.2f}x)")
    assert cos > 0.99999


def test_fp8_paged_mqa_logits():
    print("\n=== 4. Native SM120a CUDA H=4, D=128 FP8 Paged MQA Indexer ===")
    from vllm.utils.sm120_mqa_logits import _fp8_paged_mqa_logits_decode_kernel

    torch.manual_seed(19)
    B, NEXT_N, H, D = 1, 4, 4, 128
    BLOCK_SIZE = 64
    SEQ_LEN = 16384
    NUM_BLOCKS = 300
    MAX_MODEL_LEN = 32768
    N_SPLITS = 64

    q = (torch.randn((B, NEXT_N, H, D), device=DEV) * 0.5).to(torch.float8_e4m3fn)
    kv_3d = torch.empty((NUM_BLOCKS, BLOCK_SIZE, D + 4), dtype=torch.uint8, device=DEV)
    kv_fp8_part = (torch.randn((NUM_BLOCKS, BLOCK_SIZE, D), device=DEV) * 0.5).to(torch.float8_e4m3fn)
    kv_3d[:, :, :D] = kv_fp8_part.view(torch.uint8)
    # Packed block layout: [BLOCK_SIZE * D bytes of FP8 | BLOCK_SIZE * 4 bytes of FP32 scales]
    kv_packed = torch.empty((NUM_BLOCKS, BLOCK_SIZE * (D + 4)), dtype=torch.uint8, device=DEV)
    kv_packed[:, : BLOCK_SIZE * D] = kv_fp8_part.view(torch.uint8).reshape(NUM_BLOCKS, -1)
    scales = torch.rand((NUM_BLOCKS, BLOCK_SIZE), dtype=torch.float32, device=DEV) * 0.5 + 0.1
    kv_packed[:, BLOCK_SIZE * D :] = scales.view(torch.uint8).reshape(NUM_BLOCKS, -1)

    weights = torch.randn((B * NEXT_N, H), dtype=torch.float32, device=DEV)
    ctx_lens = torch.tensor([SEQ_LEN], dtype=torch.int32, device=DEV)
    block_tables = torch.arange(NUM_BLOCKS, dtype=torch.int32, device=DEV).unsqueeze(0)

    out_triton = torch.zeros((B * NEXT_N, MAX_MODEL_LEN), dtype=torch.float32, device=DEV)
    out_cuda = torch.zeros((B * NEXT_N, MAX_MODEL_LEN), dtype=torch.float32, device=DEV)

    kv_val = kv_packed.view(torch.float8_e4m3fn)
    kv_scale = kv_packed.view(torch.float32)
    scale_off = (BLOCK_SIZE * D) // 4

    _fp8_paged_mqa_logits_decode_kernel[(B * NEXT_N, N_SPLITS)](
        q, kv_val, kv_scale, weights, ctx_lens, block_tables, ctx_lens, out_triton,
        q.stride(0), q.stride(1), q.stride(2), weights.stride(0),
        kv_val.stride(0), kv_scale.stride(0), scale_off,
        block_tables.stride(0), out_triton.stride(0),
        NUM_BLOCKS, MAX_MODEL_LEN,
        NUM_HEADS=H, H_PAD=16, HEAD_SIZE=D, BLOCK_SIZE=BLOCK_SIZE, BLOCK_KV=64,
        N_SPLITS=N_SPLITS, NEXT_N=NEXT_N, CTX_PER_ROW=False, HAS_INDICES=False,
        num_warps=4,
    )
    torch.ops._C.fp8_paged_mqa_logits_sm120(
        out_cuda, q.view(torch.uint8), kv_packed, kv_scale, weights, ctx_lens,
        block_tables, None, scale_off, MAX_MODEL_LEN, N_SPLITS, NEXT_N, False
    )
    torch.cuda.synchronize(DEV)

    diff = (out_triton[:, :SEQ_LEN] - out_cuda[:, :SEQ_LEN]).abs()
    cos = torch.nn.functional.cosine_similarity(
        out_triton[:, :SEQ_LEN].flatten(), out_cuda[:, :SEQ_LEN].flatten(), dim=0
    ).item()
    t_tri = bench(lambda: _fp8_paged_mqa_logits_decode_kernel[(B * NEXT_N, N_SPLITS)](
        q, kv_val, kv_scale, weights, ctx_lens, block_tables, ctx_lens, out_triton,
        q.stride(0), q.stride(1), q.stride(2), weights.stride(0),
        kv_val.stride(0), kv_scale.stride(0), scale_off,
        block_tables.stride(0), out_triton.stride(0),
        NUM_BLOCKS, MAX_MODEL_LEN,
        NUM_HEADS=H, H_PAD=16, HEAD_SIZE=D, BLOCK_SIZE=BLOCK_SIZE, BLOCK_KV=64,
        N_SPLITS=N_SPLITS, NEXT_N=NEXT_N, CTX_PER_ROW=False, HAS_INDICES=False,
        num_warps=4,
    ))
    t_cu = bench(lambda: torch.ops._C.fp8_paged_mqa_logits_sm120(
        out_cuda, q.view(torch.uint8), kv_packed, kv_scale, weights, ctx_lens,
        block_tables, None, scale_off, MAX_MODEL_LEN, N_SPLITS, NEXT_N, False
    ))
    print(f"  seq={SEQ_LEN}, M={NEXT_N}: max_diff={diff.max().item():.6f}, cos={cos:.7f}, Triton={t_tri:.1f} us -> SM120 CUDA={t_cu:.1f} us ({t_tri/t_cu:.2f}x)")
    assert cos > 0.99999


def test_sparse_mqa_fp8_decode():
    print("\n=== 5. Native SM120a CUDA fp8_ds_mla SparseMQA Decode ===")
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import _run_sparse_mqa

    torch.manual_seed(29)
    S_Q, H, D = 4, 16, 256
    S_KV, TOPK = 8192, 2048
    sm_scale = 1.0 / math.sqrt(D)

    q = torch.randn((S_Q, H, D), dtype=torch.bfloat16, device=DEV) * 0.25
    kv_u8 = torch.empty((S_KV, 1, 528), dtype=torch.uint8, device=DEV)
    kv_fp8 = (torch.randn((S_KV, 512), device=DEV) * 0.5).to(torch.float8_e4m3fn)
    kv_u8[:, 0, :512] = kv_fp8.view(torch.uint8)
    # Power-of-two FP32 scales
    sc = (2.0 ** torch.randint(-4, 2, (S_KV, 4), device=DEV)).float()
    kv_u8[:, 0, 512:] = sc.view(torch.uint8)

    indices = torch.randint(0, S_KV, (S_Q, 1, TOPK), dtype=torch.int32, device=DEV)
    # Put some -1 padding in last row to test masking + valid_counts
    indices[3, 0, 500:] = -1
    topk_len = torch.tensor([2048, 2048, 1500, 500], dtype=torch.int32, device=DEV)

    out_tri, _, lse_tri = _run_sparse_mqa(q, kv_u8, indices, sm_scale, None, topk_len, None, None, is_fp8=True)

    out_cu = torch.empty_like(q)
    lse_cu = torch.empty((S_Q, H), dtype=torch.float32, device=DEV)
    n_splits = 32
    p_out = torch.empty((S_Q, H, n_splits, D), dtype=torch.float32, device=DEV)
    p_lse = torch.empty((S_Q, H, n_splits), dtype=torch.float32, device=DEV)

    torch.ops._C.sparse_mqa_fp8_decode_sm120(
        out_cu, lse_cu, p_out, p_lse, q, kv_u8.squeeze(1), indices.squeeze(1), topk_len, sm_scale, n_splits
    )
    torch.cuda.synchronize(DEV)

    diff = (out_tri.float() - out_cu.float()).abs()
    lse_diff = (lse_tri - lse_cu).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out_tri.float().flatten(), out_cu.float().flatten(), dim=0).item()
    t_tri = bench(lambda: _run_sparse_mqa(q, kv_u8, indices, sm_scale, None, topk_len, out_tri, None, is_fp8=True))
    t_cu = bench(lambda: torch.ops._C.sparse_mqa_fp8_decode_sm120(
        out_cu, lse_cu, p_out, p_lse, q, kv_u8.squeeze(1), indices.squeeze(1), topk_len, sm_scale, n_splits
    ))
    print(f"  M={S_Q}, H={H}, topk={TOPK}: max_diff={diff.max().item():.5f}, lse_diff={lse_diff:.5f}, cos={cos:.7f}, Triton={t_tri:.1f} us -> SM120 CUDA={t_cu:.1f} us ({t_tri/t_cu:.2f}x)")
    assert cos > 0.9999, f"SparseMQA mismatch: cos={cos}"


if __name__ == "__main__":
    test_mxfp4_moe_grouped()
    test_mxfp8_gemv_fused_clamp()
    test_rmsnorm_gated_silu()
    test_fp8_paged_mqa_logits()
    test_sparse_mqa_fp8_decode()
    print("\nALL 5 SM120a KERNEL SUITES VERIFIED!")
