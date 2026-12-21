# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SM120 / CUDA Triton FP8 MQA logits kernels for DSA Sparse Indexer.

Provides drop-in replacements for DeepGEMM's `fp8_fp4_mqa_logits` (prefill),
`fp8_fp4_paged_mqa_logits` (decode / MTP verify, 100% CUDA-graph safe), and
`get_paged_mqa_logits_metadata` on CUDA platforms without DeepGEMM (e.g.,
Windows SM120 Blackwell). Uses hardware FP8 Tensor Cores via `tl.dot`.
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.worker.workspace import current_workspace_manager


@triton.jit
def _fp8_mqa_logits_prefill_kernel(
    q_ptr,  # fp8 [M, H, D]
    k_ptr,  # fp8 [N, D]
    k_scale_ptr,  # fp32 [N]
    weights_ptr,  # fp32 [M, H]
    ks_ptr,  # int32 [M]
    ke_ptr,  # int32 [M]
    logits_ptr,  # fp32/bf16 [M, max_seqlen_k]
    stride_q_m,
    stride_q_h,
    stride_k_n,
    stride_w_m,
    stride_logits_m,
    num_k_tokens,
    max_seqlen_k,
    NUM_HEADS: tl.constexpr,
    H_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    tile_id = tl.program_id(1)

    ks = tl.load(ks_ptr + m)
    ke = tl.load(ke_ptr + m)
    row_len = ke - ks
    kv_start = tile_id * BLOCK_KV
    if kv_start >= row_len:
        return

    h = tl.arange(0, H_PAD)
    h_mask = h < NUM_HEADS
    d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        q_ptr + m * stride_q_m + h[:, None] * stride_q_h + d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    )
    w = tl.load(
        weights_ptr + m * stride_w_m + h,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    pos = kv_start + tl.arange(0, BLOCK_KV)
    k_idx = ks + pos
    mask_pos = (pos < row_len) & (pos < max_seqlen_k) & (k_idx >= 0) & (k_idx < num_k_tokens)

    k = tl.load(
        k_ptr + k_idx[:, None].to(tl.int64) * stride_k_n + d[None, :],
        mask=mask_pos[:, None],
        other=0.0,
    )
    k_sc = tl.load(
        k_scale_ptr + k_idx.to(tl.int64),
        mask=mask_pos,
        other=0.0,
    ).to(tl.float32)

    # Hardware FP8 Tensor Core dot: [BLOCK_KV, HEAD_DIM] x [HEAD_DIM, H_PAD] -> [BLOCK_KV, H_PAD] fp32
    s = tl.dot(k, tl.trans(q))
    s = tl.maximum(s, 0.0)
    s = s * w[None, :]
    s = tl.sum(s, axis=1) * k_sc

    tl.store(
        logits_ptr + m.to(tl.int64) * stride_logits_m + pos,
        s.to(logits_ptr.dtype.element_ty),
        mask=mask_pos,
    )


@triton.jit
def _fp8_mqa_logits_prefill_tiled_kernel(
    q_ptr,  # fp8 [M, H, D]
    k_ptr,  # fp8 [N, D]
    k_scale_ptr,  # fp32 [N]
    weights_ptr,  # fp32 [M, H]
    ks_ptr,  # int32 [M]
    ke_ptr,  # int32 [M]
    logits_ptr,  # fp32/bf16 [M, max_seqlen_k]
    stride_q_m,
    stride_q_h,
    stride_k_n,
    stride_w_m,
    stride_logits_m,
    num_q,
    num_k_tokens,
    max_seqlen_k,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    tile_m = tl.program_id(0)
    tile_kv = tl.program_id(1)
    m0 = tile_m * BLOCK_M
    ms = m0 + tl.arange(0, BLOCK_M)
    m_ok = ms < num_q
    ks_0 = tl.load(ks_ptr + m0)
    ks_v = tl.load(ks_ptr + ms, mask=m_ok, other=ks_0)
    ke_v = tl.load(ke_ptr + ms, mask=m_ok, other=ks_0)
    row_len = ke_v - ks_v
    max_len = tl.max(row_len, axis=0)
    kv_start = tile_kv * BLOCK_KV
    if kv_start >= max_len:
        return

    d = tl.arange(0, HEAD_DIM)
    pos = kv_start + tl.arange(0, BLOCK_KV)
    same_ks = tl.sum((ks_v != ks_0).to(tl.int32), axis=0) == 0
    if same_ks:
        k_idx = ks_0 + pos
        k_ok = (pos < max_len) & (pos < max_seqlen_k) & (k_idx >= 0) & (k_idx < num_k_tokens)
        k = tl.load(
            k_ptr + k_idx[:, None].to(tl.int64) * stride_k_n + d[None, :],
            mask=k_ok[:, None],
            other=0.0,
        )
        k_sc = tl.load(
            k_scale_ptr + k_idx.to(tl.int64),
            mask=k_ok,
            other=0.0,
        ).to(tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_KV), dtype=tl.float32)
        for hi in tl.static_range(NUM_HEADS):
            q_h = tl.load(
                q_ptr + ms[:, None].to(tl.int64) * stride_q_m + hi * stride_q_h + d[None, :],
                mask=m_ok[:, None],
                other=0.0,
            )
            w_h = tl.load(
                weights_ptr + ms.to(tl.int64) * stride_w_m + hi,
                mask=m_ok,
                other=0.0,
            ).to(tl.float32)
            s = tl.dot(q_h, tl.trans(k))
            acc += tl.maximum(s, 0.0) * w_h[:, None]
        acc = acc * k_sc[None, :]
        out_ok = (
            m_ok[:, None]
            & (pos[None, :] < row_len[:, None])
            & (pos[None, :] < max_seqlen_k)
            & (k_idx[None, :] >= 0)
            & (k_idx[None, :] < num_k_tokens)
        )
        tl.store(
            logits_ptr + ms[:, None].to(tl.int64) * stride_logits_m + pos[None, :],
            acc.to(logits_ptr.dtype.element_ty),
            mask=out_ok,
        )
    else:
        for local_m in range(BLOCK_M):
            m = m0 + local_m
            if m < num_q:
                ks = tl.load(ks_ptr + m)
                ke = tl.load(ke_ptr + m)
                rl = ke - ks
                if kv_start < rl:
                    k_idx = ks + pos
                    ok = (
                        (pos < rl)
                        & (pos < max_seqlen_k)
                        & (k_idx >= 0)
                        & (k_idx < num_k_tokens)
                    )
                    k = tl.load(
                        k_ptr + k_idx[:, None].to(tl.int64) * stride_k_n + d[None, :],
                        mask=ok[:, None],
                        other=0.0,
                    )
                    sc = tl.load(
                        k_scale_ptr + k_idx.to(tl.int64),
                        mask=ok,
                        other=0.0,
                    ).to(tl.float32)
                    acc_row = tl.zeros((BLOCK_KV,), dtype=tl.float32)
                    for hi in tl.static_range(NUM_HEADS):
                        qh = tl.load(
                            q_ptr + m * stride_q_m + hi * stride_q_h + d
                        ).to(tl.float32)
                        wh = tl.load(
                            weights_ptr + m * stride_w_m + hi
                        ).to(tl.float32)
                        s = tl.sum(k.to(tl.float32) * qh[None, :], axis=1)
                        acc_row += tl.maximum(s, 0.0) * wh
                    acc_row *= sc
                    tl.store(
                        logits_ptr + m.to(tl.int64) * stride_logits_m + pos,
                        acc_row.to(logits_ptr.dtype.element_ty),
                        mask=ok,
                    )


@triton.jit
def _fp8_paged_mqa_logits_decode_kernel(
    q_ptr,  # fp8 [B, NEXT_N, H, D]
    kv_val_ptr,  # fp8 [num_blocks, block_size*(D+4)]
    kv_scale_ptr,  # fp32 [num_blocks, block_size*(D+4)//4]
    weights_ptr,  # fp32 [B*NEXT_N, H]
    ctx_lens_ptr,  # int32 [B*NEXT_N] or [B]
    block_tables_ptr,  # int32 [B_bt, max_blocks]
    indices_ptr,  # int32 [B*NEXT_N] (optional varlen req idx)
    logits_ptr,  # fp32/bf16 [B*NEXT_N, max_model_len]
    stride_q_b,
    stride_q_n,
    stride_q_h,
    stride_w_row,
    stride_kvblk_fp8,
    stride_kvblk_f32,
    scale_region_off,
    stride_bt_b,
    stride_logits_row,
    max_blocks,
    max_model_len,
    NUM_HEADS: tl.constexpr,
    H_PAD: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    N_SPLITS: tl.constexpr,
    NEXT_N: tl.constexpr,
    CTX_PER_ROW: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    SKIP_BELOW_SEQ_LEN: tl.constexpr = 0,
):
    tl.static_assert(HEAD_SIZE % 4 == 0)
    row = tl.program_id(0)
    split = tl.program_id(1)
    b = row // NEXT_N
    n = row % NEXT_N

    if HAS_INDICES:
        bt_row = tl.load(indices_ptr + row)
    else:
        bt_row = b

    if CTX_PER_ROW:
        seq_len = tl.load(ctx_lens_ptr + row)
    else:
        seq_len = tl.load(ctx_lens_ptr + b) - NEXT_N + n + 1
    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)
    if SKIP_BELOW_SEQ_LEN > 0 and seq_len <= SKIP_BELOW_SEQ_LEN:
        return

    h = tl.arange(0, H_PAD)
    h_mask = h < NUM_HEADS
    d = tl.arange(0, HEAD_SIZE)

    q = tl.load(
        q_ptr
        + b * stride_q_b
        + n * stride_q_n
        + h[:, None] * stride_q_h
        + d[None, :],
        mask=h_mask[:, None],
        other=0.0,
    )
    w = tl.load(
        weights_ptr + row * stride_w_row + h,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    kv_col = tl.arange(0, BLOCK_KV)
    for kv_start in tl.range(split * BLOCK_KV, seq_len, N_SPLITS * BLOCK_KV):
        pos = kv_start + kv_col
        logical_blk = kv_start // BLOCK_SIZE
        blk_ok = (logical_blk < max_blocks) & (bt_row >= 0)
        mask_pos = (pos < seq_len) & blk_ok
        page = tl.load(
            block_tables_ptr + bt_row.to(tl.int64) * stride_bt_b + logical_blk,
            mask=blk_ok,
            other=0,
        ).to(tl.int64)
        pos_in_blk = pos - logical_blk * BLOCK_SIZE

        val_off = page * stride_kvblk_fp8 + pos_in_blk[:, None] * HEAD_SIZE + d[None, :]
        kv = tl.load(kv_val_ptr + val_off, mask=mask_pos[:, None], other=0.0)
        sc = tl.load(
            kv_scale_ptr + page * stride_kvblk_f32 + scale_region_off + pos_in_blk,
            mask=mask_pos,
            other=0.0,
        ).to(tl.float32)

        s = tl.dot(kv, tl.trans(q))
        s = tl.maximum(s, 0.0)
        s = s * w[None, :]
        s = tl.sum(s, axis=1) * sc
        tl.store(
            logits_ptr + row.to(tl.int64) * stride_logits_row + pos,
            s.to(logits_ptr.dtype.element_ty),
            mask=mask_pos,
        )


def triton_fp8_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    q_fp8, q_scale = q
    k_fp8, k_scale = kv
    assert q_scale is None, "SM120 Triton MQA logits expects FP8 Q with q_scale=None"
    M, num_heads, head_dim = q_fp8.shape
    num_k_tokens = k_fp8.shape[0]
    logits = torch.empty((M, max_seqlen_k), dtype=logits_dtype, device=q_fp8.device)
    if M == 0 or max_seqlen_k == 0:
        return logits

    if (
        M >= 16
        and num_heads <= 8
        and head_dim >= 16
        and (head_dim & (head_dim - 1)) == 0
        and os.getenv("VLLM_SM120_TILED_INDEXER_PREFILL", "1") != "0"
    ):
        BLOCK_M = 32
        BLOCK_KV = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(max_seqlen_k, BLOCK_KV))
        _fp8_mqa_logits_prefill_tiled_kernel[grid](
            q_fp8,
            k_fp8,
            k_scale,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            logits,
            q_fp8.stride(0),
            q_fp8.stride(1),
            k_fp8.stride(0),
            weights.stride(0),
            logits.stride(0),
            M,
            num_k_tokens,
            max_seqlen_k,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_M=BLOCK_M,
            BLOCK_KV=BLOCK_KV,
            num_warps=4,
            num_stages=3,
        )
        return logits

    BLOCK_KV = 64
    H_PAD = max(16, triton.next_power_of_2(num_heads))
    grid = (M, triton.cdiv(max_seqlen_k, BLOCK_KV))
    _fp8_mqa_logits_prefill_kernel[grid](
        q_fp8,
        k_fp8,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        logits,
        q_fp8.stride(0),
        q_fp8.stride(1),
        k_fp8.stride(0),
        weights.stride(0),
        logits.stride(0),
        num_k_tokens,
        max_seqlen_k,
        NUM_HEADS=num_heads,
        H_PAD=H_PAD,
        HEAD_DIM=head_dim,
        BLOCK_KV=BLOCK_KV,
        num_warps=4,
    )
    return logits


@triton.jit
def _fp8_paged_mqa_logits_shared_n_kernel(
    q_ptr, kv_val_ptr, kv_scale_ptr, weights_ptr, ctx_lens_ptr, bt_ptr, out_ptr,
    sq_b, sq_n, sq_h, sw_row, skv_fp8, skv_f32, scale_off, sbt_b, sout_row,
    max_blocks, max_model_len,
    NEXT_N: tl.constexpr, NUM_HEADS: tl.constexpr, H_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_KV: tl.constexpr, N_SPLITS: tl.constexpr,
    CTX_PER_ROW: tl.constexpr, SKIP_BELOW: tl.constexpr,
):
    b = tl.program_id(0)
    split = tl.program_id(1)
    nh = tl.arange(0, H_PAD)
    n_idx = nh // NUM_HEADS
    h_idx = nh % NUM_HEADS
    valid_nh = nh < (NEXT_N * NUM_HEADS)
    if CTX_PER_ROW:
        sl_nh = tl.load(ctx_lens_ptr + b * NEXT_N + n_idx, mask=valid_nh, other=0)
        sl_nh = tl.minimum(tl.maximum(sl_nh, 0), max_model_len)
        max_len = tl.max(sl_nh, axis=0)
    else:
        cl = tl.load(ctx_lens_ptr + b)
        max_len = tl.minimum(tl.maximum(cl, 0), max_model_len)
    if max_len == 0 or (SKIP_BELOW > 0 and max_len <= SKIP_BELOW):
        return
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + b * sq_b + n_idx[:, None] * sq_n + h_idx[:, None] * sq_h + d[None, :],
        mask=valid_nh[:, None],
        other=0.0,
    )
    w = tl.load(
        weights_ptr + (b * NEXT_N + n_idx) * sw_row + h_idx,
        mask=valid_nh,
        other=0.0,
    ).to(tl.float32)
    bt_base = bt_ptr + b.to(tl.int64) * sbt_b
    kv_start = split * BLOCK_KV
    step = N_SPLITS * BLOCK_KV
    offs_t = tl.arange(0, BLOCK_KV)
    while kv_start < max_len:
        lblk = kv_start // BLOCK_KV
        if lblk < max_blocks:
            page = tl.load(bt_base + lblk).to(tl.int64)
            pos = kv_start + offs_t
            m_pos = pos < max_len
            k = tl.load(
                kv_val_ptr + page * skv_fp8 + offs_t[:, None] * HEAD_DIM + d[None, :],
                mask=m_pos[:, None],
                other=0.0,
            )
            k_sc = tl.load(
                kv_scale_ptr + page * skv_f32 + scale_off + offs_t,
                mask=m_pos,
                other=0.0,
            ).to(tl.float32)
            s = tl.dot(k, tl.trans(q))
            s = tl.maximum(s, 0.0) * w[None, :]
            for nn in tl.static_range(NEXT_N):
                m_n = n_idx == nn
                row_s = tl.sum(tl.where(m_n[None, :], s, 0.0), axis=1) * k_sc
                sl_n = (
                    tl.load(ctx_lens_ptr + b * NEXT_N + nn)
                    if CTX_PER_ROW
                    else (tl.load(ctx_lens_ptr + b) - (NEXT_N - 1 - nn))
                )
                sl_n = tl.minimum(tl.maximum(sl_n, 0), max_model_len)
                tl.store(
                    out_ptr + (b * NEXT_N + nn).to(tl.int64) * sout_row + pos,
                    row_s.to(out_ptr.dtype.element_ty),
                    mask=pos < sl_n,
                )
        kv_start += step


def triton_fp8_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    logits_dtype: torch.dtype = torch.float32,
    indices: torch.Tensor | None = None,
    skip_below_seq_len: int = 0,
) -> torch.Tensor:
    del schedule_metadata
    q_fp8, q_scale = q
    assert q_scale is None, "SM120 Triton paged MQA logits expects FP8 Q with q_scale=None"
    batch_size, next_n, num_heads, head_size = q_fp8.shape
    rows = batch_size * next_n
    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        kv_3d = kv_cache.squeeze(2)
    elif kv_cache.ndim == 4 and kv_cache.shape[1] == 1:
        kv_3d = kv_cache.squeeze(1)
    else:
        kv_3d = kv_cache
    block_size = kv_3d.shape[1]
    BLOCK_KV = min(64, block_size)
    assert block_size % BLOCK_KV == 0

    # Zero-copy strided views so non-contiguous BLHNC as_strided pages never copy!
    stride_kvblk_fp8 = kv_3d.stride(0)
    assert stride_kvblk_fp8 % 4 == 0, f"Expected 4-byte aligned block stride, got {stride_kvblk_fp8}"
    stride_kvblk_f32 = stride_kvblk_fp8 // 4
    kv_val = kv_3d.view(q_fp8.dtype)
    kv_scale = kv_3d.view(torch.float32)

    cl = context_lens.reshape(-1)
    ctx_per_row = not (next_n > 1 and cl.numel() == batch_size)
    max_blocks = block_tables.shape[1]

    # Use vLLM workspace manager (CUDA-graph safe, zero per-step malloc)
    (out_logits,) = current_workspace_manager().get_simultaneous(
        ((rows, max_model_len), logits_dtype),
    )
    if rows == 0 or max_model_len == 0:
        return out_logits

    H_PAD = max(16, triton.next_power_of_2(num_heads))
    tiles_cap = (max_model_len + BLOCK_KV - 1) // BLOCK_KV
    cu_count = max(1, num_compute_units())
    N_SPLITS = max(1, min(cu_count, tiles_cap, max(1, 1024 // rows)))

    has_indices = indices is not None
    idx_tensor = indices if indices is not None else cl

    if (
        num_heads == 4
        and head_size == 128
        and block_size == 64
        and logits_dtype in (torch.float32, torch.bfloat16)
        and q_fp8.stride(-1) == 1
        and hasattr(torch.ops._C, "fp8_paged_mqa_logits_sm120")
        and os.getenv("VLLM_SM120_CUDA_INDEXER", "0") != "0"
    ):
        torch.ops._C.fp8_paged_mqa_logits_sm120(
            out_logits,
            q_fp8.view(torch.uint8),
            kv_3d.view(torch.uint8),
            kv_scale,
            weights,
            cl,
            block_tables,
            indices if has_indices else None,
            (block_size * head_size) // 4,
            max_model_len,
            N_SPLITS,
            next_n,
            ctx_per_row,
            int(skip_below_seq_len),
        )
        return out_logits

    if (
        not has_indices
        and next_n in (3, 4)
        and num_heads == 4
        and head_size == 128
        and block_size == 64
        and BLOCK_KV == 64
        and os.getenv("VLLM_SM120_SHARED_MQA_LOGITS", "1") != "0"
    ):
        shared_splits = max(1, min(cu_count, tiles_cap, max(1, 1024 // batch_size)))
        _fp8_paged_mqa_logits_shared_n_kernel[(batch_size, shared_splits)](
            q_fp8,
            kv_val,
            kv_scale,
            weights,
            cl,
            block_tables,
            out_logits,
            q_fp8.stride(0),
            q_fp8.stride(1),
            q_fp8.stride(2),
            weights.stride(0),
            kv_val.stride(0),
            kv_scale.stride(0),
            (block_size * head_size) // 4,
            block_tables.stride(0),
            out_logits.stride(0),
            max_blocks,
            max_model_len,
            NEXT_N=next_n,
            NUM_HEADS=num_heads,
            H_PAD=16,
            HEAD_DIM=head_size,
            BLOCK_KV=64,
            N_SPLITS=shared_splits,
            CTX_PER_ROW=ctx_per_row,
            SKIP_BELOW=int(skip_below_seq_len),
            num_warps=4,
        )
        return out_logits

    _fp8_paged_mqa_logits_decode_kernel[(rows, N_SPLITS)](
        q_fp8,
        kv_val,
        kv_scale,
        weights,
        cl,
        block_tables,
        idx_tensor,
        out_logits,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        weights.stride(0),
        kv_val.stride(0),
        kv_scale.stride(0),
        (block_size * head_size) // 4,
        block_tables.stride(0),
        out_logits.stride(0),
        max_blocks,
        max_model_len,
        NUM_HEADS=num_heads,
        H_PAD=H_PAD,
        HEAD_SIZE=head_size,
        BLOCK_SIZE=block_size,
        BLOCK_KV=BLOCK_KV,
        N_SPLITS=N_SPLITS,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        HAS_INDICES=has_indices,
        SKIP_BELOW_SEQ_LEN=int(skip_below_seq_len),
        num_warps=4,
    )
    return out_logits
