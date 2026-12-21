# SPDX-License-Identifier: Apache-2.0
"""Mathematically bit-exact Cauchy-Schwarz INT8-g32 (and optional INT6-g64)
screened BF16 LM Head wrapper.

Supports:
  - `greedy_argmax(hidden_bf16)`: 100% bit-exact greedy argmax + exact logit.
  - `minp_rejection_sample(...)`: 100% mathematically identical `min_p`
    stochastic sampling and one-hot speculative rejection verification
    (streams INT8-g32 once, verifies exact BF16 on survivors + draft IDs,
    falls back on-GPU to full-vocab exact BF16 on rare candidate overflow —
    zero CPU sync, CUDA-graph safe).
  - `exact_topk(hidden_bf16, k)`: kept for backward compatibility (uses
    per-row INT8 shadow lazily allocated on first call).
"""

from __future__ import annotations

import os

import torch

_MAX_CAND_PER_ROW = 32768
_MAX_SPARSE_DRAFT = 8192


class ScreenedBF16LMHead:
    """Drop-in exact greedy & min_p LM head accelerator for BF16 heads."""

    def __init__(self, weight_bf16: torch.Tensor) -> None:
        assert weight_bf16.is_cuda and weight_bf16.dtype == torch.bfloat16
        assert weight_bf16.ndim == 2 and weight_bf16.is_contiguous()
        self.weight_bf16 = weight_bf16
        v, h = weight_bf16.shape
        dev = weight_bf16.device
        self.vocab_size = v
        self.hidden_size = h

        self._use_g32 = (
            h % 32 == 0
            and hasattr(torch.ops._C, "bf16_lm_head_prepare_screen_g32")
            and hasattr(torch.ops._C, "bf16_screened_lm_head_argmax_g32")
            and hasattr(torch.ops._C, "bf16_screened_lm_head_minp_sample")
            and os.getenv("VLLM_SM120_SCREENED_G32", "1") != "0"
        )
        self._use_dp4a = (
            self._use_g32
            and h <= 4096
            and os.getenv("VLLM_SM120_SCREENED_DP4A", "0") != "0"
        )
        if self._use_g32:
            self.w_q8 = torch.empty((v, h), dtype=torch.int8, device=dev)
            self.w_scale_g32 = torch.empty(
                (v, h // 32), dtype=torch.float16, device=dev
            )
            self.w_res_norm_g32 = torch.empty((v,), dtype=torch.float32, device=dev)
            self.w_q8_norm_g32: torch.Tensor | None = (
                torch.empty((v,), dtype=torch.float32, device=dev)
                if self._use_dp4a
                else None
            )
            torch.ops._C.bf16_lm_head_prepare_screen_g32(
                weight_bf16,
                self.w_q8,
                self.w_scale_g32,
                self.w_res_norm_g32,
                self.w_q8_norm_g32,
            )
            self.w_scale: torch.Tensor | None = None
            self.w_res_norm: torch.Tensor | None = None
        else:
            self.w_q8 = torch.empty((v, h), dtype=torch.int8, device=dev)
            self.w_scale = torch.empty((v,), dtype=torch.float32, device=dev)
            self.w_res_norm = torch.empty((v,), dtype=torch.float32, device=dev)
            torch.ops._C.bf16_lm_head_prepare_screen(
                weight_bf16, self.w_q8, self.w_scale, self.w_res_norm
            )
            self.w_scale_g32 = None
            self.w_res_norm_g32 = None
            self.w_q8_norm_g32 = None

        self._use_int6 = (
            h % 64 == 0
            and hasattr(torch.ops._C, "bf16_lm_head_prepare_screen_int6")
            and hasattr(torch.ops._C, "bf16_screened_lm_head_argmax_int6")
            and os.getenv("VLLM_SM120_SCREENED_INT6", "1") != "0"
        )
        if self._use_int6:
            self.w_q6_lo = torch.empty((v, h // 2), dtype=torch.uint8, device=dev)
            self.w_q6_hi = torch.empty((v, h // 4), dtype=torch.uint8, device=dev)
            self.w_scale_g64 = torch.empty(
                (v, h // 64), dtype=torch.float16, device=dev
            )
            self.w_res_norm_int6 = torch.empty((v,), dtype=torch.float32, device=dev)
            torch.ops._C.bf16_lm_head_prepare_screen_int6(
                weight_bf16,
                self.w_q6_lo,
                self.w_q6_hi,
                self.w_scale_g64,
                self.w_res_norm_int6,
            )
        else:
            self.w_q6_lo = None
            self.w_q6_hi = None
            self.w_scale_g64 = None
            self.w_res_norm_int6 = None

        self._draft_mode = os.getenv("VLLM_SM120_DRAFT_LM_HEAD", "had1bit").lower()
        self._use_had1bit_draft = (
            self._draft_mode == "had1bit"
            and h % 1024 == 0
            and hasattr(torch.ops._C, "bf16_lm_head_prepare_had1bit")
            and hasattr(torch.ops._C, "had1bit_lm_head_sparse_draft")
        )
        if self._use_had1bit_draft:
            self.w_had1bit: torch.Tensor | None = torch.empty(
                (v, h // 32), dtype=torch.int32, device=dev
            )
            self.w_had1bit_alpha: torch.Tensor | None = torch.empty(
                (v,), dtype=torch.float16, device=dev
            )
            torch.ops._C.bf16_lm_head_prepare_had1bit(
                weight_bf16, self.w_had1bit, self.w_had1bit_alpha
            )
            self._had1bit_cache_l2 = (
                os.getenv("VLLM_SM120_HAD1BIT_L2_CACHE", "1") != "0"
            )
            self._had1bit_greedy_delta = float(
                os.getenv("VLLM_SM120_HAD1BIT_GREEDY_DELTA", "5.5")
            )
            self._had1bit_minp_pad = float(
                os.getenv("VLLM_SM120_HAD1BIT_MINP_PAD", "2.5")
            )
        else:
            self.w_had1bit = None
            self.w_had1bit_alpha = None
            self._had1bit_cache_l2 = True
            self._had1bit_greedy_delta = 5.5
            self._had1bit_minp_pad = 2.5
        self._use_mxfp4_draft = (
            self._draft_mode == "mxfp4"
            and h % 32 == 0
            and hasattr(torch.ops._C, "bf16_lm_head_prepare_mxfp4")
            and hasattr(torch.ops._C, "mxfp4_lm_head_sparse_draft")
        )
        if self._use_mxfp4_draft:
            self.w_fp4: torch.Tensor | None = torch.empty(
                (v, h // 2), dtype=torch.uint8, device=dev
            )
            self.w_sf_e8m0: torch.Tensor | None = torch.empty(
                (v, h // 32), dtype=torch.uint8, device=dev
            )
            torch.ops._C.bf16_lm_head_prepare_mxfp4(
                weight_bf16, self.w_fp4, self.w_sf_e8m0
            )
        else:
            self.w_fp4 = None
            self.w_sf_e8m0 = None
        self._int6_max_m = int(os.getenv("VLLM_SM120_SCREENED_INT6_MAX_M", "2"))

        self._ws_m = 0
        self._ws_ub: torch.Tensor | None = None
        self._ws_lb: torch.Tensor | None = None
        self._ws_meta: torch.Tensor | None = None
        self._ws_cand: torch.Tensor | None = None
        self._ws_cand_logits: torch.Tensor | None = None
        self._ws_q_dense: torch.Tensor | None = None
        self._ws_xq8: torch.Tensor | None = None
        self._ws_xs: torch.Tensor | None = None
        self._ws_xrn: torch.Tensor | None = None
        # Pre-allocate decode workspace (including ws_lb) so CUDA graph capture
        # never mallocs or reallocates buffers referenced by earlier graphs.
        self._ensure_ws(16, need_lb=True, need_cand_logits=self._use_g32)

    def _ensure_ws(
        self, m: int, need_lb: bool = False, need_cand_logits: bool = False
    ) -> None:
        if m > self._ws_m:
            dev = self.weight_bf16.device
            self._ws_ub = torch.empty(
                (m, self.vocab_size), dtype=torch.float32, device=dev
            )
            self._ws_lb = (
                torch.empty((m, self.vocab_size), dtype=torch.float32, device=dev)
                if need_lb
                else None
            )
            self._ws_meta = torch.empty((3 * m,), dtype=torch.int32, device=dev)
            self._ws_cand = torch.empty(
                (m, _MAX_CAND_PER_ROW), dtype=torch.int32, device=dev
            )
            self._ws_cand_logits = (
                torch.empty((m, _MAX_CAND_PER_ROW), dtype=torch.float32, device=dev)
                if need_cand_logits
                else None
            )
            if self._use_dp4a:
                self._ws_xq8 = torch.empty(
                    (m, self.hidden_size), dtype=torch.int8, device=dev
                )
                self._ws_xs = torch.empty(
                    (m, self.hidden_size // 32), dtype=torch.float32, device=dev
                )
                self._ws_xrn = torch.empty((m,), dtype=torch.float32, device=dev)
            self._ws_m = m
        else:
            dev = self.weight_bf16.device
            if need_lb and self._ws_lb is None:
                self._ws_lb = torch.empty(
                    (self._ws_m, self.vocab_size), dtype=torch.float32, device=dev
                )
            if need_cand_logits and self._ws_cand_logits is None:
                self._ws_cand_logits = torch.empty(
                    (self._ws_m, _MAX_CAND_PER_ROW), dtype=torch.float32, device=dev
                )

    def greedy_argmax(
        self,
        hidden_bf16: torch.Tensor,
        grammar_bitmask: torch.Tensor | None = None,
        logit_bitmask_row: torch.Tensor | None = None,
        out_ids: torch.Tensor | None = None,
        out_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mathematically exact (token_ids [M], max_logits [M])."""
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        self._ensure_ws(m, need_lb=False)
        assert self._ws_ub is not None
        assert self._ws_meta is not None
        assert self._ws_cand is not None
        if out_ids is None:
            out_ids = torch.empty((m,), dtype=torch.int64, device=x.device)
        if out_vals is None:
            out_vals = torch.empty((m,), dtype=torch.float32, device=x.device)
        has_bm = grammar_bitmask is not None and logit_bitmask_row is not None
        if self._use_int6 and m <= self._int6_max_m:
            assert (
                self.w_q6_lo is not None
                and self.w_q6_hi is not None
                and self.w_scale_g64 is not None
                and self.w_res_norm_int6 is not None
            )
            torch.ops._C.bf16_screened_lm_head_argmax_int6(
                x,
                self.weight_bf16,
                self.w_q6_lo,
                self.w_q6_hi,
                self.w_scale_g64,
                self.w_res_norm_int6,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                out_ids,
                out_vals,
                grammar_bitmask if has_bm else None,
                logit_bitmask_row if has_bm else None,
            )
        elif self._use_g32:
            assert self.w_scale_g32 is not None and self.w_res_norm_g32 is not None
            use_dp4a = self._use_dp4a and m >= 2 and self.w_q8_norm_g32 is not None
            torch.ops._C.bf16_screened_lm_head_argmax_g32(
                x,
                self.weight_bf16,
                self.w_q8,
                self.w_scale_g32,
                self.w_res_norm_g32,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                out_ids,
                out_vals,
                grammar_bitmask if has_bm else None,
                logit_bitmask_row if has_bm else None,
                self.w_q8_norm_g32 if use_dp4a else None,
                self._ws_xq8 if use_dp4a else None,
                self._ws_xs if use_dp4a else None,
                self._ws_xrn if use_dp4a else None,
            )
        else:
            assert self.w_scale is not None and self.w_res_norm is not None
            torch.ops._C.bf16_screened_lm_head_argmax(
                x,
                self.weight_bf16,
                self.w_q8,
                self.w_scale,
                self.w_res_norm,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                out_ids,
                out_vals,
            )
        return out_ids, out_vals

    def supports_minp_sample(self) -> bool:
        return self._use_g32

    def supports_sparse_draft(self) -> bool:
        return (
            self._use_had1bit_draft
            or self._use_mxfp4_draft
            or (
                self._draft_mode == "int6"
                and self._use_int6
                and hasattr(torch.ops._C, "int6_lm_head_sparse_draft")
            )
            or (
                self._use_g32
                and hasattr(torch.ops._C, "bf16_screened_lm_head_sparse_draft")
            )
        )

    def _ensure_q_dense(self, m: int) -> torch.Tensor:
        if self._ws_q_dense is None or self._ws_q_dense.shape[0] < m:
            sz = max(m, 16)
            self._ws_q_dense = torch.zeros(
                (sz, self.vocab_size),
                dtype=torch.float32,
                device=self.weight_bf16.device,
            )
        return self._ws_q_dense

    def sparse_draft_sample(
        self,
        hidden_bf16: torch.Tensor,
        idx_mapping: torch.Tensor,
        allow_sparse: torch.Tensor,
        temperature: torch.Tensor,
        min_p: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        draft_step: torch.Tensor,
        draft_cand_cnt: torch.Tensor,
        draft_cand_ids: torch.Tensor,
        draft_cand_probs: torch.Tensor,
        out_top1_prob: torch.Tensor | None = None,
        out_draft: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-pass MXFP4/INT6 (or exact INT8-g32 screened) sparse min_p draft."""
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        self._ensure_ws(m, need_lb=False, need_cand_logits=True)
        assert (
            self._ws_ub is not None
            and self._ws_meta is not None
            and self._ws_cand is not None
            and self._ws_cand_logits is not None
        )
        if out_draft is None:
            out_draft = torch.empty((m,), dtype=torch.int64, device=x.device)
        idx_i64 = (
            idx_mapping
            if idx_mapping.dtype == torch.int64 and idx_mapping.is_contiguous()
            else idx_mapping.to(torch.int64).contiguous()
        )
        pos_i64 = (
            pos
            if pos.dtype == torch.int64 and pos.is_contiguous()
            else pos.to(torch.int64).contiguous()
        )
        if m > 4:
            # TILE_M=8 with H=3072 exceeds 48KB default static+dynamic smem for
            # single-pass draft kernels; chunk into 4-row tiles cleanly.
            for i in range(0, m, 4):
                j = min(m, i + 4)
                self.sparse_draft_sample(
                    x[i:j],
                    idx_i64[i:j],
                    allow_sparse,
                    temperature,
                    min_p,
                    seeds,
                    pos_i64[i:j],
                    draft_step,
                    draft_cand_cnt,
                    draft_cand_ids,
                    draft_cand_probs,
                    out_top1_prob=out_top1_prob,
                    out_draft=out_draft[i:j],
                )
            return out_draft
        if self._use_had1bit_draft:
            assert self.w_had1bit is not None and self.w_had1bit_alpha is not None
            torch.ops._C.had1bit_lm_head_sparse_draft(
                x,
                self.weight_bf16,
                self.w_had1bit,
                self.w_had1bit_alpha,
                idx_i64,
                allow_sparse,
                temperature,
                min_p,
                seeds,
                pos_i64,
                draft_step,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                self._ws_cand_logits,
                draft_cand_cnt,
                draft_cand_ids,
                draft_cand_probs,
                out_draft,
                out_top1_prob,
                self._had1bit_cache_l2,
                self._had1bit_greedy_delta,
                self._had1bit_minp_pad,
            )
            return out_draft
        if self._use_mxfp4_draft:
            assert self.w_fp4 is not None and self.w_sf_e8m0 is not None
            torch.ops._C.mxfp4_lm_head_sparse_draft(
                x,
                self.w_fp4,
                self.w_sf_e8m0,
                idx_i64,
                allow_sparse,
                temperature,
                min_p,
                seeds,
                pos_i64,
                draft_step,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                self._ws_cand_logits,
                draft_cand_cnt,
                draft_cand_ids,
                draft_cand_probs,
                out_draft,
                out_top1_prob,
            )
            return out_draft
        if (
            self._draft_mode == "int6"
            and self._use_int6
            and hasattr(torch.ops._C, "int6_lm_head_sparse_draft")
        ):
            assert (
                self.w_q6_lo is not None
                and self.w_q6_hi is not None
                and self.w_scale_g64 is not None
            )
            torch.ops._C.int6_lm_head_sparse_draft(
                x,
                self.w_q6_lo,
                self.w_q6_hi,
                self.w_scale_g64,
                idx_i64,
                allow_sparse,
                temperature,
                min_p,
                seeds,
                pos_i64,
                draft_step,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                self._ws_cand_logits,
                draft_cand_cnt,
                draft_cand_ids,
                draft_cand_probs,
                out_draft,
                out_top1_prob,
            )
            return out_draft
        assert self._use_g32 and self.w_scale_g32 is not None
        assert self.w_res_norm_g32 is not None
        torch.ops._C.bf16_screened_lm_head_sparse_draft(
            x,
            self.weight_bf16,
            self.w_q8,
            self.w_scale_g32,
            self.w_res_norm_g32,
            idx_i64,
            allow_sparse,
            temperature,
            min_p,
            seeds,
            pos_i64,
            draft_step,
            self._ws_ub,
            self._ws_meta,
            self._ws_cand,
            self._ws_cand_logits,
            draft_cand_cnt,
            draft_cand_ids,
            draft_cand_probs,
            out_draft,
        )
        return out_draft

    def minp_rejection_sample(
        self,
        hidden_bf16: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        min_p: torch.Tensor,
        seeds: torch.Tensor,
        pos: torch.Tensor,
        draft_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        prefill_len: torch.Tensor,
        num_spec_steps: int,
        draft_cand_cnt: torch.Tensor | None = None,
        draft_cand_ids: torch.Tensor | None = None,
        draft_cand_probs: torch.Tensor | None = None,
        use_block_verification: bool = False,
        grammar_bitmask: torch.Tensor | None = None,
        logit_bitmask_row: torch.Tensor | None = None,
        out_sampled: torch.Tensor | None = None,
        out_num_sampled: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact min_p stochastic sampling + one-hot OR sparse-probabilistic
        (Standard or Sun et al. Block) speculative verification."""
        assert self._use_g32 and self.w_scale_g32 is not None
        assert self.w_res_norm_g32 is not None
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        num_reqs = int(idx_mapping.shape[0])
        self._ensure_ws(m, need_lb=False, need_cand_logits=True)
        ws_q_dense = (
            self._ensure_q_dense(m) if draft_cand_cnt is not None else None
        )
        has_bm = grammar_bitmask is not None and logit_bitmask_row is not None
        assert self._ws_ub is not None
        assert self._ws_meta is not None
        assert self._ws_cand is not None
        assert self._ws_cand_logits is not None
        if out_sampled is None:
            out_sampled = torch.empty(
                (num_reqs, num_spec_steps + 1), dtype=torch.int64, device=x.device
            )
        if out_num_sampled is None:
            out_num_sampled = torch.empty(
                (num_reqs,), dtype=torch.int32, device=x.device
            )
        exp_i32 = (
            expanded_idx_mapping
            if expanded_idx_mapping.dtype == torch.int32
            and expanded_idx_mapping.is_contiguous()
            else expanded_idx_mapping.to(torch.int32).contiguous()
        )
        pos_i64 = (
            pos
            if pos.dtype == torch.int64 and pos.is_contiguous()
            else pos.to(torch.int64).contiguous()
        )
        ds_native = (
            draft_sampled
            if draft_sampled.dtype in (torch.int32, torch.int64)
            and draft_sampled.is_contiguous()
            else draft_sampled.to(torch.int64).contiguous()
        )
        cu_i32 = (
            cu_num_logits
            if cu_num_logits.dtype == torch.int32 and cu_num_logits.is_contiguous()
            else cu_num_logits.to(torch.int32).contiguous()
        )
        idx_i32 = (
            idx_mapping
            if idx_mapping.dtype == torch.int32 and idx_mapping.is_contiguous()
            else idx_mapping.to(torch.int32).contiguous()
        )
        pf_i32 = (
            prefill_len
            if prefill_len.dtype == torch.int32 and prefill_len.is_contiguous()
            else prefill_len.to(torch.int32).contiguous()
        )
        use_int6_minp = (
            self._use_int6
            and m <= self._int6_max_m
            and self.w_q6_lo is not None
            and self.w_q6_hi is not None
            and self.w_scale_g64 is not None
            and self.w_res_norm_int6 is not None
            and hasattr(torch.ops._C, "bf16_screened_lm_head_minp_sample_int6")
            and os.getenv("VLLM_SM120_SCREENED_INT6_MINP", "0") != "0"
        )
        if use_int6_minp:
            torch.ops._C.bf16_screened_lm_head_minp_sample_int6(
                x,
                self.weight_bf16,
                self.w_q6_lo,
                self.w_q6_hi,
                self.w_scale_g64,
                self.w_res_norm_int6,
                exp_i32,
                temperature,
                min_p,
                seeds,
                pos_i64,
                ds_native,
                cu_i32,
                idx_i32,
                pf_i32,
                num_spec_steps,
                draft_cand_cnt,
                draft_cand_ids,
                draft_cand_probs,
                ws_q_dense,
                use_block_verification,
                self._ws_ub,
                self._ws_meta,
                self._ws_cand,
                self._ws_cand_logits,
                out_sampled,
                out_num_sampled,
                grammar_bitmask if has_bm else None,
                logit_bitmask_row if has_bm else None,
            )
            return out_sampled, out_num_sampled
        use_dp4a = self._use_dp4a and m >= 2 and self.w_q8_norm_g32 is not None
        torch.ops._C.bf16_screened_lm_head_minp_sample(
            x,
            self.weight_bf16,
            self.w_q8,
            self.w_scale_g32,
            self.w_res_norm_g32,
            exp_i32,
            temperature,
            min_p,
            seeds,
            pos_i64,
            ds_native,
            cu_i32,
            idx_i32,
            pf_i32,
            num_spec_steps,
            draft_cand_cnt,
            draft_cand_ids,
            draft_cand_probs,
            ws_q_dense,
            use_block_verification,
            self._ws_ub,
            self._ws_meta,
            self._ws_cand,
            self._ws_cand_logits,
            out_sampled,
            out_num_sampled,
            grammar_bitmask if has_bm else None,
            logit_bitmask_row if has_bm else None,
            self.w_q8_norm_g32 if use_dp4a else None,
            self._ws_xq8 if use_dp4a else None,
            self._ws_xs if use_dp4a else None,
            self._ws_xrn if use_dp4a else None,
        )
        return out_sampled, out_num_sampled

    def exact_topk(
        self, hidden_bf16: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mathematically exact sorted (token_ids [M, k], logits [M, k])."""
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        if self.w_scale is None or self.w_res_norm is None:
            dev = self.weight_bf16.device
            self.w_scale = torch.empty((self.vocab_size,), dtype=torch.float32, device=dev)
            self.w_res_norm = torch.empty((self.vocab_size,), dtype=torch.float32, device=dev)
            torch.ops._C.bf16_lm_head_prepare_screen(
                self.weight_bf16, self.w_q8, self.w_scale, self.w_res_norm
            )
        self._ensure_ws(m, need_lb=True)
        assert self._ws_ub is not None
        assert self._ws_lb is not None
        assert self._ws_meta is not None
        assert self._ws_cand is not None
        out_ids = torch.empty((m, k), dtype=torch.int64, device=x.device)
        out_vals = torch.empty((m, k), dtype=torch.float32, device=x.device)
        torch.ops._C.bf16_screened_lm_head_topk(
            x,
            self.weight_bf16,
            self.w_q8,
            self.w_scale,
            self.w_res_norm,
            self._ws_ub,
            self._ws_lb,
            self._ws_meta,
            self._ws_cand,
            out_ids,
            out_vals,
            k,
        )
        return out_ids, out_vals
