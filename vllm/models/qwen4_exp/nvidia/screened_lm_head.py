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
        if self._use_g32:
            self.w_q8 = torch.empty((v, h), dtype=torch.int8, device=dev)
            self.w_scale_g32 = torch.empty(
                (v, h // 32), dtype=torch.float16, device=dev
            )
            self.w_res_norm_g32 = torch.empty((v,), dtype=torch.float32, device=dev)
            torch.ops._C.bf16_lm_head_prepare_screen_g32(
                weight_bf16, self.w_q8, self.w_scale_g32, self.w_res_norm_g32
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

        self._ws_m = 0
        self._ws_ub: torch.Tensor | None = None
        self._ws_lb: torch.Tensor | None = None
        self._ws_meta: torch.Tensor | None = None
        self._ws_cand: torch.Tensor | None = None
        self._ws_cand_logits: torch.Tensor | None = None
        # Pre-allocate decode workspace so CUDA graph capture never mallocs.
        self._ensure_ws(16, need_lb=False, need_cand_logits=self._use_g32)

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
        self, hidden_bf16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mathematically exact (token_ids [M], max_logits [M])."""
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        self._ensure_ws(m, need_lb=False)
        assert self._ws_ub is not None
        assert self._ws_meta is not None
        assert self._ws_cand is not None
        out_ids = torch.empty((m,), dtype=torch.int64, device=x.device)
        out_vals = torch.empty((m,), dtype=torch.float32, device=x.device)
        if self._use_int6 and m == 1:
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
            )
        elif self._use_g32:
            assert self.w_scale_g32 is not None and self.w_res_norm_g32 is not None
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact min_p stochastic sampling + one-hot speculative verification."""
        assert self._use_g32 and self.w_scale_g32 is not None
        assert self.w_res_norm_g32 is not None
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
        num_reqs = int(idx_mapping.shape[0])
        self._ensure_ws(m, need_lb=False, need_cand_logits=True)
        assert self._ws_ub is not None
        assert self._ws_meta is not None
        assert self._ws_cand is not None
        assert self._ws_cand_logits is not None
        out_sampled = torch.empty(
            (num_reqs, num_spec_steps + 1), dtype=torch.int64, device=x.device
        )
        out_num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=x.device)
        torch.ops._C.bf16_screened_lm_head_minp_sample(
            x,
            self.weight_bf16,
            self.w_q8,
            self.w_scale_g32,
            self.w_res_norm_g32,
            expanded_idx_mapping.contiguous(),
            temperature,
            min_p,
            seeds,
            pos.contiguous(),
            draft_sampled.contiguous(),
            cu_num_logits.contiguous(),
            idx_mapping.contiguous(),
            prefill_len,
            num_spec_steps,
            self._ws_ub,
            self._ws_meta,
            self._ws_cand,
            self._ws_cand_logits,
            out_sampled,
            out_num_sampled,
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
