# SPDX-License-Identifier: Apache-2.0
"""Mathematically bit-exact Cauchy-Schwarz INT8-screened BF16 LM Head wrapper.

Inspired by jesdga95/basalt's two-stage screened LM head (`i8p_head.cu`):
  - Streams ONLY a 1-byte/weight INT8 shadow (~50% of BF16 HBM bandwidth)
    with L2 evict_first to compute mathematically guaranteed [lb, ub] bounds
    using exact per-row L2 residual norms `rho[v] = ||w[v] - s[v]*q8[v]||_2`.
  - Refines ONLY the <0.01% candidate rows with `ub >= max_lb` against the
    EXACT original BF16 weights, guaranteeing 100% mathematically bit-exact
    greedy token IDs & logit values.
"""

from __future__ import annotations

import torch

_MAX_CAND_PER_ROW = 16384


class ScreenedBF16LMHead:
    """Drop-in exact greedy LM head accelerator for large-vocab BF16 heads."""

    def __init__(self, weight_bf16: torch.Tensor) -> None:
        assert weight_bf16.is_cuda and weight_bf16.dtype == torch.bfloat16
        assert weight_bf16.ndim == 2 and weight_bf16.is_contiguous()
        self.weight_bf16 = weight_bf16
        v, h = weight_bf16.shape
        dev = weight_bf16.device
        self.vocab_size = v
        self.hidden_size = h
        self.w_q8 = torch.empty((v, h), dtype=torch.int8, device=dev)
        self.w_scale = torch.empty((v,), dtype=torch.float32, device=dev)
        self.w_res_norm = torch.empty((v,), dtype=torch.float32, device=dev)
        torch.ops._C.bf16_lm_head_prepare_screen(
            weight_bf16, self.w_q8, self.w_scale, self.w_res_norm
        )
        self._ws_m = 0
        self._ws_ub: torch.Tensor | None = None
        self._ws_lb: torch.Tensor | None = None
        self._ws_meta: torch.Tensor | None = None
        self._ws_cand: torch.Tensor | None = None
        # Pre-allocate decode workspace so CUDA graph capture never mallocs.
        self._ensure_ws(32, need_lb=False)

    def _ensure_ws(self, m: int, need_lb: bool = False) -> None:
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
            self._ws_m = m
        elif need_lb and self._ws_lb is None:
            dev = self.weight_bf16.device
            self._ws_lb = torch.empty(
                (self._ws_m, self.vocab_size), dtype=torch.float32, device=dev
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

    def exact_topk(
        self, hidden_bf16: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mathematically exact sorted (token_ids [M, k], logits [M, k])."""
        x = hidden_bf16.reshape(-1, self.hidden_size).contiguous()
        m = x.shape[0]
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
