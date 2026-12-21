# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync GPU hybrid suffix overlay for autoregressive speculators (MTP/EAGLE).

Reuses the Triton kernels and cross-request GPU corpus from
``vllm.v1.worker.gpu.spec_decode.suffix.speculator`` to run a bounded-window
exact suffix scan alongside MTP and overwrite ``draft_tokens[b, :k]`` in place
ONLY when an exact suffix match meets ``min_match`` and has at least ``k``
valid continuation tokens.

Properties:
- 100% lossless: target model verifies overlaid drafts via standard rejection
  sampling / block verification.
- Zero CPU-GPU synchronization on every decode step.
- Bounded scan window (default 16384 tokens -> 64 blocks/req) so cost stays
  <15 us even when ``max_model_len = 1_048_576``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (
    _BUCKET_SLOTS,
    _HASH_MUL,
    _INGEST_BLOCK,
    _PROMPT_CONTEXT,
    _corpus_draft,
    _suffix_ingest_kernel,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


@triton.jit
def _hybrid_suffix_local_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    Lp1,  # int64 packing radix (> any position)
    MAX_SCAN: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Bounded-window suffix scan over [max(0, seq_len - MAX_SCAN), seq_len)."""
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    scratch_off = b * scratch_stride + blk

    if (num_sampled <= 0) | (seq_len < 2):
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    win_start = tl.maximum(seq_len - MAX_SCAN, 0)
    pos = win_start + blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if win_start + blk * BLOCK >= seq_len:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    row = token_ids_ptr + req * token_ids_stride
    active = (pos >= 1) & (pos < seq_len)
    match_len = tl.zeros([BLOCK], dtype=tl.int64)
    for t in range(MAX_DEPTH):
        tail_pos = seq_len - 1 - t
        tail_tok = tl.load(row + tail_pos, mask=tail_pos >= 0, other=-2)
        src_pos = pos - 1 - t
        ok = active & (src_pos >= 0) & (tail_pos >= 0)
        tok = tl.load(row + src_pos, mask=ok, other=-1)
        active = ok & (tok == tail_tok)
        match_len += active.to(tl.int64)

    score = tl.where(match_len > 0, match_len * Lp1 + pos, 0)
    tl.store(scratch_ptr + scratch_off, tl.max(score, axis=0))


@triton.jit
def _hybrid_suffix_merge_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    num_blocks,
    Lp1,
    corpus_ptr,  # *int32  [corpus_len]
    corpus_len,
    table_ptr,  # *int64  [2, NUM_BUCKETS, SLOTS]
    mtp_drafts_ptr,  # *int64  [max_num_reqs, drafts_stride]
    drafts_stride,
    active_k,  # int32: number of draft tokens scheduled for this step
    min_match,  # int32: minimum exact suffix match len to override MTP
    HAS_CORPUS: tl.constexpr,
    HASH_MUL: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    SLOTS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    DEPTH_PO2: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    NB_PO2: tl.constexpr,
):
    """Overlay exact suffix continuations onto mtp_drafts only on strong matches."""
    b = tl.program_id(0).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    if num_sampled <= 0:
        return

    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    if seq_len < min_match:
        return
    row = token_ids_ptr + req * token_ids_stride

    nb = tl.arange(0, NB_PO2).to(tl.int64)
    l_score = tl.max(
        tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
        axis=0,
    )
    l_len = l_score // Lp1
    l_pos = l_score - l_len * Lp1

    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k_iota < K
    idx = l_pos + k_iota
    draft_ok = k_mask & (idx < seq_len) & (l_len > 0)
    draft = tl.load(row + idx, mask=draft_ok, other=0).to(tl.int64)

    if HAS_CORPUS:
        g_len, g_draft, g_n = _corpus_draft(
            row,
            seq_len,
            table_ptr,
            corpus_ptr,
            corpus_len,
            HASH_MUL,
            NUM_BUCKETS,
            SLOTS,
            MAX_DEPTH,
            DEPTH_PO2,
            K,
            K_PO2,
        )
        use_corpus = g_len > l_len
        draft = tl.where(use_corpus, g_draft, draft)
        draft_ok = tl.where(use_corpus, k_iota < g_n, draft_ok)
        match_len = tl.where(use_corpus, g_len, l_len)
    else:
        match_len = l_len

    num_valid = tl.sum(draft_ok.to(tl.int32), axis=0)
    # Require full active_k continuation from a strong exact match; otherwise
    # preserve MTP's neural draft predictions untouched.
    use_suffix = (match_len >= min_match) & (num_valid >= active_k)
    write_mask = use_suffix & (k_iota < active_k) & k_mask
    tl.store(mtp_drafts_ptr + b * drafts_stride + k_iota, draft, mask=write_mask)


class HybridSuffixOverlay:
    """Zero-sync GPU suffix matcher overlaid onto an AR speculator's drafts."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
    ) -> None:
        if not HAS_TRITON:
            raise RuntimeError("HybridSuffixOverlay requires Triton.")
        spec = vllm_config.speculative_config
        assert spec is not None
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len: int = vllm_config.model_config.max_model_len
        self.num_speculative_steps: int = spec.num_speculative_tokens

        self.min_match: int = int(os.getenv("VLLM_HYBRID_SUFFIX_MIN_MATCH", "5"))
        self.max_depth: int = int(os.getenv("VLLM_HYBRID_SUFFIX_MAX_DEPTH", "16"))
        self.max_scan_tokens: int = int(
            os.getenv("VLLM_HYBRID_SUFFIX_MAX_SCAN_TOKENS", "16384")
        )
        self.corpus_len: int = int(
            os.getenv("VLLM_HYBRID_SUFFIX_CORPUS_TOKENS", "131072")
        )
        if self.corpus_len > 0 and self.max_depth < 4:
            self.max_depth = 4

        scan_cap = max(1, min(self.max_model_len, self.max_scan_tokens))
        if scan_cap >= 1024:
            self.block_l = 256
        elif scan_cap >= 256:
            self.block_l = 128
        else:
            self.block_l = max(16, triton.next_power_of_2(scan_cap))
        self.n_blocks = triton.cdiv(scan_cap, self.block_l)
        self.scratch = torch.zeros(
            (self.max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )

        self.has_corpus = self.corpus_len > 0
        self.num_buckets = triton.next_power_of_2(max(16, self.corpus_len // 4))
        self.corpus = torch.full(
            (max(self.corpus_len, 1),), -1, dtype=torch.int32, device=device
        )
        self.table = torch.full(
            (2, self.num_buckets if self.has_corpus else 1, _BUCKET_SLOTS),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.corpus_head = torch.zeros(1, dtype=torch.int64, device=device)
        self.doc_seq = torch.zeros(1, dtype=torch.int64, device=device)
        self.num_docs = 0
        self.ingest_out = torch.zeros(2, dtype=torch.int64, device=device)

        logger.info(
            "HybridSuffixOverlay enabled: min_match=%d, max_depth=%d, "
            "max_scan_tokens=%d (%d blocks), corpus_tokens=%d",
            self.min_match,
            self.max_depth,
            scan_cap,
            self.n_blocks,
            self.corpus_len,
        )

    def reset_state(self) -> None:
        self.corpus.fill_(-1)
        self.table.fill_(-1)
        self.corpus_head.zero_()
        self.doc_seq.zero_()
        self.num_docs = 0

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        if not self.has_corpus:
            return
        req_states = self.req_states
        docs: list[int] = []
        for req_id in sorted(finished_req_ids):
            slot = req_states.req_id_to_index.get(req_id)
            if slot is None:
                continue
            start = max(int(req_states.prompt_len.np[slot]) - _PROMPT_CONTEXT, 0)
            docs += [slot, start]
        if not docs:
            return
        num_docs = len(docs) // 2
        if self.num_docs + num_docs >= 1 << 31:
            self.table.fill_(-1)
            self.doc_seq.zero_()
            self.num_docs = 0
        self.num_docs += num_docs
        docs_gpu = async_tensor_h2d(docs, self.device, torch.int32)
        token_ids = req_states.all_token_ids.gpu
        _suffix_ingest_kernel[
            (num_docs, triton.cdiv(min(self.max_model_len, max(self.corpus_len, 1)), _INGEST_BLOCK))
        ](
            token_ids,
            token_ids.stride(0),
            docs_gpu,
            num_docs,
            req_states.total_len.gpu,
            self.corpus,
            self.corpus_len,
            self.corpus_head,
            self.doc_seq,
            self.ingest_out[0:1],
            self.ingest_out[1:2],
            self.table,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=self.num_buckets,
            SLOTS=_BUCKET_SLOTS,
            BLOCK=_INGEST_BLOCK,
            num_warps=4,
        )
        self.corpus_head.copy_(self.ingest_out[0:1])
        self.doc_seq.copy_(self.ingest_out[1:2])

    @torch.inference_mode()
    def overlay_(
        self,
        mtp_drafts: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
        active_k: int,
    ) -> None:
        if num_reqs <= 0 or active_k <= 0:
            return
        token_ids = self.req_states.all_token_ids.gpu
        total_len = self.req_states.total_len.gpu
        k_po2 = max(1, triton.next_power_of_2(self.num_speculative_steps))
        lp1 = self.max_model_len + 1

        _hybrid_suffix_local_scan_kernel[(num_reqs, self.n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            lp1,
            MAX_SCAN=self.max_scan_tokens,
            MAX_DEPTH=self.max_depth,
            BLOCK=self.block_l,
            num_warps=4,
        )
        _hybrid_suffix_merge_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.n_blocks,
            lp1,
            self.corpus,
            self.corpus.shape[0],
            self.table,
            mtp_drafts,
            mtp_drafts.stride(0),
            int(active_k),
            int(self.min_match),
            HAS_CORPUS=self.has_corpus,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=self.num_buckets,
            SLOTS=_BUCKET_SLOTS,
            MAX_DEPTH=self.max_depth,
            DEPTH_PO2=triton.next_power_of_2(self.max_depth),
            K=self.num_speculative_steps,
            K_PO2=k_po2,
            NB_PO2=max(1, triton.next_power_of_2(self.n_blocks)),
            num_warps=4,
        )
