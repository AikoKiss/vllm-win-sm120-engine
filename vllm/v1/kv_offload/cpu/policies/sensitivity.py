# SPDX-License-Identifier: Apache-2.0
"""Sensitivity-aware tiered KV cache eviction policy (`eviction_policy="sensitivity"`).

Keeps high-value / quantization-sensitive KV chunks sticky in fast local RAM
(Tier 1) and evicts cold, one-shot bulk middle-context chunks first so they
spill down to the 100GbE network/storage tier (Tier 2):

Priority bands (min-heap evicts lowest band first):
  - Band 0 (Evict FIRST -> Network/Storage): One-shot bulk middle-context chunks
    past `sink_tokens` with zero reuse.
  - Band 1 (Warm -> Keep in RAM over cold bulk): Chunks reused once or recent
    volatile tail chunks within `tail_tokens` of request length.
  - Band 2 (Protected -> Sticky in RAM): Attention sinks & system prompts
    (`position <= sink_tokens`, default 1024 tokens) and hot multi-turn shared
    prefixes (`reuse_count >= hot_reuse_threshold`, default 2).

Configurable via environment variables:
  - VLLM_KV_TIER_SINK_TOKENS (default: 1024)
  - VLLM_KV_TIER_TAIL_TOKENS (default: 2048)
  - VLLM_KV_TIER_HOT_REUSE   (default: 2)
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)

# (band, capped_reuse, recency_rank, neg_position)
_PriorityKey = tuple[int, int, int, int]
_HeapEntry = tuple[_PriorityKey, OffloadKey]


@dataclass(slots=True)
class _RequestState:
    owner: object
    cache_generation: int
    rank: int


class SensitivityCachePolicy(CachePolicy):
    """3-band sensitivity + reuse + recency policy for Tier 1 (local RAM)."""

    def __init__(
        self,
        cache_capacity: int,
        sink_tokens: int | None = None,
        tail_tokens: int | None = None,
        hot_reuse_threshold: int | None = None,
    ) -> None:
        super().__init__(cache_capacity)
        self.sink_tokens = (
            int(sink_tokens)
            if sink_tokens is not None
            else int(os.getenv("VLLM_KV_TIER_SINK_TOKENS", "1024"))
        )
        self.tail_tokens = (
            int(tail_tokens)
            if tail_tokens is not None
            else int(os.getenv("VLLM_KV_TIER_TAIL_TOKENS", "2048"))
        )
        self.hot_reuse_threshold = (
            int(hot_reuse_threshold)
            if hot_reuse_threshold is not None
            else int(os.getenv("VLLM_KV_TIER_HOT_REUSE", "2"))
        )

        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._ranks: dict[OffloadKey, _PriorityKey] = {}
        self._positions: dict[OffloadKey, int] = {}
        self._reuse_counts: dict[OffloadKey, int] = {}
        self._evictable: set[OffloadKey] = set()
        self._heap: list[_HeapEntry] = []
        self._next_rank = 0
        self._cache_generation = 0

    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestState)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_rank += 1
            state = _RequestState(self, self._cache_generation, self._next_rank)
            req_context.set_state(state)
        return state.rank

    def _compute_priority(
        self,
        key: OffloadKey,
        recency: int,
        position: int | None,
        req_total_tokens: int | None = None,
    ) -> _PriorityKey:
        reuse = self._reuse_counts.get(key, 0)
        pos = position if position is not None else self._positions.get(key, -1)

        # Band 2: Attention sinks / system prompt prefix OR hot multi-turn prefix
        if (0 <= pos <= self.sink_tokens) or (reuse >= self.hot_reuse_threshold):
            band = 2
        # Band 1: Reused once OR recent volatile tail of active conversation
        elif reuse >= 1 or (
            req_total_tokens is not None
            and pos >= 0
            and (req_total_tokens - pos) <= self.tail_tokens
        ):
            band = 1
        # Band 0: Cold bulk middle-context (evict FIRST from RAM -> 100GbE tier)
        else:
            band = 0

        neg_pos = -pos if pos >= 0 else 0
        return (band, min(reuse, 8), recency, neg_pos)

    def _push_evictable(self, key: OffloadKey) -> None:
        heapq.heappush(self._heap, (self._ranks[key], key))

    def _is_current(self, entry: _HeapEntry) -> bool:
        rank, key = entry
        return key in self._evictable and self._ranks.get(key) == rank

    def _maybe_compact_heap(self) -> None:
        if len(self._heap) < max(64, 2 * len(self._evictable)):
            return
        self._heap = [(self._ranks[key], key) for key in self._evictable]
        heapq.heapify(self._heap)

    def _update_heap(self, updated_evictable: Sequence[OffloadKey]) -> None:
        if not updated_evictable:
            return
        if len(updated_evictable) >= max(64, len(self._evictable) // 4):
            self._heap = [(self._ranks[key], key) for key in self._evictable]
            heapq.heapify(self._heap)
        else:
            for key in updated_evictable:
                self._push_evictable(key)
            self._maybe_compact_heap()

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        position = req_context.get_offload_key_position(key)
        if position is not None:
            self._positions[key] = position
        recency = self._get_request_rank(req_context)
        self._ranks[key] = self._compute_priority(
            key, recency, position, req_context.num_tokens
        )
        if chunk.ref_cnt == 0:
            self._evictable.add(key)
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        self._ranks.pop(key, None)
        self._positions.pop(key, None)
        self._reuse_counts.pop(key, None)
        self._evictable.discard(key)

    @override
    def on_request_access(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        recency = self._get_request_rank(req_context)
        updated: list[OffloadKey] = []
        for key in keys:
            pos = req_context.get_offload_key_position(key)
            if pos is not None:
                self._positions[key] = pos
            if key in self.chunks:
                self._ranks[key] = self._compute_priority(
                    key, recency, pos, req_context.num_tokens
                )
                if key in self._evictable:
                    updated.append(key)
        self._update_heap(updated)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        ordered = order_request_keys(key_groups, req_context)
        updated: list[OffloadKey] = []
        for key in ordered:
            if key not in self.chunks:
                continue
            if key in reused_keys:
                self._reuse_counts[key] = self._reuse_counts.get(key, 0) + 1
            self._next_rank += 1
            pos = req_context.get_offload_key_position(key)
            if pos is not None:
                self._positions[key] = pos
            self._ranks[key] = self._compute_priority(
                key, self._next_rank, pos, req_context.num_tokens
            )
            if key in self._evictable:
                updated.append(key)
        self._update_heap(updated)

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []
        if len(self._evictable) < n:
            return None

        evicted: list[tuple[OffloadKey, ChunkStatus]] = []
        skipped: list[_HeapEntry] = []

        while len(evicted) < n and self._heap:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            _, key = entry
            if key in protected:
                skipped.append(entry)
                continue
            evicted.append((key, self.chunks[key]))
            self._evictable.discard(key)

        for entry in skipped:
            heapq.heappush(self._heap, entry)

        if len(evicted) < n:
            # Atomic rollback: restore any tentatively popped entries
            for key, _ in evicted:
                self._evictable.add(key)
                self._push_evictable(key)
            return None

        for key, _ in evicted:
            self.chunks.pop(key, None)
            self._ranks.pop(key, None)
            self._positions.pop(key, None)
            self._reuse_counts.pop(key, None)

        self._maybe_compact_heap()
        return evicted

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._positions.clear()
        self._reuse_counts.clear()
        self._evictable.clear()
        self._heap.clear()
        self._cache_generation += 1

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.chunks and key not in self._evictable:
            self._evictable.add(key)
            self._push_evictable(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)


def estimate_ram_kv_budget(
    *,
    num_layers: int,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    kv_dtype_bytes: int = 2,
    mla_latent_dim: int | None = None,
    host_ram_gb: float = 0.0,
    expert_ram_cache_gb: float = 0.0,
    reserved_os_ram_gb: float = 24.0,
    target_kv_ram_gb: float | None = None,
) -> dict[str, float | int]:
    """Estimate Tier 1 host RAM KV-cache capacity in tokens per GiB and max tokens.

    Supports both standard GQA/MHA (2 * num_layers * num_kv_heads * head_dim * dtype_bytes)
    and MLA / compressed-KV models (num_layers * mla_latent_dim * dtype_bytes).
    For NemoChonk-Nano-95B-A7B-Preview (sparse MQA / MLA-like latent KV), pass
    `mla_latent_dim` for exact sizing.
    """
    if mla_latent_dim is not None and mla_latent_dim > 0:
        bytes_per_token = int(num_layers) * int(mla_latent_dim) * int(kv_dtype_bytes)
    else:
        bytes_per_token = (
            2 * int(num_layers) * int(num_kv_heads) * int(head_dim) * int(kv_dtype_bytes)
        )
    bytes_per_token = max(1, bytes_per_token)
    gib = float(1024**3)
    tokens_per_gib = gib / float(bytes_per_token)
    free_for_kv = max(0.0, float(host_ram_gb) - float(reserved_os_ram_gb) - float(expert_ram_cache_gb))
    chosen_gb = (
        max(0.0, min(float(target_kv_ram_gb), free_for_kv))
        if target_kv_ram_gb is not None
        else min(free_for_kv, 64.0)
    )
    return {
        "bytes_per_token": bytes_per_token,
        "tokens_per_gib": round(tokens_per_gib, 1),
        "available_ram_for_kv_gb": round(free_for_kv, 2),
        "recommended_ram_kv_gb": round(chosen_gb, 2),
        "max_tokens_in_recommended_ram": int(chosen_gb * tokens_per_gib),
    }
