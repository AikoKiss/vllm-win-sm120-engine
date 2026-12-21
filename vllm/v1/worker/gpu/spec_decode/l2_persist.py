# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blackwell SM120+ Persisting L2 Cache arena for dense MTP drafter weights."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

_ALIGN_BYTES = 256
_EXCLUDED_SUBSTRING = ("embed_tokens", "lm_head", ".experts.")


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def _iter_priority_modules(draft_model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Collect dense MTP modules in critical-path priority order.

    Explicitly excludes `embed_tokens`, `lm_head`, and routed MoE `experts`.
    """
    inner = getattr(draft_model, "model", draft_model)
    named: dict[str, nn.Module] = dict(inner.named_modules())

    ordered: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()

    def _add(name: str) -> None:
        mod = named.get(name)
        if mod is None or id(mod) in seen:
            return
        if any(ex in name for ex in _EXCLUDED_SUBSTRING):
            return
        seen.add(id(mod))
        ordered.append((name, mod))

    # 1. Input projection
    _add("eagle_linear")

    # Determine layer names in deterministic order
    layers = getattr(inner, "layers", None)
    layer_prefixes: list[str] = []
    if isinstance(layers, nn.ModuleDict):
        layer_prefixes = [f"layers.{k}" for k in layers.keys()]
    elif isinstance(layers, nn.ModuleList):
        layer_prefixes = [f"layers.{i}" for i in range(len(layers))]

    # 2..9. Critical-path dense projections, then smaller projections & norms
    suffix_priority = (
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "mlp.shared_experts.w1",
        "mlp.shared_experts.w2",
        "mlp.routed_expert_up_proj",
        "mlp.routed_expert_down_proj",
        "mlp.gate",
        "self_attn.indexer.wq_b",
        "self_attn.indexer.wk_weights_proj",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "input_layernorm",
        "post_attention_layernorm",
        "mlp.shortcut_norm",
        "mlp.routed_expert_norm",
    )
    for suffix in suffix_priority:
        for lp in layer_prefixes:
            _add(f"{lp}.{suffix}")

    for name in ("norm_e", "norm_h", "norm"):
        _add(name)

    return ordered


def _module_own_tensors(mod: nn.Module) -> list[tuple[str, torch.Tensor, bool]]:
    """Return `(attr_name, tensor, is_param)` for direct CUDA tensors on `mod`."""
    items: list[tuple[str, torch.Tensor, bool]] = []
    for pname, param in mod.named_parameters(recurse=False):
        if isinstance(param, torch.Tensor) and param.is_cuda and param.numel() > 0:
            items.append((pname, param, True))
    for bname, buf in mod.named_buffers(recurse=False):
        if isinstance(buf, torch.Tensor) and buf.is_cuda and buf.numel() > 0:
            items.append((bname, buf, False))
    return items


def _resolve_budget_bytes(hw_max_bytes: int) -> int:
    # Default off (opt-in) after live NemoChonk 95B A/B showed 64-78 MiB
    # persisting L2 regresses target-model normal-L2 hit rate (+0.09..+0.13 ms/step)
    # and 20-34 MiB is within noise (+/-0.01..0.06 ms/step).
    raw = os.getenv("VLLM_SM120_MTP_L2_PERSIST_MB", "0").strip().lower()
    if raw in ("0", "off", "false", "no", "none", ""):
        return 0
    if raw == "auto":
        if hw_max_bytes >= 80 * 1024 * 1024:
            return min(20 * 1024 * 1024, hw_max_bytes)
        if hw_max_bytes >= 40 * 1024 * 1024:
            return min(16 * 1024 * 1024, hw_max_bytes)
        return 0
    try:
        mb = float(raw)
    except ValueError:
        logger.warning(
            "Invalid VLLM_SM120_MTP_L2_PERSIST_MB=%r; disabling MTP L2 persist.",
            raw,
        )
        return 0
    if mb <= 0:
        return 0
    return min(int(mb * 1024 * 1024), hw_max_bytes)


def collect_side_streams(draft_model: nn.Module) -> list[torch.cuda.Stream]:
    """Collect any RoutedMoEOverlap side streams attached to `draft_model`."""
    streams: list[torch.cuda.Stream] = []
    seen: set[int] = set()
    for mod in draft_model.modules():
        overlap = getattr(mod, "routed_moe_overlap", None)
        if overlap is None:
            continue
        for attr in ("side_stream", "fork_stream"):
            st = getattr(overlap, attr, None)
            if isinstance(st, torch.cuda.Stream):
                handle = int(st.cuda_stream)
                if handle and handle not in seen:
                    seen.add(handle)
                    streams.append(st)
    return streams


class MTPL2PersistArena:
    """Packs hot dense MTP weights into one contiguous persisting-L2 VRAM arena."""

    def __init__(self, device: torch.device, hw_max_bytes: int, budget_bytes: int):
        self.device = device
        self.device_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.hw_max_bytes = hw_max_bytes
        self.budget_bytes = budget_bytes
        self.buffer: torch.Tensor | None = None
        self.base_ptr: int = 0
        self.arena_bytes: int = 0
        self.limit_bytes: int = 0
        self.packed_modules: list[str] = []
        self.packed_tensors: int = 0
        self.side_streams: list[torch.cuda.Stream] = []

    def pack_model(self, draft_model: nn.Module) -> int:
        candidates = _iter_priority_modules(draft_model)
        selected: list[tuple[str, nn.Module, list[tuple[str, torch.Tensor, bool]]]] = []
        offset = 0
        for name, mod in candidates:
            tensors = _module_own_tensors(mod)
            if not tensors:
                continue
            mod_bytes = 0
            local_off = offset
            for _, t, _ in tensors:
                aligned = _align_up(local_off)
                mod_bytes += (aligned - local_off) + (t.numel() * t.element_size())
                local_off = aligned + (t.numel() * t.element_size())
            if offset + mod_bytes > self.budget_bytes:
                continue
            selected.append((name, mod, tensors))
            offset = local_off

        if not selected or offset == 0:
            logger.info(
                "MTP L2 persist arena: no dense modules fit budget %.2f MiB.",
                self.budget_bytes / (1024 * 1024),
            )
            return 0

        total_bytes = _align_up(offset)
        # Keep arena size strictly <= hardware max persisting L2 size.
        if total_bytes > self.hw_max_bytes:
            return 0

        self.buffer = torch.empty(total_bytes, dtype=torch.uint8, device=self.device)
        self.base_ptr = int(self.buffer.data_ptr())
        self.arena_bytes = total_bytes

        cursor = 0
        for name, mod, tensors in selected:
            for attr, t, is_param in tensors:
                src = t.detach().contiguous()
                nbytes = src.numel() * src.element_size()
                cursor = _align_up(cursor)
                dst_u8 = self.buffer[cursor : cursor + nbytes]
                dst_u8.copy_(src.view(torch.uint8).reshape(-1))
                view = dst_u8.view(src.dtype).view(src.shape)
                if is_param:
                    new_param = nn.Parameter(view, requires_grad=False)
                    # Preserve vLLM metadata attributes (e.g. weight_loader, input_dim).
                    for k, v in t.__dict__.items():
                        setattr(new_param, k, v)
                    setattr(mod, attr, new_param)
                else:
                    mod.register_buffer(attr, view)
                cursor += nbytes
                self.packed_tensors += 1
            setattr(mod, "_sm120_l2_persist", True)
            self.packed_modules.append(name)

        self.limit_bytes = int(
            torch.ops._C.l2_persist_set_limit_sm120(self.device_idx, self.arena_bytes)
        )
        self.side_streams = collect_side_streams(draft_model)

        # Warm the arena once under persisting policy so L2 is immediately hot.
        st = current_stream()
        with self.active_on_streams([st]):
            _ = self.buffer[: (self.arena_bytes // 4) * 4].view(torch.int32).sum()

        logger.info(
            "MTP L2 persist arena active: %.2f / %.2f MiB (hw max %.2f MiB), "
            "%d modules (%d tensors), base=0x%x, side_streams=%d, modules=%s",
            self.arena_bytes / (1024 * 1024),
            self.budget_bytes / (1024 * 1024),
            self.hw_max_bytes / (1024 * 1024),
            len(self.packed_modules),
            self.packed_tensors,
            self.base_ptr,
            len(self.side_streams),
            self.packed_modules,
        )
        return self.arena_bytes

    def _set_streams(self, streams: Iterable[torch.cuda.Stream], enable: bool) -> None:
        if self.arena_bytes <= 0 or self.base_ptr == 0:
            return
        seen: set[int] = set()
        for st in streams:
            if st is None:
                continue
            handle = int(st.cuda_stream)
            if handle == 0 or handle in seen:
                continue
            seen.add(handle)
            torch.ops._C.l2_persist_set_stream_window_sm120(
                handle,
                self.base_ptr if enable else 0,
                self.arena_bytes if enable else 0,
                enable,
            )

    def enable_on_streams(self, streams: Iterable[torch.cuda.Stream]) -> None:
        self._set_streams(streams, True)

    def disable_on_streams(self, streams: Iterable[torch.cuda.Stream]) -> None:
        self._set_streams(streams, False)

    @contextmanager
    def active_on_streams(
        self, streams: Iterable[torch.cuda.Stream] | None = None
    ) -> Iterator[None]:
        stream_list: list[torch.cuda.Stream] = []
        if streams is not None:
            stream_list.extend(streams)
        else:
            stream_list.append(current_stream())
        stream_list.extend(self.side_streams)
        self.enable_on_streams(stream_list)
        try:
            yield
        finally:
            self.disable_on_streams(stream_list)

    @contextmanager
    def capture_context(self, capture_stream: torch.cuda.Stream) -> Iterator[None]:
        streams = [capture_stream, *self.side_streams]
        # RoutedMoEOverlap may swap the actual torch.cuda.graph capture stream
        # to a priority stream; include it when present.
        try:
            from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
                _graph_capture_stream,
            )

            streams.append(
                _graph_capture_stream(self.device_idx, highest_priority=True)
            )
            streams.append(
                _graph_capture_stream(self.device_idx, highest_priority=False)
            )
        except Exception:
            pass
        self.enable_on_streams(streams)
        try:
            yield
        finally:
            self.disable_on_streams(streams)


def maybe_create_mtp_l2_arena(
    draft_model: nn.Module, device: torch.device
) -> MTPL2PersistArena | None:
    """Create and pack an `MTPL2PersistArena` when enabled and supported."""
    if (
        not current_platform.is_cuda()
        or device.type != "cuda"
        or not hasattr(torch.ops._C, "l2_persist_max_bytes_sm120")
        or not hasattr(torch.ops._C, "l2_persist_set_limit_sm120")
        or not hasattr(torch.ops._C, "l2_persist_set_stream_window_sm120")
    ):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    hw_max = int(torch.ops._C.l2_persist_max_bytes_sm120(dev_idx))
    if hw_max <= 0:
        return None
    budget = _resolve_budget_bytes(hw_max)
    if budget <= 0:
        return None
    arena = MTPL2PersistArena(device, hw_max, budget)
    packed = arena.pack_model(draft_model)
    return arena if packed > 0 else None
