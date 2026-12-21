# SPDX-License-Identifier: Apache-2.0
"""Windows 3-SSD Read-Only DirectStorage 1.4 / IoRing Expert Streaming for ML5 / NemoChonk.

Provides:
  1. Offline slab converter CLI:
       python -m vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage \
         --model-dir "D:\\path\\to\\NemoChonk-Nano-95B-A7B-Preview" \
         --out-dirs "E:\\ml5_experts;F:\\ml5_experts;G:\\ml5_experts" \
         --layout mirrored --read-only --verify
     Packs each routed MXFP4 expert `(w1 | w1_scale | w2 | w2_scale)` into an
     exact 4KB-aligned record (for NemoChonk: 3,342,336 B = 3.1875 MiB = 816 x 4096,
     zero padding waste!) across 1-N NVMe SSDs in `mirrored`, `striped`, or `single`
     layout. Peak RAM during conversion is < 2 GiB.
  2. `ML5ExpertStreamManager`:
     Exclusive 3-tier memory hierarchy:
       - Tier 0 (VRAM Hot Pool): single contiguous uint8 tensor
         `[num_cache_slots + num_scratch_slots, slot_stride_bytes]` with zero-copy
         `as_strided` views for `w13_weight`, `w13_weight_scale`, `w2_weight`,
         `w2_weight_scale` (fed directly into `mxfp4_w4a16_moe_clamped_relu2_sm120`
         and `mxfp4_dequant_experts_sm120`).
       - Tier 1 (32 GB Model RAM Warm Cache): strictly exclusive VirtualLock'd
         4-way CLOCK host RAM cache managed in C++ (`_expert_direct_C`). Evicted
         Tier 0 VRAM victims spill to Tier 1 RAM over full-duplex PCIe D2H; Tier 1
         hits promote back to VRAM via async H2D DMA.
       - Tier 2 (3-SSD Read-Only DirectStorage 1.4 / IoRing Pool): heterogeneous
         multi-SSD scheduler (sub-expert proportional split for small decode misses
         + EFT water-filled assignment for large prefill waves) with zero SSD writes.

Environment variables:
  VLLM_ML5_EXPERT_SLAB_DIRS          = ';'-separated list of SSD slab dirs (enables streaming)
  VLLM_ML5_EXPERT_IO_BACKEND         = direct_gpu | dstorage_gpu | dstorage_mem | ioring_mt | auto
  VLLM_ML5_EXPERT_MCDM_FALLBACK      = ioring_mt | dstorage_mem (default ioring_mt)
  VLLM_ML5_EXPERT_GPU_CACHE_MB       = VRAM Tier 0 pool MiB (default 12288 on >=28GB, auto-clamped)
  VLLM_ML5_EXPERT_RAM_CACHE_MB       = Host RAM Tier 1 cache MiB (default 28672)
  VLLM_ML5_EXPERT_STAGING_MB         = Staging buffer MiB (default 256)
  VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE = IoRing workers per SSD (default 6)
  VLLM_ML5_EXPERT_DRIVE_WEIGHTS      = 'auto' or comma-separated e.g. '66,50,41'
  VLLM_ML5_EXPERT_SPLIT_MAX          = max cold experts per batch to sub-split across drives (default 6)
  VLLM_ML5_EXPERT_ASYNC_PREFETCH     = '1' to overlap reads behind attention/GDP + shared experts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import stat
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SECTOR_SIZE = 4096
SLAB_MANIFEST = "ml5_experts_slab.json"
SLAB_DATA = "ml5_experts_slab.bin"
SLAB_VERSION = 1


def align_up(value: int, alignment: int = SECTOR_SIZE) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def parse_slab_dirs(spec: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[Path]:
    if isinstance(spec, (str, os.PathLike)):
        raw = str(spec).strip()
        if not raw:
            return []
        return [Path(p.strip()) for p in raw.split(";") if p.strip()]
    return [Path(str(p).strip()) for p in spec if str(p).strip()]


def parse_drive_weights(spec: str | None) -> list[float] | None:
    if not spec:
        return None
    raw = spec.strip().lower()
    if not raw or raw == "auto":
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def is_expert_streaming_enabled() -> bool:
    return bool(os.getenv("VLLM_ML5_EXPERT_SLAB_DIRS", "").strip())


def _import_native() -> Any:
    import vllm._expert_direct_C as exp_c
    return exp_c


@dataclass
class PrefetchHandle:
    """In-flight async decode expert fetch for a single MoE layer."""
    slab_layer_idx: int
    unique_eids: list[int]
    slot_indices: list[int]
    gid_to_slot: dict[int, int]
    topk_ids_cpu: torch.Tensor
    slot_topk_ids: torch.Tensor | None
    has_io: bool
    copy_done_event: torch.cuda.Event | None


class ML5ExpertStreamManager:
    """Exclusive Tier 0 (VRAM) <-> Tier 1 (RAM) <-> Tier 2 (3-SSD RO) manager."""

    SCRATCH_WAVE_SIZE = 32
    NUM_SCRATCH_SLOTS = 64  # 2x 32 double-buffered prefill ping-pong waves

    def __init__(
        self,
        slab_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        *,
        cuda_device: int = 0,
        gpu_cache_mb: int | None = None,
        ram_cache_mb: int | None = None,
        staging_mb: int | None = None,
        io_backend: str | None = None,
        mcdm_fallback: str | None = None,
        io_threads_per_drive: int | None = None,
        drive_weights: list[float] | None = None,
        split_max_experts: int | None = None,
        register_ram_cuda: bool = True,
        allocate_vram_pool: bool = True,
    ) -> None:
        roots = parse_slab_dirs(slab_dirs)
        if not roots:
            raise ValueError("ML5ExpertStreamManager requires at least one slab directory")

        metas: list[dict[str, Any]] = []
        data_paths: list[str] = []
        for root in roots:
            mp = root / SLAB_MANIFEST
            if not mp.is_file():
                raise FileNotFoundError(f"Missing expert slab manifest: {mp}")
            meta = json.loads(mp.read_text(encoding="utf-8"))
            dp = root / str(meta.get("data_file", SLAB_DATA))
            if not dp.is_file():
                raise FileNotFoundError(f"Missing expert slab data file: {dp}")
            metas.append(meta)
            data_paths.append(str(dp))

        base = metas[0]
        layout = str(base.get("layout", "mirrored")).lower()
        if layout == "striped":
            num_shards = int(base.get("num_shards", len(roots)))
            if len(roots) != num_shards:
                raise ValueError(
                    f"Striped expert slab expects {num_shards} dirs, got {len(roots)}"
                )
            paired = sorted(
                zip(metas, data_paths),
                key=lambda p: int(p[0].get("shard_index", 0)),
            )
            metas = [p[0] for p in paired]
            data_paths = [p[1] for p in paired]
        elif len(roots) >= 2:
            layout = "mirrored"
        else:
            layout = "single"

        self.layout = layout
        self.meta = base
        self.data_paths = data_paths
        self.cuda_device = int(cuda_device)
        self.device = torch.device("cuda", self.cuda_device)
        self.num_moe_layers = int(base["num_moe_layers"])
        self.moe_layer_indices: list[int] = [int(x) for x in base["moe_layer_indices"]]
        self.layer_idx_to_slab: dict[int, int] = {
            lidx: i for i, lidx in enumerate(self.moe_layer_indices)
        }
        self.include_mtp = bool(base.get("include_mtp", False))
        self.mtp_slab_layer_idx: int | None = (
            int(base["mtp_slab_layer_idx"]) if self.include_mtp else None
        )
        self.num_experts_per_layer = int(base["num_experts_per_layer"])
        self.num_experts_total = self.num_moe_layers * self.num_experts_per_layer
        self.hidden_size = int(base["hidden_size"])
        self.intermediate_size = int(base["intermediate_size"])
        self.w1_offset = int(base["w1_offset"])
        self.w1_bytes = int(base["w1_bytes"])
        self.w1_scale_offset = int(base["w1_scale_offset"])
        self.w1_scale_bytes = int(base["w1_scale_bytes"])
        self.w2_offset = int(base["w2_offset"])
        self.w2_bytes = int(base["w2_bytes"])
        self.w2_scale_offset = int(base["w2_scale_offset"])
        self.w2_scale_bytes = int(base["w2_scale_bytes"])
        self.record_bytes = int(base["record_bytes"])
        self.slot_stride = int(base["slot_stride_bytes"])

        # Resolve configuration from arguments / env
        resolved_backend = (
            io_backend or os.getenv("VLLM_ML5_EXPERT_IO_BACKEND", "direct_gpu")
        ).strip().lower()
        resolved_mcdm_fb = (
            mcdm_fallback or os.getenv("VLLM_ML5_EXPERT_MCDM_FALLBACK", "ioring_mt")
        ).strip().lower()
        resolved_threads = int(
            io_threads_per_drive
            if io_threads_per_drive is not None
            else (os.getenv("VLLM_ML5_EXPERT_IO_THREADS_PER_DRIVE", "6") or "6")
        )
        resolved_staging_mb = int(
            staging_mb
            if staging_mb is not None
            else (os.getenv("VLLM_ML5_EXPERT_STAGING_MB", "256") or "256")
        )
        resolved_ram_mb = int(
            ram_cache_mb
            if ram_cache_mb is not None
            else (os.getenv("VLLM_ML5_EXPERT_RAM_CACHE_MB", "28672") or "28672")
        )
        resolved_gpu_mb = int(
            gpu_cache_mb
            if gpu_cache_mb is not None
            else (os.getenv("VLLM_ML5_EXPERT_GPU_CACHE_MB", "12288") or "12288")
        )
        resolved_split_max = int(
            split_max_experts
            if split_max_experts is not None
            else (os.getenv("VLLM_ML5_EXPERT_SPLIT_MAX", "6") or "6")
        )
        resolved_weights = (
            drive_weights
            if drive_weights is not None
            else parse_drive_weights(os.getenv("VLLM_ML5_EXPERT_DRIVE_WEIGHTS"))
        )

        # Initialize native C++ 3-SSD streamer
        exp_c = _import_native()
        self._streamer = exp_c.ExpertDirectStreamer(
            mode=resolved_backend,
            cuda_device=self.cuda_device,
            staging_bytes=resolved_staging_mb * 1024 * 1024,
            io_threads_per_drive=resolved_threads,
            mcdm_fallback=resolved_mcdm_fb,
        )
        self._streamer.attach_slabs(
            paths=self.data_paths,
            layout=self.layout,
            slot_stride=self.slot_stride,
            num_experts_total=self.num_experts_total,
            drive_weights=resolved_weights,
            auto_calibrate=True,
        )
        self._streamer.set_split_max_experts(resolved_split_max)

        # Configure exclusive Tier 1 Host RAM warm cache
        if resolved_ram_mb > 0:
            self._streamer.configure_ram_cache(
                cache_bytes=resolved_ram_mb * 1024 * 1024,
                record_bytes=self.slot_stride,
                register_cuda=register_ram_cuda,
            )

        # Dedicated CUDA streams for overlapped H2D / D2H DMA
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self._prefill_events: list[torch.cuda.Event] = [
            torch.cuda.Event(blocking=False),
            torch.cuda.Event(blocking=False),
        ]
        # Pre-allocated pinned CPU staging tensor for zero-churn decode slot remap
        self._decode_slot_cpu = torch.empty((64 * 16,), dtype=torch.int32, pin_memory=True)
        self._lock = threading.Lock()

        # Allocate Tier 0 VRAM hot expert pool + double-buffered scratch region
        self.vram_pool: torch.Tensor | None = None
        self.pool_w1: torch.Tensor | None = None
        self.pool_w1s: torch.Tensor | None = None
        self.pool_w2: torch.Tensor | None = None
        self.pool_w2s: torch.Tensor | None = None
        self.num_cache_slots = 0
        self.total_slots = 0
        self.slot_to_gid: list[int] = []
        self.slot_ref: list[int] = []
        self.slot_ready_event: list[torch.cuda.Event | None] = []
        self.gid_to_slot: dict[int, int] = {}
        self.clock_hand = 0
        # Optional disjoint peer-ownership filter (Strata DISJOINT_EXPERT_CACHE):
        # experts held by a peer GPU are excluded from primary VRAM promotion.
        self._disjoint_cache_enabled = (
            os.getenv("VLLM_ML5_DISJOINT_EXPERT_CACHE", "0") == "1"
        )
        self._peer_owned_gids: set[int] = set()

        # Eviction policy: 2-bit saturating LFU-CLOCK (default) or classic 1-bit CLOCK
        self.evict_policy = (
            os.getenv("VLLM_ML5_EXPERT_EVICT_POLICY", "lfu_clock").strip().lower()
        )
        if self.evict_policy not in ("lfu_clock", "clock"):
            self.evict_policy = "lfu_clock"

        # Tier 0 & Tier 1/2 telemetry
        self.tier0_hits = 0
        self.tier0_misses = 0
        self.tier0_evictions = 0
        self.tier0_spills = 0
        self.decode_sync_calls = 0
        self.decode_async_calls = 0
        self.io_wait_ms_total = 0.0

        if allocate_vram_pool:
            self._allocate_vram_pool(resolved_gpu_mb)

        stats = self._streamer.get_stats()
        logger.info(
            "Initialized ML5ExpertStreamManager: backend=%s layout=%s drives=%d "
            "bw=%s MB/s tier0=%d slots (%.2f GiB VRAM) tier1=%d slots (%.2f GiB RAM, "
            "locked=%s, cuda_reg=%s) scratch=%d slots split_max=%d%s",
            self._streamer.backend,
            self.layout,
            len(self.data_paths),
            [round(x, 0) for x in stats["drive_bw_mbps"]],
            self.num_cache_slots,
            (self.num_cache_slots * self.slot_stride) / (1024**3),
            stats["ram_cache_slots"],
            stats["ram_cache_bytes"] / (1024**3),
            bool(stats["ram_cache_locked"]),
            bool(stats["ram_cuda_registered"]),
            self.NUM_SCRATCH_SLOTS,
            resolved_split_max,
            f" [{self._streamer.init_notes}]" if self._streamer.init_notes else "",
        )

    def _allocate_vram_pool(self, gpu_cache_mb: int) -> None:
        slot_bytes = self.slot_stride
        desired_slots = max(self.SCRATCH_WAVE_SIZE * 2, (gpu_cache_mb * 1024 * 1024) // slot_bytes)
        self.num_cache_slots = desired_slots
        self.total_slots = desired_slots + self.NUM_SCRATCH_SLOTS
        self.vram_pool = torch.empty(
            (self.total_slots, slot_bytes),
            dtype=torch.uint8,
            device=self.device,
        )
        base_storage = self.vram_pool.untyped_storage()
        # Zero-copy as_strided views directly over the packed pool!
        # Both mxfp4_w4a16_moe_clamped_relu2_sm120 and mxfp4_dequant_experts_sm120
        # index experts using .stride(0) == slot_bytes.
        n_exp = self.total_slots
        H = self.hidden_size
        N = self.intermediate_size
        self.pool_w1 = torch.empty(0, dtype=torch.uint8, device=self.device).set_(
            base_storage,
            self.w1_offset,
            (n_exp, N, H // 2),
            (slot_bytes, H // 2, 1),
        )
        self.pool_w1s = torch.empty(0, dtype=torch.uint8, device=self.device).set_(
            base_storage,
            self.w1_scale_offset,
            (n_exp, N, H // 32),
            (slot_bytes, H // 32, 1),
        )
        self.pool_w2 = torch.empty(0, dtype=torch.uint8, device=self.device).set_(
            base_storage,
            self.w2_offset,
            (n_exp, H, N // 2),
            (slot_bytes, N // 2, 1),
        )
        self.pool_w2s = torch.empty(0, dtype=torch.uint8, device=self.device).set_(
            base_storage,
            self.w2_scale_offset,
            (n_exp, H, N // 32),
            (slot_bytes, N // 32, 1),
        )
        self.slot_to_gid = [-1] * self.num_cache_slots
        self.slot_ref = [0] * self.num_cache_slots
        self.slot_ready_event = [None] * self.num_cache_slots
        self.gid_to_slot = {}
        self.clock_hand = 0

    @property
    def backend(self) -> str:
        return str(self._streamer.backend)

    def resolve_slab_layer_idx(self, prefix: str) -> int:
        """Map a vLLM MoE layer prefix like `model.layers.5.mlp.experts` -> slab layer idx."""
        if "mtp" in prefix:
            if self.mtp_slab_layer_idx is None:
                raise RuntimeError(
                    f"Expert slab does not include MTP experts (layer {prefix}); "
                    "re-run slab converter with --include-mtp."
                )
            return self.mtp_slab_layer_idx
        import re
        m = re.search(r"layers\.(\d+)\.", prefix)
        if not m:
            raise ValueError(f"Cannot determine MoE layer index from prefix {prefix!r}")
        lidx = int(m.group(1))
        if lidx in self.layer_idx_to_slab:
            return self.layer_idx_to_slab[lidx]
        raise KeyError(
            f"Layer {lidx} (prefix {prefix!r}) not found in slab moe_layer_indices={self.moe_layer_indices}"
        )

    def global_eid(self, slab_layer_idx: int, local_eid: int) -> int:
        return slab_layer_idx * self.num_experts_per_layer + local_eid

    def slot_vram_ptr(self, slot_idx: int) -> int:
        assert self.vram_pool is not None
        return self.vram_pool.data_ptr() + slot_idx * self.slot_stride

    def set_peer_owned_experts(self, gids: set[int] | list[int]) -> None:
        """Register experts owned by a peer GPU tier (Strata DISJOINT_EXPERT_CACHE)."""
        with self._lock:
            self._peer_owned_gids = {int(g) for g in gids}

    def is_peer_owned(self, gid: int) -> bool:
        return self._disjoint_cache_enabled and gid in self._peer_owned_gids

    def _touch_slot(self, s: int, *, is_new: bool = False) -> None:
        if self.evict_policy == "lfu_clock":
            self.slot_ref[s] = 1 if is_new else min(3, self.slot_ref[s] + 1)
        else:
            self.slot_ref[s] = 1

    def _select_victim_slots(self, count: int, pinned: set[int]) -> list[int]:
        """Select `count` Tier 0 VRAM slots via 2-bit LFU-CLOCK or 1-bit CLOCK, never evicting `pinned`."""
        C = self.num_cache_slots
        chosen: list[int] = []
        chosen_set: set[int] = set()
        # First pass: empty slots
        for _ in range(C):
            if len(chosen) >= count:
                return chosen
            s = self.clock_hand
            self.clock_hand = (s + 1) % C
            if self.slot_to_gid[s] == -1 and s not in pinned and s not in chosen_set:
                chosen.append(s)
                chosen_set.add(s)
        # Second pass: LFU-CLOCK / CLOCK sweep
        attempts = 0
        max_attempts = C * (6 if self.evict_policy == "lfu_clock" else 4) + count
        while len(chosen) < count and attempts < max_attempts:
            attempts += 1
            s = self.clock_hand
            self.clock_hand = (s + 1) % C
            if s in pinned or s in chosen_set:
                continue
            if self.slot_ref[s] > 0:
                if self.evict_policy == "lfu_clock":
                    self.slot_ref[s] -= 1
                else:
                    self.slot_ref[s] = 0
                continue
            chosen.append(s)
            chosen_set.add(s)
        if len(chosen) < count:
            raise RuntimeError(
                f"Tier 0 VRAM pool too small to pin {len(pinned)} experts and allocate {count} victims"
            )
        return chosen

    def _prepare_decode_locked(
        self,
        slab_layer_idx: int,
        topk_ids_gpu: torch.Tensor,
        *,
        async_mode: bool,
        compute_stream: torch.cuda.Stream,
    ) -> PrefetchHandle:
        assert self.vram_pool is not None
        topk_cpu = topk_ids_gpu.detach().to("cpu", non_blocking=False)
        flat = topk_cpu.reshape(-1).tolist()
        uniq_local: list[int] = []
        seen_local: set[int] = set()
        for eid in flat:
            if 0 <= eid < self.num_experts_per_layer and eid not in seen_local:
                seen_local.add(eid)
                uniq_local.append(eid)

        base_gid = slab_layer_idx * self.num_experts_per_layer
        pinned_slots: set[int] = set()
        miss_gids: list[int] = []
        gid_to_slot: dict[int, int] = {}

        for le in uniq_local:
            gid = base_gid + le
            s = self.gid_to_slot.get(gid)
            if s is not None:
                self._touch_slot(s, is_new=False)
                pinned_slots.add(s)
                gid_to_slot[gid] = s
                self.tier0_hits += 1
            else:
                miss_gids.append(gid)
                self.tier0_misses += 1

        # Handle case where batch selects more unique experts than cache can hold
        if len(miss_gids) > self.num_cache_slots - len(pinned_slots):
            raise RuntimeError(
                f"Decode batch needs {len(uniq_local)} unique experts > Tier 0 cache ({self.num_cache_slots})"
            )

        copy_ev: torch.cuda.Event | None = None
        if miss_gids:
            # Make sure any prior async fetch finished before mutating Tier 0/1
            self._streamer.wait_fetch_async()
            victims = self._select_victim_slots(len(miss_gids), pinned_slots)

            # Collect evicted VRAM experts for exclusive Tier 1 RAM spill
            spill_gids: list[int] = []
            spill_vptrs: list[int] = []
            fetch_vptrs: list[int] = []

            for gid, s in zip(miss_gids, victims):
                old_gid = self.slot_to_gid[s]
                if old_gid != -1:
                    self.gid_to_slot.pop(old_gid, None)
                    self.tier0_evictions += 1
                    spill_gids.append(old_gid)
                    spill_vptrs.append(self.slot_vram_ptr(s))
                self.slot_to_gid[s] = gid
                self._touch_slot(s, is_new=True)
                self.gid_to_slot[gid] = s
                gid_to_slot[gid] = s
                pinned_slots.add(s)
                fetch_vptrs.append(self.slot_vram_ptr(s))

            # Order D2H victim spill after current compute completes on victim slots
            if spill_gids:
                self.d2h_stream.wait_stream(compute_stream)
                spilled = self._streamer.spill_vram_to_ram(
                    spill_gids,
                    spill_vptrs,
                    int(self.d2h_stream.cuda_stream),
                    protect_eids=miss_gids,
                )
                self.tier0_spills += int(spilled)
                spill_ev = torch.cuda.Event(blocking=False)
                spill_ev.record(self.d2h_stream)
                self.copy_stream.wait_event(spill_ev)
            else:
                self.copy_stream.wait_stream(compute_stream)

            if async_mode:
                self._streamer.start_fetch_async(
                    miss_gids,
                    fetch_vptrs,
                    copy_stream=int(self.copy_stream.cuda_stream),
                    populate_ram_on_miss=False,
                )
            else:
                self._streamer.fetch_experts_to_vram(
                    miss_gids,
                    fetch_vptrs,
                    copy_stream=int(self.copy_stream.cuda_stream),
                    populate_ram_on_miss=False,
                )
                copy_ev = torch.cuda.Event(blocking=False)
                copy_ev.record(self.copy_stream)

        # Build remapped slot_topk_ids using reusable pinned CPU buffer (zero alloc!)
        M, K = topk_cpu.shape
        total_elems = M * K
        if total_elems <= self._decode_slot_cpu.numel():
            buf = self._decode_slot_cpu[:total_elems]
            buf_np = buf.numpy()
            for i, eid in enumerate(flat):
                buf_np[i] = gid_to_slot[base_gid + eid] if 0 <= eid < self.num_experts_per_layer else -1
            slot_topk_ids = buf.view(M, K).to(self.device, non_blocking=True)
        else:
            remapped = [
                gid_to_slot[base_gid + eid] if 0 <= eid < self.num_experts_per_layer else -1
                for eid in flat
            ]
            slot_topk_ids = torch.tensor(
                remapped, dtype=torch.int32
            ).view(M, K).to(self.device, non_blocking=True)

        return PrefetchHandle(
            slab_layer_idx=slab_layer_idx,
            unique_eids=uniq_local,
            slot_indices=list(pinned_slots),
            gid_to_slot=gid_to_slot,
            topk_ids_cpu=topk_cpu,
            slot_topk_ids=slot_topk_ids,
            has_io=bool(miss_gids),
            copy_done_event=copy_ev,
        )

    def start_decode_prefetch(
        self, slab_layer_idx: int, topk_ids_gpu: torch.Tensor
    ) -> PrefetchHandle:
        """Kick off async RAM + 3-SSD DirectStorage/IoRing expert prefetch at block entry."""
        cs = torch.cuda.current_stream(self.device)
        with self._lock:
            return self._prepare_decode_locked(
                slab_layer_idx, topk_ids_gpu, async_mode=True, compute_stream=cs
            )

    def finish_decode_prefetch(
        self, handle: PrefetchHandle, compute_stream: torch.cuda.Stream | None = None
    ) -> torch.Tensor:
        """Wait for async fetch to enqueue and synchronize compute_stream with copy_stream."""
        cs = compute_stream or torch.cuda.current_stream(self.device)
        if handle.has_io:
            t_wait0 = time.perf_counter()
            if handle.copy_done_event is None:
                self.decode_async_calls += 1
                self._streamer.wait_fetch_async()
                ev = torch.cuda.Event(blocking=False)
                ev.record(self.copy_stream)
                handle.copy_done_event = ev
            else:
                self.decode_sync_calls += 1
            cs.wait_event(handle.copy_done_event)
            self.io_wait_ms_total += (time.perf_counter() - t_wait0) * 1000.0
        assert handle.slot_topk_ids is not None
        return handle.slot_topk_ids

    def acquire_decode_sync(
        self, slab_layer_idx: int, topk_ids_gpu: torch.Tensor
    ) -> torch.Tensor:
        cs = torch.cuda.current_stream(self.device)
        with self._lock:
            h = self._prepare_decode_locked(
                slab_layer_idx, topk_ids_gpu, async_mode=False, compute_stream=cs
            )
        return self.finish_decode_prefetch(h, cs)

    def start_prefill_wave(
        self,
        slab_layer_idx: int,
        wave_buf_idx: int,
        local_eids: list[int],
        *,
        populate_ram_on_miss: bool = False,
        async_mode: bool = False,
    ) -> tuple[list[int], torch.cuda.Event | None, bool]:
        """Double-buffered prefill wave fetch into scratch slots [C..C+31] or [C+32..C+63].
        Tier 0 hits are used directly in-place without copying!
        When `async_mode=True`, launches the fetch on the persistent C++ worker
        thread so wave `k+1` overlaps truly with wave `k`'s GPU compute!
        Returns `(pool_slot_ids, ready_event_or_none, has_async_io)`.
        """
        assert self.vram_pool is not None
        assert len(local_eids) <= self.SCRATCH_WAVE_SIZE
        base_gid = slab_layer_idx * self.num_experts_per_layer
        scratch_base = self.num_cache_slots + (wave_buf_idx & 1) * self.SCRATCH_WAVE_SIZE

        slot_ids: list[int] = []
        miss_gids: list[int] = []
        miss_vptrs: list[int] = []
        scratch_off = 0

        for le in local_eids:
            gid = base_gid + le
            s = self.gid_to_slot.get(gid)
            if s is not None:
                self._touch_slot(s, is_new=False)
                self.tier0_hits += 1
                slot_ids.append(s)
            else:
                self.tier0_misses += 1
                sc = scratch_base + scratch_off
                scratch_off += 1
                slot_ids.append(sc)
                miss_gids.append(gid)
                miss_vptrs.append(self.slot_vram_ptr(sc))

        if miss_gids:
            # Make sure previous wave using this scratch buffer has finished compute
            ev_prev = self._prefill_events[wave_buf_idx & 1]
            self.copy_stream.wait_event(ev_prev)
            if async_mode:
                self._streamer.start_fetch_async(
                    miss_gids,
                    miss_vptrs,
                    copy_stream=int(self.copy_stream.cuda_stream),
                    populate_ram_on_miss=populate_ram_on_miss,
                )
                return slot_ids, None, True
            self._streamer.fetch_experts_to_vram(
                miss_gids,
                miss_vptrs,
                copy_stream=int(self.copy_stream.cuda_stream),
                populate_ram_on_miss=populate_ram_on_miss,
            )
            ev_ready = torch.cuda.Event(blocking=False)
            ev_ready.record(self.copy_stream)
            return slot_ids, ev_ready, False

        ev_ready = torch.cuda.Event(blocking=False)
        ev_ready.record(torch.cuda.current_stream(self.device))
        return slot_ids, ev_ready, False

    def wait_prefill_wave(
        self,
        wave_state: tuple[list[int], torch.cuda.Event | None, bool],
        compute_stream: torch.cuda.Stream | None = None,
    ) -> list[int]:
        slot_ids, ev_ready, has_async_io = wave_state
        cs = compute_stream or torch.cuda.current_stream(self.device)
        if has_async_io:
            self._streamer.wait_fetch_async()
            ev_ready = torch.cuda.Event(blocking=False)
            ev_ready.record(self.copy_stream)
        if ev_ready is not None:
            cs.wait_event(ev_ready)
        return slot_ids

    def mark_prefill_wave_consumed(self, wave_buf_idx: int) -> None:
        self._prefill_events[wave_buf_idx & 1].record(
            torch.cuda.current_stream(self.device)
        )

    def get_stats(self) -> dict[str, Any]:
        s = dict(self._streamer.get_stats())
        t0_total = self.tier0_hits + self.tier0_misses
        t1_hits = int(s.get("ram_cache_hits", 0))
        t2_reads = int(s.get("ssd_reads", 0))
        s.update(
            {
                "layout": self.layout,
                "evict_policy": self.evict_policy,
                "tier0_slots": self.num_cache_slots,
                "tier0_bytes": self.num_cache_slots * self.slot_stride,
                "tier0_hits": self.tier0_hits,
                "tier0_misses": self.tier0_misses,
                "tier0_hit_rate": round(self.tier0_hits / t0_total, 4) if t0_total > 0 else 0.0,
                "tier0_evictions": self.tier0_evictions,
                "tier0_spills": self.tier0_spills,
                "tier1_hits": t1_hits,
                "tier1_hit_rate": round(t1_hits / self.tier0_misses, 4) if self.tier0_misses > 0 else 0.0,
                "tier2_reads": t2_reads,
                "decode_async_calls": self.decode_async_calls,
                "decode_sync_calls": self.decode_sync_calls,
                "io_wait_ms_total": round(self.io_wait_ms_total, 2),
                "scratch_slots": self.NUM_SCRATCH_SLOTS,
            }
        )
        return s

    def close(self) -> None:
        if self._streamer is not None:
            self._streamer.close()
        self.vram_pool = None
        self.pool_w1 = None
        self.pool_w1s = None
        self.pool_w2 = None
        self.pool_w2s = None


# Singleton cache keyed by (cuda_device, normalized_dirs_str)
_STREAM_MANAGERS: dict[tuple[int, str], ML5ExpertStreamManager] = {}
_STREAM_MGR_LOCK = threading.Lock()


def get_or_create_stream_manager(cuda_device: int = 0) -> ML5ExpertStreamManager:
    dirs = os.getenv("VLLM_ML5_EXPERT_SLAB_DIRS", "").strip()
    if not dirs:
        raise RuntimeError("VLLM_ML5_EXPERT_SLAB_DIRS is not set")
    key = (int(cuda_device), dirs)
    with _STREAM_MGR_LOCK:
        mgr = _STREAM_MANAGERS.get(key)
        if mgr is None:
            mgr = ML5ExpertStreamManager(dirs, cuda_device=cuda_device)
            _STREAM_MANAGERS[key] = mgr
        return mgr


# ============================================================================
# Offline Multi-SSD Read-Only Expert Slab Converter
# ============================================================================
def _read_safetensors_headers(model_dir: Path) -> tuple[dict[str, tuple[str, int, int, str, list[int]]], dict[str, Any]]:
    idx_path = model_dir / "consolidated.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(wm.values()))
    info: dict[str, tuple[str, int, int, str, list[int]]] = {}
    for s in shards:
        sp = model_dir / s
        with open(sp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = v["data_offsets"]
                info[k] = (s, data_base + off0, off1 - off0, v["dtype"], list(v["shape"]))
    params_path = model_dir / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.is_file() else {}
    return info, params


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def convert_ml5_experts_to_slabs(
    model_dir: str | os.PathLike[str],
    out_dirs: str | Sequence[str | os.PathLike[str]],
    *,
    layout: str = "mirrored",
    include_mtp: bool = False,
    max_layers: int | None = None,
    read_only: bool = True,
    verify: bool = False,
) -> dict[str, Any]:
    """Pack NemoChonk/ML5 routed MXFP4 experts into 4KB-aligned read-only SSD slabs."""
    mpath = Path(model_dir)
    roots = parse_slab_dirs(out_dirs)
    if not roots:
        raise ValueError("Must specify at least one output directory")
    layout = layout.strip().lower()
    if layout not in ("mirrored", "striped", "single"):
        raise ValueError(f"Unsupported layout: {layout!r}")
    if layout == "single" and len(roots) != 1:
        raise ValueError("layout='single' requires exactly 1 output directory")
    if layout in ("mirrored", "striped") and len(roots) < 2:
        layout = "single"

    info, params = _read_safetensors_headers(mpath)
    moe_cfg = params.get("moe") or {}
    num_experts = int(moe_cfg.get("num_experts", 512))
    hidden_size = int(moe_cfg.get("expert_latent_dim", 768))
    intermediate_size = int(moe_cfg.get("expert_hidden_dim", 4096))

    # Discover sorted MoE layer indices from checkpoint
    layer_set: set[int] = set()
    for k in info:
        if k.startswith("layers.") and ".experts." in k:
            parts = k.split(".")
            layer_set.add(int(parts[1]))
    moe_layer_indices = sorted(layer_set)
    if max_layers is not None:
        moe_layer_indices = moe_layer_indices[: int(max_layers)]
    if not moe_layer_indices:
        raise RuntimeError(f"No routed MoE experts found in {mpath}")

    has_mtp_experts = any(
        k.startswith("mtp_layers.0.experts.") for k in info
    )
    use_mtp = bool(include_mtp and has_mtp_experts)

    # Probe exact byte sizes from first expert
    l0 = moe_layer_indices[0]
    w1_sz = info[f"layers.{l0}.experts.0.w1.weight"][2]
    w1s_sz = info[f"layers.{l0}.experts.0.w1.weight_scale"][2]
    w2_sz = info[f"layers.{l0}.experts.0.w2.weight"][2]
    w2s_sz = info[f"layers.{l0}.experts.0.w2.weight_scale"][2]

    w1_off = 0
    w1s_off = w1_off + w1_sz
    w2_off = w1s_off + w1s_sz
    w2s_off = w2_off + w2_sz
    rec_bytes = w2s_off + w2s_sz
    slot_stride = align_up(rec_bytes, SECTOR_SIZE)

    num_layers_total = len(moe_layer_indices) + (1 if use_mtp else 0)
    mtp_slab_idx = len(moe_layer_indices) if use_mtp else None
    total_experts = num_layers_total * num_experts

    print(
        f"Converting ML5 routed experts: layers={len(moe_layer_indices)}"
        f"{'+1(MTP)' if use_mtp else ''} experts/layer={num_experts} "
        f"total={total_experts} rec={rec_bytes} B stride={slot_stride} B "
        f"({slot_stride / 4096:.1f} sectors, pad={slot_stride - rec_bytes} B) "
        f"layout={layout} drives={len(roots)}"
    )

    # Ensure output directories and remove read-only flag if overwriting
    out_files = []
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        dp = root / SLAB_DATA
        if dp.exists():
            os.chmod(dp, stat.S_IREAD | stat.S_IWRITE)
        out_files.append(open(dp, "wb"))

    # Open safetensors shards read-only for fast seek reads
    shard_fps: dict[str, Any] = {}
    layer_buf = np.empty((num_experts, slot_stride), dtype=np.uint8)
    if slot_stride > rec_bytes:
        layer_buf[:, rec_bytes:] = 0

    t0 = time.perf_counter()
    bytes_written_logical = 0

    def _get_fp(shard_name: str) -> Any:
        fp = shard_fps.get(shard_name)
        if fp is None:
            fp = open(mpath / shard_name, "rb", buffering=0)
            shard_fps[shard_name] = fp
        return fp

    def _read_exact(key: str, dst_mv: memoryview) -> None:
        s_name, off, sz, _, _ = info[key]
        fp = _get_fp(s_name)
        fp.seek(off)
        got = 0
        while got < sz:
            n = fp.readinto(dst_mv[got:sz])
            if not n:
                raise IOError(f"Short read for {key}")
            got += n

    try:
        for slab_li in range(num_layers_total):
            is_mtp = (use_mtp and slab_li == mtp_slab_idx)
            pfx = "mtp_layers.0" if is_mtp else f"layers.{moe_layer_indices[slab_li]}"
            tl0 = time.perf_counter()
            for e in range(num_experts):
                row_mv = memoryview(layer_buf[e])
                _read_exact(f"{pfx}.experts.{e}.w1.weight", row_mv[w1_off : w1_off + w1_sz])
                _read_exact(f"{pfx}.experts.{e}.w1.weight_scale", row_mv[w1s_off : w1s_off + w1s_sz])
                _read_exact(f"{pfx}.experts.{e}.w2.weight", row_mv[w2_off : w2_off + w2_sz])
                _read_exact(f"{pfx}.experts.{e}.w2.weight_scale", row_mv[w2s_off : w2s_off + w2s_sz])

            # Write to target SSD(s) in parallel
            raw_layer = memoryview(layer_buf)
            if layout == "striped":
                num_d = len(out_files)
                shard_chunks = [layer_buf[d::num_d].tobytes() for d in range(num_d)]
                def _w_strip(d: int) -> None:
                    out_files[d].write(shard_chunks[d])
                with concurrent.futures.ThreadPoolExecutor(max_workers=num_d) as ex:
                    list(ex.map(_w_strip, range(num_d)))
            else:
                def _w_full(d: int) -> None:
                    out_files[d].write(raw_layer)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(out_files)) as ex:
                    list(ex.map(_w_full, range(len(out_files))))

            bytes_written_logical += num_experts * slot_stride
            dt = time.perf_counter() - tl0
            print(
                f"  [{slab_li + 1:2d}/{num_layers_total}] {pfx}: "
                f"{(num_experts * slot_stride) / (1024**3):.2f} GiB in {dt:.2f}s "
                f"({(num_experts * slot_stride) / (1024**2) / max(dt, 1e-6):.0f} MB/s)"
            )
    finally:
        for fp in shard_fps.values():
            fp.close()
        for f in out_files:
            f.flush()
            f.close()

    # Write manifests (and optionally mark read-only)
    base_manifest = {
        "version": SLAB_VERSION,
        "layout": layout,
        "data_file": SLAB_DATA,
        "num_shards": len(roots),
        "num_moe_layers": num_layers_total,
        "moe_layer_indices": moe_layer_indices,
        "include_mtp": use_mtp,
        "mtp_slab_layer_idx": mtp_slab_idx,
        "num_experts_per_layer": num_experts,
        "num_experts_total": total_experts,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "w1_offset": w1_off,
        "w1_bytes": w1_sz,
        "w1_scale_offset": w1s_off,
        "w1_scale_bytes": w1s_sz,
        "w2_offset": w2_off,
        "w2_bytes": w2_sz,
        "w2_scale_offset": w2s_off,
        "w2_scale_bytes": w2s_sz,
        "record_bytes": rec_bytes,
        "slot_stride_bytes": slot_stride,
    }
    for di, root in enumerate(roots):
        m = dict(base_manifest)
        m["shard_index"] = di
        mp = root / SLAB_MANIFEST
        if mp.exists():
            os.chmod(mp, stat.S_IREAD | stat.S_IWRITE)
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        if read_only:
            _set_readonly(root / SLAB_DATA)
            _set_readonly(mp)

    elapsed = time.perf_counter() - t0
    print(
        f"Done! Logical slab size: {bytes_written_logical / (1024**3):.3f} GiB "
        f"written to {len(roots)} drive(s) in {elapsed:.1f}s (read_only={read_only})."
    )

    if verify:
        verify_slabs(mpath, roots, base_manifest)
    return base_manifest


def verify_slabs(
    model_dir: Path,
    roots: list[Path],
    manifest: dict[str, Any],
    num_samples: int = 8,
) -> None:
    info, _ = _read_safetensors_headers(model_dir)
    layout = manifest["layout"]
    num_d = len(roots)
    stride = int(manifest["slot_stride_bytes"])
    n_exp = int(manifest["num_experts_per_layer"])
    moe_layers = manifest["moe_layer_indices"]
    rng = np.random.default_rng(42)
    sample_gids = rng.choice(manifest["num_experts_total"], size=min(num_samples, manifest["num_experts_total"]), replace=False)

    for gid in sample_gids:
        gid = int(gid)
        li = gid // n_exp
        e = gid % n_exp
        is_mtp = manifest["include_mtp"] and li == manifest["mtp_slab_layer_idx"]
        pfx = "mtp_layers.0" if is_mtp else f"layers.{moe_layers[li]}"
        parts = []
        for suffix in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
            s_name, off, sz, _, _ = info[f"{pfx}.experts.{e}.{suffix}"]
            with open(model_dir / s_name, "rb") as f:
                f.seek(off)
                parts.append(f.read(sz))
        expected = b"".join(parts)
        if layout == "striped":
            d = gid % num_d
            foff = (gid // num_d) * stride
            with open(roots[d] / SLAB_DATA, "rb") as f:
                f.seek(foff)
                got = f.read(len(expected))
            assert got == expected, f"Mismatch for gid={gid} on striped drive {d}"
        else:
            for d in range(num_d):
                with open(roots[d] / SLAB_DATA, "rb") as f:
                    f.seek(gid * stride)
                    got = f.read(len(expected))
                assert got == expected, f"Mismatch for gid={gid} on mirror drive {d}"
    print(f"Verified {len(sample_gids)} random experts across all {num_d} drive(s): 100% BIT-EXACT!")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Pack NemoChonk/ML5 MXFP4 routed experts into 4KB-aligned read-only SSD slabs."
    )
    p.add_argument("--model-dir", required=True, help="Path to NemoChonk safetensors dir")
    p.add_argument(
        "--out-dirs",
        required=True,
        help="Output SSD directories separated by ';' (e.g. 'E:\\ml5_experts;F:\\ml5_experts;G:\\ml5_experts')",
    )
    p.add_argument(
        "--layout",
        default="mirrored",
        choices=("mirrored", "striped", "single"),
        help="mirrored = full slab on all SSDs (best for heterogeneous 3-SSD latency & splitting)",
    )
    p.add_argument("--include-mtp", action="store_true", help="Also pack mtp_layers.0 experts")
    p.add_argument("--max-layers", type=int, default=None, help="Limit number of MoE layers (testing)")
    p.add_argument("--no-read-only", action="store_true", help="Do not set read-only file attribute")
    p.add_argument("--verify", action="store_true", help="Spot-check bit-exact match vs safetensors")
    args = p.parse_args()
    convert_ml5_experts_to_slabs(
        model_dir=args.model_dir,
        out_dirs=args.out_dirs,
        layout=args.layout,
        include_mtp=args.include_mtp,
        max_layers=args.max_layers,
        read_only=not args.no_read_only,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
