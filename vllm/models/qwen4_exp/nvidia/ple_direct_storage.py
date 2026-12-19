# SPDX-License-Identifier: Apache-2.0
"""Windows DirectStorage 1.4 + IoRing Multi-SSD Direct-to-GPU PLE Offload & Slab Converter.

Provides:
  1. `DirectStoragePLEBackend`: drop-in Windows multi-SSD direct I/O reader for
     `Qwen4ExpPLEDiskOffloadEmbedding`, supporting:
       - Single SSD 4KB-aligned packed slabs (`layout="single"`)
       - Dual / Multi-SSD Striped 4KB slabs (`layout="striped"`, `row_id % N`
         across independent NVMe queues for 2x+ aggregate random IOPS)
       - Dual / Multi-SSD Mirrored 4KB slabs (`layout="mirrored"`, automatic
         per-row hedged/raced reads during low-QD decode to kill NAND p99 tail
         latency + 50/50 load balancing during high-QD prefill for 2x IOPS)
       - Fixed-budget VirtualLock'd C++ 4-way CLOCK Hot-Row Cache in RAM
         (`VLLM_PLE_HOT_CACHE_MB`) serving Zipfian hot rows in ~0.1 us
       - Persistent C++ async worker thread (`start_async_slab_read` /
         `wait_async_slab_read`) to overlap SSD reads behind Layers 0-1 GPU compute
  2. `convert_ple_to_direct_slab`: packs `weight` (+ optional NVFP4 `weight_scale`)
     into 4KB-aligned single, striped, or mirrored multi-SSD slabs.

Environment variables:
  VLLM_PLE_IO_BACKEND          = auto | direct_gpu | dstorage_gpu | ioring_mt | dstorage_mem | ioring | overlapped
  VLLM_PLE_IO_THREADS_PER_DRIVE = <per-SSD IoRing worker threads for ioring_mt (default 8)>
  VLLM_PLE_DIRECT_SLAB_DIR     = <single dir or ';'-separated list of SSD slab dirs>
  VLLM_PLE_DIRECT_SLAB_DIRS = <alias for VLLM_PLE_DIRECT_SLAB_DIR>
  VLLM_PLE_HOT_CACHE_MB     = <MiB of VirtualLock'd RAM for C++ hot-row cache, e.g. 4096>
  VLLM_PLE_HEDGE_US         = <0 = immediate per-row race on mirrored SSDs, >0 = timed straggler hedge>
  VLLM_PLE_HEDGE_MAX_BATCH  = <max cold misses to hedge before switching to 50/50 load balance (default 64)>
  VLLM_PLE_ASYNC_PREFETCH   = <1 = overlap multi-SSD slab reads behind Layers 0-1 in eager/piecewise mode>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SECTOR_SIZE = 4096
SLAB_MANIFEST = "ple_slab.json"
SLAB_DATA = "ple_slab.bin"


def _import_native() -> Any:
    import vllm._ple_direct_C as ple_c
    return ple_c


def get_windows_mapped_file(ptr: int) -> tuple[str, int]:
    """Native Windows replacement for Linux `/proc/self/maps` pointer lookup."""
    ple_c = _import_native()
    return ple_c.get_mapped_file_info(int(ptr))


def align_up(value: int, alignment: int = SECTOR_SIZE) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def parse_slab_dirs(spec: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[Path]:
    if isinstance(spec, (str, os.PathLike)):
        raw = str(spec).strip()
        if not raw:
            return []
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        return [Path(p) for p in parts]
    return [Path(p) for p in spec if str(p).strip()]


class _CudaPtrView:
    """Zero-copy __cuda_array_interface__ view over a CUDA device or mapped pointer."""

    def __init__(self, gpu_ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(gpu_ptr), False),
            "version": 3,
        }


class DirectStoragePLEBackend:
    """Multi-SSD DirectStorage 1.4 / IoRing reader for PLE disk offload on Windows."""

    def __init__(
        self,
        *,
        cuda_device: int = 0,
        staging_bytes: int = 64 * 1024 * 1024,
        mode: str | None = None,
        hot_cache_mb: int | None = None,
        hedge_delay_us: int | None = None,
        hedge_max_batch: int | None = None,
        io_threads_per_drive: int | None = None,
    ) -> None:
        ple_c = _import_native()
        resolved_mode = (
            mode or os.environ.get("VLLM_PLE_IO_BACKEND", "auto")
        ).strip().lower()
        resolved_threads = (
            int(io_threads_per_drive)
            if io_threads_per_drive is not None
            else int(os.environ.get("VLLM_PLE_IO_THREADS_PER_DRIVE", "8") or "8")
        )
        self._reader = ple_c.DirectStorageReader(
            mode=resolved_mode,
            cuda_device=int(cuda_device),
            staging_bytes=int(staging_bytes),
            io_threads_per_drive=resolved_threads,
        )
        self._cuda_device = int(cuda_device)
        self._gpu_staging_u8: torch.Tensor | None = None
        gpu_ptr = int(getattr(self._reader, "gpu_direct_ptr", 0) or 0)
        stg_bytes = int(self._reader.staging_bytes)
        if gpu_ptr != 0 and stg_bytes > 0 and torch.cuda.is_available():
            self._gpu_staging_view = _CudaPtrView(gpu_ptr, stg_bytes)
            self._gpu_staging_u8 = torch.as_tensor(
                self._gpu_staging_view, device=f"cuda:{self._cuda_device}"
            )
        self._path_to_fid: dict[str, int] = {}
        self._slab_meta: dict[str, Any] | None = None
        self._slab_fids: list[int] = []
        self._slab_layout: str = "single"
        self._hot_cache_mb: int = (
            int(hot_cache_mb)
            if hot_cache_mb is not None
            else int(os.environ.get("VLLM_PLE_HOT_CACHE_MB", "0") or "0")
        )
        self._hedge_delay_us: int = (
            int(hedge_delay_us)
            if hedge_delay_us is not None
            else int(os.environ.get("VLLM_PLE_HEDGE_US", "0") or "0")
        )
        self._hedge_max_batch: int = (
            int(hedge_max_batch)
            if hedge_max_batch is not None
            else int(os.environ.get("VLLM_PLE_HEDGE_MAX_BATCH", "64") or "64")
        )
        self._slab_scratch: torch.Tensor | None = None
        logger.info(
            "Initialized Windows PLE Direct I/O backend=%s (device=cuda:%d, staging=%d MiB, gpu_direct=%s, true_vram=%s, hot_cache=%d MiB, hedge_us=%d)%s",
            self._reader.backend,
            cuda_device,
            staging_bytes // (1024 * 1024),
            self.has_gpu_direct,
            self.is_true_vram_staging,
            self._hot_cache_mb,
            self._hedge_delay_us,
            f" [{self._reader.init_notes}]" if self._reader.init_notes else "",
        )

    @property
    def backend(self) -> str:
        return self._reader.backend

    @property
    def has_gpu_direct(self) -> bool:
        return self._gpu_staging_u8 is not None

    @property
    def is_true_vram_staging(self) -> bool:
        return bool(getattr(self._reader, "is_true_vram_staging", False))

    @property
    def staging_bytes(self) -> int:
        return int(self._reader.staging_bytes)

    @property
    def has_slab(self) -> bool:
        return self._slab_meta is not None and len(self._slab_fids) > 0

    @property
    def slab_layout(self) -> str:
        return self._slab_layout

    @property
    def num_channels(self) -> int:
        return int(self._reader.num_channels)

    def get_stats(self) -> dict[str, int]:
        return dict(self._reader.get_stats())

    def clear_hot_cache(self) -> None:
        self._reader.clear_hot_cache()

    def configure_hot_cache(self, cache_mb: int, record_bytes: int | None = None) -> bool:
        self._hot_cache_mb = int(cache_mb)
        if record_bytes is None and self._slab_meta is not None:
            w_bytes = int(self._slab_meta["weight_bytes"])
            s_off = int(self._slab_meta.get("scale_offset_bytes", w_bytes))
            s_bytes = int(self._slab_meta.get("scale_bytes", 0))
            record_bytes = (s_off + s_bytes) if s_bytes > 0 else w_bytes
        if not record_bytes or cache_mb <= 0:
            self._reader.configure_hot_cache(0, 0)
            return False
        return bool(
            self._reader.configure_hot_cache(
                int(cache_mb) * 1024 * 1024, int(record_bytes)
            )
        )

    def close(self) -> None:
        self._gpu_staging_u8 = None
        if self._reader is not None:
            self._reader.close()
        self._path_to_fid.clear()
        self._slab_fids.clear()
        self._slab_meta = None
        self._slab_layout = "single"

    def open_file(
        self,
        path: str,
        mapped_elsewhere: bool = False,
        dedicated_queue: bool = False,
    ) -> int:
        norm = os.path.abspath(path)
        if not dedicated_queue:
            fid = self._path_to_fid.get(norm)
            if fid is not None:
                return fid
        fid = self._reader.open_file(norm, mapped_elsewhere, dedicated_queue)
        if not dedicated_queue:
            self._path_to_fid[norm] = fid
        return fid

    def attach_slab(
        self,
        slab_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        expected_rows: int,
        *,
        dedicated_queues: bool = False,
    ) -> bool:
        """Attach one or more 4KB-aligned PLE slab directories (single, striped, or mirrored)."""
        roots = parse_slab_dirs(slab_dirs)
        if not roots:
            return False

        metas: list[dict[str, Any]] = []
        data_paths: list[Path] = []
        for idx, root in enumerate(roots):
            manifest_path = root / SLAB_MANIFEST
            if not manifest_path.is_file():
                logger.warning("Ignoring PLE slab dir %s: missing %s", root, SLAB_MANIFEST)
                return False
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(meta.get("num_rows", -1)) != int(expected_rows):
                logger.warning(
                    "Ignoring PLE slab at %s: num_rows=%s != expected %d",
                    root,
                    meta.get("num_rows"),
                    expected_rows,
                )
                return False
            data_file = meta.get("data_file", SLAB_DATA)
            data_path = root / data_file
            if not data_path.is_file():
                logger.warning("Ignoring PLE slab dir %s: missing %s", root, data_path)
                return False
            metas.append(meta)
            data_paths.append(data_path)

        base_meta = metas[0]
        layout = str(base_meta.get("layout", "single")).lower()
        if layout == "striped":
            num_shards = int(base_meta.get("num_shards", len(roots)))
            if len(roots) != num_shards:
                logger.warning(
                    "Striped PLE slab requires %d dirs, got %d",
                    num_shards,
                    len(roots),
                )
                return False
            # Sort by shard_index so slab_fids[i] always matches row_id % N == i
            indexed = sorted(
                zip(metas, data_paths),
                key=lambda pair: int(pair[0].get("shard_index", 0)),
            )
            metas = [p[0] for p in indexed]
            data_paths = [p[1] for p in indexed]
            for expected_idx, m in enumerate(metas):
                if int(m.get("shard_index", -1)) != expected_idx:
                    logger.warning(
                        "Striped PLE slab shard index mismatch: expected %d got %s",
                        expected_idx,
                        m.get("shard_index"),
                    )
                    return False
        elif len(roots) >= 2:
            # Multiple full slabs -> treat as mirrored for hedged decode + 2x prefill IOPS
            layout = "mirrored"
        else:
            layout = "single"

        fids = [
            self.open_file(str(dp), dedicated_queue=dedicated_queues)
            for dp in data_paths
        ]
        self._slab_fids = fids
        self._slab_meta = base_meta
        self._slab_layout = layout

        # Configure pinned C++ hot-row cache if requested
        w_bytes = int(base_meta["weight_bytes"])
        s_off = int(base_meta.get("scale_offset_bytes", w_bytes))
        s_bytes = int(base_meta.get("scale_bytes", 0))
        rec_bytes = (s_off + s_bytes) if s_bytes > 0 else w_bytes
        if self._hot_cache_mb > 0:
            self.configure_hot_cache(self._hot_cache_mb, rec_bytes)

        logger.info(
            "Attached DirectStorage PLE slab(s): layout=%s drives=%d channels=%d rows=%d stride=%d B packed_scale=%s hot_cache=%d MiB",
            layout,
            len(fids),
            self.num_channels,
            base_meta["num_rows"],
            base_meta["slot_stride_bytes"],
            bool(s_bytes),
            self._hot_cache_mb,
        )
        return True

    def _slab_record_spec(self) -> tuple[int, int, int, int, int]:
        assert self._slab_meta is not None and len(self._slab_fids) > 0
        stride = int(self._slab_meta["slot_stride_bytes"])
        w_bytes = int(self._slab_meta["weight_bytes"])
        s_off = int(self._slab_meta.get("scale_offset_bytes", w_bytes))
        s_bytes = int(self._slab_meta.get("scale_bytes", 0))
        rec_bytes = (s_off + s_bytes) if s_bytes > 0 else w_bytes
        return stride, w_bytes, s_off, s_bytes, rec_bytes

    def read_shard_rows(
        self,
        file_ids: np.ndarray,
        file_offsets: np.ndarray,
        row_bytes: int,
        dst_host_u8: torch.Tensor,
    ) -> None:
        """Read `N` rows from shard files into contiguous `dst_host_u8` ([N, row_bytes])."""
        n = int(file_ids.shape[0])
        if n == 0:
            return
        fids = np.ascontiguousarray(file_ids, dtype=np.int64)
        offs = np.ascontiguousarray(file_offsets, dtype=np.int64)
        szs = np.full(n, int(row_bytes), dtype=np.int64)
        doffs = np.arange(n, dtype=np.int64) * int(row_bytes)
        self._reader.read_batch(
            fids,
            offs,
            szs,
            doffs,
            dst_gpu_ptr=0,
            dst_host_ptr=int(dst_host_u8.data_ptr()),
            cuda_stream=0,
        )

    def read_slab_rows_to_planes(
        self,
        row_ids: np.ndarray,
        weight_dst_u8: torch.Tensor,
        scale_dst_u8: torch.Tensor | None,
        *,
        hedge_delay_us: int | None = None,
    ) -> None:
        """Single-I/O-per-row multi-SSD gather from 4KB-aligned PLE slab(s) into weight (+ scale) buffers."""
        stride, w_bytes, s_off, s_bytes, rec_bytes = self._slab_record_spec()
        n = int(row_ids.shape[0])
        if n == 0:
            return
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        h_us = self._hedge_delay_us if hedge_delay_us is None else int(hedge_delay_us)

        if s_bytes == 0 or scale_dst_u8 is None:
            self._reader.read_slab_rows(
                rids,
                self._slab_fids,
                self._slab_layout,
                stride,
                w_bytes,
                dst_gpu_ptr=0,
                dst_host_ptr=int(weight_dst_u8.data_ptr()),
                cuda_stream=0,
                hedge_delay_us=h_us,
                hedge_max_batch=self._hedge_max_batch,
            )
            return

        if self._slab_scratch is None or self._slab_scratch.numel() < n * rec_bytes:
            self._slab_scratch = torch.empty(
                (max(n, 64), rec_bytes), dtype=torch.uint8, pin_memory=True
            )
        scratch = self._slab_scratch[:n]
        self._reader.read_slab_rows(
            rids,
            self._slab_fids,
            self._slab_layout,
            stride,
            rec_bytes,
            dst_gpu_ptr=0,
            dst_host_ptr=int(scratch.data_ptr()),
            cuda_stream=0,
            hedge_delay_us=h_us,
            hedge_max_batch=self._hedge_max_batch,
        )
        weight_dst_u8[:n].copy_(scratch[:, :w_bytes])
        scale_dst_u8[:n].copy_(scratch[:, s_off : s_off + s_bytes])

    def read_shard_rows_zerocopy(
        self,
        file_ids: np.ndarray,
        file_offsets: np.ndarray,
        row_bytes: int,
        cuda_stream: int = 0,
    ) -> torch.Tensor:
        """Read `N` raw safetensors shard rows directly into the zero-copy GPU-addressable
        staging buffer (`dstorage_gpu` D3D12 VRAM or `ioring_mt` PCIe-mapped pinned buffer),
        returning a GPU tensor view `[N, row_bytes]` with zero CPU plane copy.
        """
        assert self._gpu_staging_u8 is not None
        n = int(file_ids.shape[0])
        if n == 0:
            return self._gpu_staging_u8[:0].view(0, row_bytes)
        need_bytes = n * int(row_bytes)
        if need_bytes > self.staging_bytes:
            raise ValueError(
                f"Zero-copy shard batch ({need_bytes} B) exceeds staging_bytes ({self.staging_bytes} B)"
            )
        fids = np.ascontiguousarray(file_ids, dtype=np.int64)
        offs = np.ascontiguousarray(file_offsets, dtype=np.int64)
        szs = np.full(n, int(row_bytes), dtype=np.int64)
        doffs = np.arange(n, dtype=np.int64) * int(row_bytes)
        self._reader.read_batch(
            fids,
            offs,
            szs,
            doffs,
            dst_gpu_ptr=0,
            dst_host_ptr=0,
            cuda_stream=int(cuda_stream),
        )
        return self._gpu_staging_u8[:need_bytes].view(n, int(row_bytes))

    def read_slab_rows_zerocopy(
        self,
        row_ids: np.ndarray,
        cuda_stream: int = 0,
        *,
        hedge_delay_us: int | None = None,
    ) -> tuple[torch.Tensor, int, int, int]:
        """Zero-bounce, zero-copy NVMe -> GPU-addressable slab gather.

        - On WDDM `dstorage_gpu`: NVMe -> D3D12 shared DEFAULT-heap VRAM -> CUDA semaphore
          wait (zero CPU wait, zero CPU copy, zero D2D copy!).
        - On MCDM `ioring_mt` / `dstorage_mem`: pre-registered 4KB-aligned NVMe DMA straight
          into `cudaHostAllocMapped` GPU-addressable memory (`aligned_direct=True`, zero bounce
          buffer, zero CPU memcpy, zero `cudaMemcpyAsync`!).

        Returns `(gpu_slab_u8[N, slot_stride], weight_bytes, scale_offset_bytes, scale_bytes)`.
        """
        assert self._gpu_staging_u8 is not None
        stride, w_bytes, s_off, s_bytes, rec_bytes = self._slab_record_spec()
        n = int(row_ids.shape[0])
        if n == 0:
            return self._gpu_staging_u8[:0].view(0, stride), w_bytes, s_off, s_bytes
        need_bytes = n * stride
        if need_bytes > self.staging_bytes:
            # Overflow fallback: allocate transient GPU buffer with packed rec_bytes
            dst_gpu = torch.empty(
                (n, rec_bytes), dtype=torch.uint8, device=f"cuda:{self._cuda_device}"
            )
            self.read_slab_rows_direct_to_gpu(
                row_ids, dst_gpu, cuda_stream=cuda_stream, hedge_delay_us=hedge_delay_us
            )
            return dst_gpu, w_bytes, s_off, s_bytes
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        h_us = self._hedge_delay_us if hedge_delay_us is None else int(hedge_delay_us)
        self._reader.read_slab_rows(
            rids,
            self._slab_fids,
            self._slab_layout,
            stride,
            rec_bytes,
            dst_gpu_ptr=0,
            dst_host_ptr=0,
            cuda_stream=int(cuda_stream),
            hedge_delay_us=h_us,
            hedge_max_batch=self._hedge_max_batch,
            dst_stride=stride,
        )
        return self._gpu_staging_u8[:need_bytes].view(n, stride), w_bytes, s_off, s_bytes

    def start_async_slab_read_zerocopy(
        self,
        row_ids: np.ndarray,
        cuda_stream: int = 0,
        *,
        hedge_delay_us: int | None = None,
    ) -> tuple[torch.Tensor, int, int, int]:
        """Launch zero-bounce, zero-copy multi-SSD read straight into GPU-addressable
        staging memory on the persistent C++ worker thread to overlap behind Layers 0-1.
        """
        assert self._gpu_staging_u8 is not None
        stride, w_bytes, s_off, s_bytes, rec_bytes = self._slab_record_spec()
        n = int(row_ids.shape[0])
        if n == 0:
            return self._gpu_staging_u8[:0].view(0, stride), w_bytes, s_off, s_bytes
        need_bytes = n * stride
        if need_bytes > self.staging_bytes:
            raise ValueError(
                f"Async zero-copy slab batch ({need_bytes} B) exceeds staging_bytes ({self.staging_bytes} B)"
            )
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        h_us = self._hedge_delay_us if hedge_delay_us is None else int(hedge_delay_us)
        self._reader.start_slab_read_async(
            rids,
            self._slab_fids,
            self._slab_layout,
            stride,
            rec_bytes,
            dst_gpu_ptr=0,
            dst_host_ptr=0,
            cuda_stream=int(cuda_stream),
            hedge_delay_us=h_us,
            hedge_max_batch=self._hedge_max_batch,
            dst_stride=stride,
        )
        return self._gpu_staging_u8[:need_bytes].view(n, stride), w_bytes, s_off, s_bytes

    def read_slab_rows_direct_to_gpu(
        self,
        row_ids: np.ndarray,
        dst_gpu_u8: torch.Tensor,
        cuda_stream: int = 0,
        *,
        hedge_delay_us: int | None = None,
    ) -> tuple[int, int, int]:
        """Multi-SSD DirectStorage/IoRing single-hop read of packed 4KB slab records
        directly into a contiguous GPU byte buffer [N, rec_bytes].
        Returns (weight_bytes, scale_offset_bytes, scale_bytes).
        """
        stride, w_bytes, s_off, s_bytes, rec_bytes = self._slab_record_spec()
        n = int(row_ids.shape[0])
        if n == 0:
            return w_bytes, s_off, s_bytes
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        h_us = self._hedge_delay_us if hedge_delay_us is None else int(hedge_delay_us)
        self._reader.read_slab_rows(
            rids,
            self._slab_fids,
            self._slab_layout,
            stride,
            rec_bytes,
            dst_gpu_ptr=int(dst_gpu_u8.data_ptr()),
            dst_host_ptr=0,
            cuda_stream=int(cuda_stream),
            hedge_delay_us=h_us,
            hedge_max_batch=self._hedge_max_batch,
        )
        return w_bytes, s_off, s_bytes

    def start_async_slab_read(
        self,
        row_ids: np.ndarray,
        *,
        dst_gpu_u8: torch.Tensor | None = None,
        dst_host_u8: torch.Tensor | None = None,
        cuda_stream: int = 0,
        hedge_delay_us: int | None = None,
    ) -> tuple[int, int, int]:
        """Kick off a non-blocking multi-SSD slab read on the persistent C++ worker thread
        so NVMe reads overlap behind Layers 0-1 GPU compute.
        """
        stride, w_bytes, s_off, s_bytes, rec_bytes = self._slab_record_spec()
        n = int(row_ids.shape[0])
        if n == 0:
            return w_bytes, s_off, s_bytes
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        h_us = self._hedge_delay_us if hedge_delay_us is None else int(hedge_delay_us)
        self._reader.start_slab_read_async(
            rids,
            self._slab_fids,
            self._slab_layout,
            stride,
            rec_bytes,
            dst_gpu_ptr=int(dst_gpu_u8.data_ptr()) if dst_gpu_u8 is not None else 0,
            dst_host_ptr=int(dst_host_u8.data_ptr()) if dst_host_u8 is not None else 0,
            cuda_stream=int(cuda_stream),
            hedge_delay_us=h_us,
            hedge_max_batch=self._hedge_max_batch,
        )
        return w_bytes, s_off, s_bytes

    def wait_async_slab_read(self) -> None:
        """Join the in-flight background multi-SSD slab read."""
        self._reader.wait_slab_read_async()


def lock_host_tensor_windows(tensor: torch.Tensor) -> bool:
    """Lock a CPU tensor's physical pages in RAM via Windows working-set bump
    + VirtualLock (prevents Windows Memory Manager from paging out pinned PLE
    tables or KV offload buffers under pressure).
    """
    if sys.platform != "win32" or tensor.is_cuda:
        return False
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= 0:
        return False
    try:
        ple_c = _import_native()
    except Exception:
        return False
    return bool(ple_c.lock_host_memory(int(tensor.data_ptr()), int(nbytes)))


def convert_ple_to_direct_slab(
    *,
    weight_bin: str | os.PathLike[str],
    out_dir: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    num_rows: int,
    weight_row_bytes: int,
    scale_bin: str | os.PathLike[str] | None = None,
    scale_row_bytes: int = 0,
    sector_align: bool = True,
    layout: str = "auto",
) -> list[Path]:
    """Convert raw contiguous PLE `weight.bin` (+ optional `weight_scale.bin`)
    into 4KB-aligned direct-read slab(s) across one or more SSD directories.

    Layouts:
      - `single`:   1 directory -> `ple_slab.bin` + `ple_slab.json`
      - `striped`:  N directories -> `ple_slab_shard{i}.bin` containing rows
                    where `row_id % N == i` (2x aggregate IOPS, 1/N capacity per SSD)
      - `mirrored`: N directories -> full `ple_slab.bin` copy on every SSD
                    (per-row hedged decode tail-latency killer + 2x prefill IOPS)
      - `auto`:     `striped` if >=2 directories provided, else `single`.
    """
    out_roots = parse_slab_dirs(out_dir)
    if not out_roots:
        raise ValueError("out_dir must specify at least one directory")
    resolved_layout = layout.strip().lower()
    if resolved_layout == "auto":
        resolved_layout = "striped" if len(out_roots) >= 2 else "single"
    if resolved_layout not in ("single", "striped", "mirrored"):
        raise ValueError(f"Unsupported layout: {layout}")
    if resolved_layout == "single" and len(out_roots) != 1:
        raise ValueError("layout='single' requires exactly 1 out_dir")

    for r in out_roots:
        r.mkdir(parents=True, exist_ok=True)

    scale_off = (
        align_up(weight_row_bytes, 64) if scale_row_bytes > 0 else weight_row_bytes
    )
    raw_rec = scale_off + scale_row_bytes
    slot_stride = (
        align_up(raw_rec, SECTOR_SIZE) if sector_align else align_up(raw_rec, 64)
    )

    w_mm = np.memmap(
        weight_bin, dtype=np.uint8, mode="r", shape=(num_rows, weight_row_bytes)
    )
    s_mm = (
        np.memmap(
            scale_bin, dtype=np.uint8, mode="r", shape=(num_rows, scale_row_bytes)
        )
        if (scale_bin and scale_row_bytes > 0)
        else None
    )

    n_dirs = len(out_roots)
    chunk_rows = max(n_dirs, ((64 * 1024 * 1024) // slot_stride // n_dirs) * n_dirs)
    buf = np.zeros((chunk_rows, slot_stride), dtype=np.uint8)

    if resolved_layout == "striped":
        files = [
            open(out_roots[d] / f"ple_slab_shard{d}.bin", "wb")
            for d in range(n_dirs)
        ]
        try:
            for start in range(0, num_rows, chunk_rows):
                end = min(start + chunk_rows, num_rows)
                cnt = end - start
                view = buf[:cnt]
                view.fill(0)
                view[:, :weight_row_bytes] = w_mm[start:end]
                if s_mm is not None:
                    view[:, scale_off : scale_off + scale_row_bytes] = s_mm[start:end]
                for d in range(n_dirs):
                    # First index in [start, end) with row_id % n_dirs == d
                    rem = (d - (start % n_dirs)) % n_dirs
                    shard_slice = view[rem::n_dirs]
                    if shard_slice.shape[0] > 0:
                        files[d].write(np.ascontiguousarray(shard_slice).tobytes())
        finally:
            for f in files:
                f.close()

        manifests: list[Path] = []
        for d, root in enumerate(out_roots):
            local_rows = (num_rows - d + n_dirs - 1) // n_dirs if num_rows > d else 0
            manifest = {
                "format": "vllm-win-ple-direct-slab/2",
                "layout": "striped",
                "num_shards": int(n_dirs),
                "shard_index": int(d),
                "data_file": f"ple_slab_shard{d}.bin",
                "local_rows": int(local_rows),
                "num_rows": int(num_rows),
                "weight_bytes": int(weight_row_bytes),
                "scale_offset_bytes": int(scale_off),
                "scale_bytes": int(scale_row_bytes),
                "slot_stride_bytes": int(slot_stride),
                "sector_aligned": bool(sector_align),
            }
            mp = root / SLAB_MANIFEST
            mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            manifests.append(mp)
        return manifests

    # "single" or "mirrored": write identical full slab to every output dir
    files = [open(root / SLAB_DATA, "wb") for root in out_roots]
    try:
        for start in range(0, num_rows, chunk_rows):
            end = min(start + chunk_rows, num_rows)
            cnt = end - start
            view = buf[:cnt]
            view.fill(0)
            view[:, :weight_row_bytes] = w_mm[start:end]
            if s_mm is not None:
                view[:, scale_off : scale_off + scale_row_bytes] = s_mm[start:end]
            raw_bytes = view.tobytes()
            for f in files:
                f.write(raw_bytes)
    finally:
        for f in files:
            f.close()

    manifests = []
    for root in out_roots:
        manifest = {
            "format": "vllm-win-ple-direct-slab/2",
            "layout": resolved_layout,
            "num_shards": 1,
            "shard_index": 0,
            "data_file": SLAB_DATA,
            "num_rows": int(num_rows),
            "weight_bytes": int(weight_row_bytes),
            "scale_offset_bytes": int(scale_off),
            "scale_bytes": int(scale_row_bytes),
            "slot_stride_bytes": int(slot_stride),
            "sector_aligned": bool(sector_align),
        }
        mp = root / SLAB_MANIFEST
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifests.append(mp)
    return manifests


def _cli() -> None:
    p = argparse.ArgumentParser(
        description="Convert PLE weight.bin (+ weight_scale.bin) to 4KB-aligned single/striped/mirrored DirectStorage slab(s)."
    )
    p.add_argument("--weight-bin", required=True)
    p.add_argument("--scale-bin", default=None)
    p.add_argument("--num-rows", type=int, required=True)
    p.add_argument("--weight-row-bytes", type=int, required=True)
    p.add_argument("--scale-row-bytes", type=int, default=0)
    p.add_argument(
        "--out-dir",
        required=True,
        help="Single output dir or ';'-separated list of SSD dirs (e.g. 'C:\\ple_ssd0;D:\\ple_ssd1')",
    )
    p.add_argument(
        "--layout",
        default="auto",
        choices=["auto", "single", "striped", "mirrored"],
        help="Multi-SSD layout: 'striped' (2x IOPS, 1/N space), 'mirrored' (hedged decode p99 + 2x prefill IOPS), or 'single'.",
    )
    p.add_argument("--no-sector-align", action="store_true")
    args = p.parse_args()
    mps = convert_ple_to_direct_slab(
        weight_bin=args.weight_bin,
        scale_bin=args.scale_bin,
        num_rows=args.num_rows,
        weight_row_bytes=args.weight_row_bytes,
        scale_row_bytes=args.scale_row_bytes,
        out_dir=args.out_dir,
        sector_align=not args.no_sector_align,
        layout=args.layout,
    )
    for mp in mps:
        print(f"Wrote DirectStorage PLE slab manifest: {mp}")


if __name__ == "__main__":
    _cli()
