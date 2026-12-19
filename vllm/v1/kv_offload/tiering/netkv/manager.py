# SPDX-License-Identifier: Apache-2.0
"""NetworkKVTierManager: zero-copy 100GbE TCP secondary KV tier for TrueNAS / remote RAM+NVMe.

Uses the native GIL-releasing C++ Winsock2/POSIX extension ``vllm._net_kv_C``
to stream KV cache chunks directly between vLLM's primary CPU memoryview and
a remote ``truenas-kv-server`` (protocol NKV1) over persistent 16 MiB-buffered
TCP_NODELAY connections across parallel read/write worker threads.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    RequestOffloadingContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
from vllm.v1.kv_offload.tiering.kv_codec import (
    CODEC_RAW,
    detect_sensitive_group_ids,
    resolve_cold_codec_id,
    select_chunk_codec,
)

try:
    import vllm._net_kv_C as _net_kv_C

    _HAS_NET_KV_C = True
except ImportError:
    _net_kv_C = None  # type: ignore[assignment]
    _HAS_NET_KV_C = False

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)


def _encode_offload_key(ns_prefix: bytes, key: OffloadKey) -> bytes:
    """Serialize an OffloadKey into a compact binary key namespaced by model/layout."""
    raw = getattr(key, "key", None)
    if raw is None:
        raw = getattr(key, "block_hash", key)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
    else:
        raw_bytes = str(raw).encode("utf-8")
    group_id = getattr(key, "group_id", 0)
    return ns_prefix + f":g{group_id}:".encode("ascii") + raw_bytes


class NetKVAsyncLookupManager(AsyncLookupManager):
    """Async lookup manager batching EXISTS_BATCH RPCs to truenas-kv-server."""

    def __init__(self, tier: "NetworkKVTierManager", tier_type: str) -> None:
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        if not keys:
            return []
        encoded = [self._tier.encode_key(k) for k in keys]
        assert _net_kv_C is not None, "vllm._net_kv_C extension is required for netkv tier"
        return _net_kv_C.batch_lookup(
            self._tier.host, self._tier.port, encoded, self._tier.timeout_ms
        )


class NetworkKVTierManager(SecondaryTierManager):
    """100GbE direct-TCP secondary KV cache tier (TrueNAS RAM + NVMe spill)."""

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        host: str = "192.168.0.185",
        port: int = 19100,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        timeout_ms: int = 15000,
        namespace: str | None = None,
        codec: str = "adaptive_fp8_nvfp4",
        cold_precision: str = "nvfp4",
        sensitive_prefix_tokens: int = 1024,
        enable_kv_events: bool = False,
        locality: str | None = "remote",
        backpressure_detector: BackpressureDetector | None = None,
    ) -> None:
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, backpressure_detector
        )
        if not _HAS_NET_KV_C:
            raise RuntimeError(
                "vllm._net_kv_C native extension is not available; rebuild vLLM with _net_kv_C."
            )
        self.host = str(host)
        self.port = int(port)
        self.timeout_ms = int(timeout_ms)
        self.locality = Locality(locality) if locality is not None else Locality.REMOTE

        self.codec = str(codec)
        self.cold_precision = str(cold_precision)
        self.sensitive_prefix_tokens = int(sensitive_prefix_tokens)
        self._sensitive_group_ids = detect_sensitive_group_ids(offloading_spec)
        model_kv_dtype = getattr(
            getattr(offloading_spec, "config", None), "model", None
        )
        dtype_str = getattr(model_kv_dtype, "dtype", "") if model_kv_dtype else ""
        self._cold_codec_id = resolve_cold_codec_id(
            dtype_str, self.codec, self.cold_precision
        )
        self._use_codec = self.codec.lower() not in ("raw", "none", "off")

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []

        self._store_jobs: dict[JobId, TransferJob] = {}
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}
        self._job_block_counts: dict[JobId, int] = {}
        self._load_progress: dict[JobId, int] = {}

        assert primary_kv_view.strides is not None
        self._block_size: int = primary_kv_view.strides[0]
        self._flat_view: memoryview = primary_kv_view.cast("B")

        if namespace is None:
            mapper = FileMapper.from_offloading_spec(
                root_dir=".",
                offloading_spec=offloading_spec,
                blocks_per_file=offloading_spec.blocks_per_chunk,
                parallel_agnostic=True,
            )
            cfg_json = json.dumps(mapper.get_run_config(), sort_keys=True).encode("utf-8")
            ns_hash = hashlib.sha256(cfg_json).hexdigest()[:16]
            self._ns_prefix = f"v1:{ns_hash}:{self._block_size}".encode("ascii")
        else:
            self._ns_prefix = f"v1:{namespace}:{self._block_size}".encode("ascii")

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_netkv",
        )
        self._lookup_manager = NetKVAsyncLookupManager(tier=self, tier_type=self.tier_type)

        logger.info(
            "Initialized NetworkKVTierManager -> %s:%d (block_size=%d B, "
            "read_threads=%d, write_threads=%d, codec=%s, cold_codec_id=%d, "
            "sensitive_prefix_tokens=%d, sensitive_groups=%s, ns=%s)",
            self.host,
            self.port,
            self._block_size,
            n_read_threads,
            n_write_threads,
            self.codec,
            self._cold_codec_id,
            self.sensitive_prefix_tokens,
            sorted(self._sensitive_group_ids),
            self._ns_prefix.decode("ascii"),
        )

    def encode_key(self, key: OffloadKey) -> bytes:
        return _encode_offload_key(self._ns_prefix, key)

    def _slice_buffers(self, chunk_ids: Iterable[int]) -> list[memoryview]:
        bs = self._block_size
        fv = self._flat_view
        return [fv[int(cid) * bs : (int(cid) + 1) * bs] for cid in chunk_ids]

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        self._store_jobs[job_metadata.job_id] = job_metadata
        encoded = [self.encode_key(k) for k in keys]
        bufs = self._slice_buffers(job_metadata.chunk_ids)
        assert _net_kv_C is not None
        if self._use_codec:
            codecs = [
                select_chunk_codec(
                    k,
                    job_metadata.req_context,
                    cold_codec_id=self._cold_codec_id,
                    sensitive_prefix_tokens=self.sensitive_prefix_tokens,
                    sensitive_group_ids=self._sensitive_group_ids,
                )
                for k in keys
            ]
            task = functools.partial(
                _net_kv_C.batch_store_encoded,
                self.host,
                self.port,
                encoded,
                bufs,
                codecs,
                self.timeout_ms,
            )
        else:
            task = functools.partial(
                _net_kv_C.batch_store,
                self.host,
                self.port,
                encoded,
                bufs,
                self.timeout_ms,
            )
        self._job_block_counts[job_metadata.job_id] = len(keys)
        self._pool.enqueue_store(job_metadata.job_id, 1, [task])

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._load_job_keys[job_id] = keys
        self._job_block_counts[job_id] = len(keys)
        encoded = [self.encode_key(k) for k in keys]
        bufs = self._slice_buffers(job_metadata.chunk_ids)
        use_codec = self._use_codec

        def load_task() -> None:
            assert _net_kv_C is not None
            try:
                if use_codec:
                    _net_kv_C.batch_load_decoded(
                        self.host, self.port, encoded, bufs, self.timeout_ms
                    )
                else:
                    _net_kv_C.batch_load(
                        self.host, self.port, encoded, bufs, self.timeout_ms
                    )
            except OSError as exc:
                self._load_progress[job_id] = getattr(exc, "num_succeeded", 0)
                raise

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = []
        for job_id, success, transfer_time in self._pool.get_finished():
            block_count = self._job_block_counts.pop(job_id, 0)
            transfer_bytes = block_count * self._block_size if block_count else None
            job = self._store_jobs.pop(job_id, None)
            if job is not None and success:
                self._lookup_manager.mark_present(job.keys)
                if self.events is not None and job.keys:
                    self.events.append(
                        OffloadingEvent(
                            keys=list(job.keys),
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_context=job.req_context,
                        )
                    )
            load_keys = self._load_job_keys.pop(job_id, None)
            num_succeeded = self._load_progress.pop(job_id, 0)
            if load_keys is not None and not success:
                successful = load_keys[:num_succeeded]
                failed = load_keys[num_succeeded:]
                self._lookup_manager.mark_miss(failed)
                results.append(
                    JobResult(
                        job_id=job_id,
                        success=False,
                        successful_keys=tuple(successful) if successful else None,
                        transfer_time=transfer_time,
                        transfer_bytes=transfer_bytes,
                    )
                )
                continue
            results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                    transfer_bytes=transfer_bytes,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        self._lookup_manager.shutdown()
        self._pool.shutdown(wait=True)
