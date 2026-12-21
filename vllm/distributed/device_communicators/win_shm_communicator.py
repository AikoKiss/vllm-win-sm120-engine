# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Windows zero-NCCL / zero-P2P shared pinned-host-memory GPU communicator.

Adapted from Strata's sFNX host-memory exchange and ncx_peer.cu system-scope
acquire/release ping-pong signaling. Works across arbitrary mixed NVIDIA GPUs
(e.g., RTX PRO 6000 + RTX 5080, RTX 4090 + RTX 3090) without NCCL, NVLink,
or PCIe P2P support, and supports CUDA-graph capture & replay.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)


class WinShmCommunicator:
    """Zero-NCCL / zero-P2P Windows GPU collective communicator over pinned shm."""

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        unique_name: str = "win_shm",
        slot_bytes: int | None = None,
        timeout_ms: int | None = None,
    ) -> None:
        self.disabled = True
        self.handle: int | None = None
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size <= 1:
            return
        if not hasattr(torch.ops._C, "win_shm_open"):
            logger.warning_once(
                "WinShmCommunicator disabled: _C.win_shm_open op not built."
            )
            return

        if isinstance(device, int):
            self.device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        if slot_bytes is None:
            slot_mb = int(os.getenv("VLLM_WIN_SHM_SLOT_MB", "8"))
            slot_bytes = max(1, slot_mb) * 1024 * 1024
        if timeout_ms is None:
            timeout_ms = int(os.getenv("VLLM_WIN_SHM_TIMEOUT_MS", "30000"))

        self.slot_bytes = int(slot_bytes)
        self.timeout_ms = int(timeout_ms)
        self.p2p_capable = False
        self._try_p2p = os.getenv("VLLM_WIN_SHM_TRY_P2P", "0") == "1"
        if self._try_p2p and self.world_size == 2:
            peer_idx = 1 - self.rank
            try:
                if (
                    self.device.type == "cuda"
                    and torch.cuda.device_count() > peer_idx
                    and torch.cuda.can_device_access_peer(
                        self.device.index or 0, peer_idx
                    )
                ):
                    self.p2p_capable = True
            except Exception:
                self.p2p_capable = False

        # Coordinate a unique shared-memory mapping name across all ranks via
        # the CPU (gloo) group once at initialization.
        obj_list: list[Any] = [None]
        if self.rank == 0:
            safe_tag = "".join(
                c if c.isalnum() or c == "_" else "_" for c in unique_name
            )[:24]
            obj_list[0] = f"{safe_tag}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        dist.broadcast_object_list(obj_list, src=0, group=group)
        self.shm_name = str(obj_list[0])

        with torch.cuda.device(self.device):
            self.handle = int(
                torch.ops._C.win_shm_open(
                    self.shm_name,
                    self.rank,
                    self.world_size,
                    self.slot_bytes,
                    self.timeout_ms,
                )
            )
        # Ensure every rank opened and zero-initialized before first collective.
        dist.barrier(group=group)
        self.disabled = False
        logger.info(
            "WinShmCommunicator active (%s): rank=%d/%d device=%s slot=%.1f MiB",
            self.shm_name,
            self.rank,
            self.world_size,
            self.device,
            self.slot_bytes / (1024.0 * 1024.0),
        )

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.disabled or self.world_size <= 1:
            return tensor
        assert self.handle is not None
        if tensor.is_contiguous():
            torch.ops._C.win_shm_allreduce(self.handle, tensor)
            return tensor
        buf = tensor.contiguous()
        torch.ops._C.win_shm_allreduce(self.handle, buf)
        tensor.copy_(buf)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.disabled or self.world_size <= 1:
            return tensor
        assert self.handle is not None
        if tensor.is_contiguous():
            torch.ops._C.win_shm_broadcast(self.handle, tensor, int(src))
            return tensor
        buf = tensor.contiguous()
        torch.ops._C.win_shm_broadcast(self.handle, buf, int(src))
        if self.rank != src:
            tensor.copy_(buf)
        return tensor

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        if self.disabled or self.world_size <= 1:
            output_tensor.copy_(input_tensor)
            return output_tensor
        assert self.handle is not None
        inp = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        if output_tensor.is_contiguous():
            torch.ops._C.win_shm_allgather(self.handle, output_tensor, inp)
            return output_tensor
        buf = torch.empty_like(output_tensor, memory_format=torch.contiguous_format)
        torch.ops._C.win_shm_allgather(self.handle, buf, inp)
        output_tensor.copy_(buf)
        return output_tensor

    def all_gatherv(
        self,
        input_: torch.Tensor,
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> torch.Tensor:
        if sizes is not None and any(s != sizes[0] for s in sizes):
            max_sz = max(sizes)
            pad_shape = list(input_.shape)
            pad_shape[dim] = max_sz
            padded_in = torch.zeros(pad_shape, dtype=input_.dtype, device=input_.device)
            idx = [slice(None)] * input_.ndim
            idx[dim] = slice(0, input_.shape[dim])
            padded_in[tuple(idx)] = input_
            out_shape = list(pad_shape)
            out_shape[0] = pad_shape[0] * self.world_size
            gathered = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
            self.all_gather(gathered, padded_in)
            chunks = []
            for r, s in enumerate(sizes):
                c = gathered.chunk(self.world_size, dim=0)[r]
                sl = [slice(None)] * c.ndim
                sl[dim] = slice(0, s)
                chunks.append(c[tuple(sl)])
            return torch.cat(chunks, dim=dim)
        if dim == 0:
            out = torch.empty(
                (input_.shape[0] * self.world_size, *input_.shape[1:]),
                dtype=input_.dtype,
                device=input_.device,
            )
            return self.all_gather(out, input_)
        out_flat = torch.empty(
            (self.world_size, *input_.shape),
            dtype=input_.dtype,
            device=input_.device,
        )
        self.all_gather(out_flat, input_)
        return torch.cat(list(out_flat.unbind(0)), dim=dim)

    def reduce_scatter(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        # Exact lossless reduce via deterministic rank-order all_reduce + slice.
        if self.disabled or self.world_size <= 1:
            return input_
        reduced = input_.clone()
        self.all_reduce(reduced)
        if dim < 0:
            dim = input_.ndim + dim
        if sizes is not None:
            start = sum(sizes[: self.rank])
            end = start + sizes[self.rank]
            return reduced.narrow(dim, start, end - start).contiguous()
        chunk_sz = input_.size(dim) // self.world_size
        return reduced.narrow(dim, self.rank * chunk_sz, chunk_sz).contiguous()

    def send(self, tensor: torch.Tensor, dst: int) -> None:
        if self.disabled:
            return
        assert self.handle is not None
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        torch.ops._C.win_shm_send(self.handle, t, int(dst))

    def recv(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        if self.disabled:
            return tensor
        assert self.handle is not None
        if tensor.is_contiguous():
            torch.ops._C.win_shm_recv(self.handle, tensor, int(src))
            return tensor
        buf = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        torch.ops._C.win_shm_recv(self.handle, buf, int(src))
        tensor.copy_(buf)
        return tensor

    def destroy(self) -> None:
        if self.handle is not None:
            try:
                torch.ops._C.win_shm_close(self.handle)
            except Exception:
                pass
            self.handle = None
        self.disabled = True

    def __del__(self) -> None:
        self.destroy()
