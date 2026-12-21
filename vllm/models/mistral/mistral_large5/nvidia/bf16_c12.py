# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit BF16 weight compression (bf16_c12_g256) for SM120.

Adapted from iamwavecut/ninfer-all's 400-byte / 256-weight exact BF16 layout:
  - 100% bit-for-bit identical to raw BF16 (verified by fail_flag == 0 at load).
  - 21.875% smaller weight footprint in VRAM and DRAM bandwidth per decode step.
  - Decode (1 <= M <= max_gemv_m): direct streaming CUDA GEMV / fused dual-GEMV.
  - Prefill (M > max_gemv_m): 1.76 TB/s decode into a per-stream reusable BF16
    scratch buffer followed by cuBLAS BF16 Tensor Core GEMM.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform
import vllm._custom_ops  # noqa: F401

logger = init_logger(__name__)

# Per-(device_idx, cuda_stream_ptr) reusable BF16 decode scratch workspace.
# Stream-keyed so overlapped side-stream MoE projections during prefill can
# never race with main-stream GDP projections.
_DECODE_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}

# Counters for concise startup telemetry.
_C12_STATS = {"count": 0, "raw_bytes": 0, "c12_bytes": 0, "failed": 0}


def _bf16_c12_enabled() -> bool:
    return (
        os.getenv("VLLM_SM120_BF16_C12", "1") != "0"
        and current_platform.is_cuda()
        and current_platform.has_device_capability(80)
        and hasattr(torch.ops._C, "bf16_c12_encode_sm120")
        and hasattr(torch.ops._C, "bf16_c12_decode_sm120")
        and hasattr(torch.ops._C, "bf16_c12_gemv_sm120")
    )


def is_bf16_c12_enabled() -> bool:
    return _bf16_c12_enabled()


def _bf16_c12_keep_raw() -> bool:
    return os.getenv("VLLM_SM120_BF16_C12_KEEP_RAW", "0") != "0"


_ENV_MAX_GEMV_M_RAW = os.getenv("VLLM_SM120_BF16_C12_MAX_M")
_ENV_MAX_GEMV_M: int | None = (
    int(_ENV_MAX_GEMV_M_RAW) if _ENV_MAX_GEMV_M_RAW is not None else None
)


def _resolve_max_gemv_m(default_max_m: int) -> int:
    if _ENV_MAX_GEMV_M is not None:
        return _ENV_MAX_GEMV_M
    return default_max_m


def _get_decode_workspace(device: torch.device, numel: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_ptr)
    buf = _DECODE_WORKSPACES.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty((numel,), dtype=torch.bfloat16, device=device)
        _DECODE_WORKSPACES[key] = buf
    return buf


def is_bf16_c12_compressed(layer: nn.Module) -> bool:
    return getattr(layer, "_bf16_c12_weight", None) is not None


def bf16_c12_linear(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    out_fp32: bool = False,
    max_gemv_m: int = 16,
) -> torch.Tensor:
    """Run a bf16_c12-compressed linear layer (decode GEMV or prefill decode+mm)."""
    w_c12: torch.Tensor = layer._bf16_c12_weight
    n_out, k_in = layer._bf16_c12_shape
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, k_in)
    m = x_2d.shape[0]
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16

    if m == 0:
        return torch.empty((*orig_shape[:-1], n_out), dtype=out_dtype, device=x.device)

    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)

    eff_max_m = _resolve_max_gemv_m(max_gemv_m)
    if m <= eff_max_m:
        x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
        out_2d = torch.empty((m, n_out), dtype=out_dtype, device=x.device)
        torch.ops._C.bf16_c12_gemv_sm120(
            out_2d,
            x_c,
            w_c12,
            k_in,
            out_fp32,
            bool(getattr(layer, "_sm120_l2_persist", False)),
        )
    else:
        if (
            getattr(layer, "_bf16_c12_has_raw", False)
            and isinstance(getattr(layer, "weight", None), torch.Tensor)
            and layer.weight.ndim == 2
        ):
            w_bf16 = layer.weight
        else:
            ws = _get_decode_workspace(x.device, n_out * k_in)
            w_bf16 = ws[: n_out * k_in].view(n_out, k_in)
            torch.ops._C.bf16_c12_decode_sm120(w_bf16, w_c12, k_in)
        if out_fp32:
            out_2d = torch.mm(x_2d, w_bf16.t(), out_dtype=torch.float32)
        else:
            out_2d = torch.mm(x_2d, w_bf16.t())

    return out_2d if x.ndim == 2 else out_2d.view(*orig_shape[:-1], n_out)


def bf16_c12_dual_linear(
    layer0: nn.Module,
    layer1: nn.Module,
    x: torch.Tensor,
    *,
    out0_fp32: bool = True,
    out1_fp32: bool = False,
    max_gemv_m: int = 16,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused single-launch dual GEMV for two bf16_c12 layers sharing `x`."""
    eff_max_m = _resolve_max_gemv_m(max_gemv_m)
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not (1 <= x.shape[0] <= eff_max_m)
        or not hasattr(torch.ops._C, "bf16_c12_dual_gemv_sm120")
        or os.getenv("VLLM_SM120_BF16_C12_DUAL", "1") == "0"
    ):
        return None
    w0_c12 = getattr(layer0, "_bf16_c12_weight", None)
    w1_c12 = getattr(layer1, "_bf16_c12_weight", None)
    if w0_c12 is None or w1_c12 is None:
        return None
    n0, k0 = layer0._bf16_c12_shape
    n1, k1 = layer1._bf16_c12_shape
    if k0 != k1 or x.shape[1] != k0:
        return None
    x_c = x if x.stride(1) == 1 else x.contiguous()
    m = x_c.shape[0]
    out0 = torch.empty(
        (m, n0), dtype=torch.float32 if out0_fp32 else torch.bfloat16, device=x.device
    )
    out1 = torch.empty(
        (m, n1), dtype=torch.float32 if out1_fp32 else torch.bfloat16, device=x.device
    )
    torch.ops._C.bf16_c12_dual_gemv_sm120(
        out0, out1, x_c, w0_c12, w1_c12, k0, out0_fp32, out1_fp32
    )
    return out0, out1


class Bf16C12LinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod with automatic lossless bf16_c12_g256 packing."""

    def __init__(self, *, out_fp32: bool = False, max_gemv_m: int = 6) -> None:
        super().__init__()
        self.out_fp32 = out_fp32
        self.max_gemv_m = max_gemv_m

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = getattr(layer, "weight", None)
        if (
            _bf16_c12_enabled()
            and isinstance(w, torch.Tensor)
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.ndim == 2
            and w.shape[0] > 0
            and w.shape[1] > 0
            and (w.shape[1] % 256 == 0)
            and getattr(layer, "bias", None) is None
            and not isinstance(layer, BaseLayerWithLoRA)
        ):
            w_c = w.detach().contiguous()
            n_out, k_in = int(w_c.shape[0]), int(w_c.shape[1])
            out_c12 = torch.empty(
                (n_out, (k_in // 256) * 400), dtype=torch.uint8, device=w_c.device
            )
            fail_flag = torch.zeros((1,), dtype=torch.int32, device=w_c.device)
            torch.ops._C.bf16_c12_encode_sm120(out_c12, fail_flag, w_c)
            if int(fail_flag.item()) == 0:
                layer.register_buffer("_bf16_c12_weight", out_c12, persistent=False)
                layer._bf16_c12_shape = (n_out, k_in)
                keep_raw = _bf16_c12_keep_raw()
                if keep_raw:
                    if not w.is_contiguous():
                        layer.weight = nn.Parameter(w_c, requires_grad=False)
                    layer._bf16_c12_has_raw = True
                else:
                    # Ensure shared workspace on default stream is accounted for
                    # ahead of KV cache memory profiling.
                    _get_decode_workspace(w_c.device, n_out * k_in)
                    # Free the raw BF16 parameter storage (keeps dtype/device intact).
                    layer.weight = nn.Parameter(
                        torch.empty((0,), dtype=torch.bfloat16, device=w_c.device),
                        requires_grad=False,
                    )
                    layer._bf16_c12_has_raw = False
                _C12_STATS["count"] += 1
                _C12_STATS["raw_bytes"] += n_out * k_in * 2
                _C12_STATS["c12_bytes"] += out_c12.numel()
                if _C12_STATS["count"] in (1, 64, 128, 148, 151, 152):
                    if keep_raw:
                        logger.info(
                            "SM120 bf16_c12_g256 hybrid dual-storage (keep_raw=1): "
                            "%d matrices (raw %.1f MB + c12 %.1f MB)",
                            _C12_STATS["count"],
                            _C12_STATS["raw_bytes"] / 1e6,
                            _C12_STATS["c12_bytes"] / 1e6,
                        )
                    else:
                        saved_mb = (
                            _C12_STATS["raw_bytes"] - _C12_STATS["c12_bytes"]
                        ) / 1e6
                        logger.info(
                            "SM120 bf16_c12_g256 lossless compression: %d matrices "
                            "(%.1f MB -> %.1f MB, saved %.1f MB)",
                            _C12_STATS["count"],
                            _C12_STATS["raw_bytes"] / 1e6,
                            _C12_STATS["c12_bytes"] / 1e6,
                            saved_mb,
                        )
                return
            _C12_STATS["failed"] += 1
            logger.warning(
                "SM120 bf16_c12_g256 skipped layer %s (shape=%s): >7 exceptions/block",
                getattr(layer, "prefix", "<unnamed>"),
                (n_out, k_in),
            )
        super().process_weights_after_loading(layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and is_bf16_c12_compressed(layer):
            return bf16_c12_linear(
                layer, x, out_fp32=self.out_fp32, max_gemv_m=self.max_gemv_m
            )
        return super().apply(layer, x, bias)


def maybe_enable_bf16_c12(
    layer: nn.Module,
    *,
    out_fp32: bool = False,
    max_gemv_m: int = 6,
) -> bool:
    """Attach Bf16C12LinearMethod to an eligible unquantized BF16 linear layer."""
    if not _bf16_c12_enabled():
        return False
    if isinstance(layer, BaseLayerWithLoRA):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "tp_size", 1) != 1:
        return False
    qm = getattr(layer, "quant_method", None)
    if type(qm) is not UnquantizedLinearMethod:
        return False
    w = getattr(layer, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.dtype != torch.bfloat16
        or w.ndim != 2
        or (w.shape[1] % 256 != 0)
    ):
        return False
    layer.quant_method = Bf16C12LinearMethod(
        out_fp32=out_fp32, max_gemv_m=max_gemv_m
    )
    return True
