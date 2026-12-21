# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-gated clamped squared-ReLU feed-forward network for Mistral Large 5."""

import os

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _clamped_relu2_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def _clamped_relu2(hidden_states: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply `relu(scale * tanh(x.float() / scale)).square().to(x.dtype)`."""
    assert hidden_states.is_contiguous(), "The kernel indexes flat offsets"
    out = torch.empty_like(hidden_states)
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return out
    if (
        hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and os.getenv("VLLM_SM120_CUDA_CLAMPED_RELU2", "1") != "0"
        and not torch.cuda.is_current_stream_capturing()
        and current_platform.has_device_capability(80)
        and hasattr(torch.ops._C, "clamped_relu2_sm120")
    ):
        torch.ops._C.clamped_relu2_sm120(out, hidden_states, float(clamp_scale))
        return out
    block_size = 1024
    _clamped_relu2_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    return out


def _clamped_relu2_fake(
    hidden_states: torch.Tensor, clamp_scale: float
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral_large5_clamped_relu2",
    op_func=_clamped_relu2,
    fake_impl=_clamped_relu2_fake,
)


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared ReLU activation."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
        )

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        if (
            isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and current_platform.has_device_capability(80)
            and hasattr(torch.ops._C, "mxfp8_w8a16_gemv_sm120")
            and hasattr(self.w1, "weight")
            and hasattr(self.w1, "weight_scale")
            and self.w1.weight.dtype == torch.float8_e4m3fn
            and self.w1.weight_scale.dtype == torch.float8_e8m0fnu
        ):
            k_dim = self.w1.weight.shape[1]
            x_2d = hidden_states.reshape(-1, k_dim)
            m = x_2d.shape[0]
            w8a16_max_m = int(os.getenv("VLLM_SM120_W8A16_MAX_M", "4"))
            if 1 <= m <= w8a16_max_m and k_dim % 32 == 0:
                n_dim = self.w1.weight.shape[0]
                out = torch.empty(
                    (m, n_dim), dtype=x_2d.dtype, device=x_2d.device
                )
                torch.ops._C.mxfp8_w8a16_gemv_sm120(
                    out,
                    x_2d.contiguous(),
                    self.w1.weight,
                    self.w1.weight_scale.view(torch.uint8),
                    self.w1.bias,
                    float(self.clamp_scale),
                    bool(getattr(self.w1, "_sm120_l2_persist", False)),
                )
                x = out.reshape(*hidden_states.shape[:-1], n_dim)
                x, _ = call_row_parallel(self.w2, x)
                return x
        x, _ = self.w1(hidden_states)
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and not torch.compiler.is_compiling()
            and current_platform.is_device_capability_family(120)
            and hasattr(torch.ops._C, "clamped_relu2_mxfp8_quantize_swizzled_sm120")
            and os.getenv("VLLM_SM120_FUSED_MLP_ACT_QUANT", "1") != "0"
            and get_input_quant_key(self.w2) == kMxfp8Dynamic
            and x.shape[-1] % MXFP8_BLOCK_SIZE == 0
        ):
            x_2d = x.reshape(-1, x.shape[-1])
            m, k = x_2d.shape
            # Keep m <= w8a16_max_m unquantized so pytorch.py takes mxfp8_w8a16_gemv_sm120.
            if m > int(os.getenv("VLLM_SM120_W8A16_MAX_M", "4")):
                m_pad = ((m + 127) // 128) * 128
                k_pad = ((k // MXFP8_BLOCK_SIZE + 3) // 4) * 4
                x_q = torch.empty((m, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
                x_scales = torch.empty(
                    (m_pad * k_pad,), dtype=MXFP8_SCALE_DTYPE, device=x.device
                )
                torch.ops._C.clamped_relu2_mxfp8_quantize_swizzled_sm120(
                    x_q, x_scales, x_2d.contiguous(), float(self.clamp_scale)
                )
                qa = QuantizedActivation(
                    data=x_q,
                    scale=x_scales,
                    orig_dtype=x.dtype,
                    orig_shape=x.shape,
                    quant_key=kMxfp8Dynamic,
                )
                x, _ = call_row_parallel(self.w2, qa)
                return x
        x = torch.ops.vllm.mistral_large5_clamped_relu2(x, self.clamp_scale)
        x, _ = call_row_parallel(self.w2, x)
        return x
