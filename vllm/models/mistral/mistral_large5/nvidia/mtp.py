# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
import os
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.bf16_c12 import (
    maybe_enable_bf16_c12,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


@triton.jit
def _megatron_norm_concat_kernel(
    embed_ptr,
    hidden_ptr,
    norm_e_ptr,
    norm_h_ptr,
    out_ptr,
    embed_stride,
    hidden_stride,
    out_stride,
    DIM: tl.constexpr,
    COL_START: tl.constexpr,
    COL_END: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Hyperflare-ported fused Megatron RMSNorm(embed) || RMSNorm(hidden)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM

    e = tl.load(embed_ptr + row * embed_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    we = tl.load(norm_e_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wh = tl.load(norm_h_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    e_var = tl.sum(e * e, axis=0) / DIM
    h_var = tl.sum(h * h, axis=0) / DIM
    e_out = (e * tl.rsqrt(e_var + EPS) * we).to(tl.bfloat16)
    h_out = (h * tl.rsqrt(h_var + EPS) * wh).to(tl.bfloat16)

    e_in_shard = mask & (cols >= COL_START) & (cols < COL_END)
    tl.store(
        out_ptr + row * out_stride + (cols - COL_START), e_out, mask=e_in_shard
    )
    h_col = cols + DIM
    h_in_shard = mask & (h_col >= COL_START) & (h_col < COL_END)
    tl.store(
        out_ptr + row * out_stride + (h_col - COL_START), h_out, mask=h_in_shard
    )


@triton.jit
def _residual_add_two_rms_norm_kernel(
    residual_ptr,
    routed_ptr,
    shared_ptr,
    w_ptr,
    out_ptr,
    res_stride,
    routed_stride,
    shared_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Hyperflare-ported fused residual + (routed + shared) + RMSNorm."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    a = tl.load(routed_ptr + row * routed_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    b = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    ffn_out = (a + b).to(tl.bfloat16).to(tl.float32)
    updated_bf16 = (r + ffn_out).to(tl.bfloat16)
    x = updated_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


def _fused_megatron_norm_concat(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    norm_e_weight: torch.Tensor,
    norm_h_weight: torch.Tensor,
    eps: float,
    col_start: int,
    col_end: int,
) -> torch.Tensor:
    e2 = inputs_embeds.reshape(-1, inputs_embeds.shape[-1]).contiguous()
    h2 = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
    m, dim = e2.shape
    out = torch.empty((m, col_end - col_start), dtype=e2.dtype, device=e2.device)
    if m == 0:
        return out
    if (
        e2.is_cuda
        and e2.dtype == torch.bfloat16
        and h2.dtype == torch.bfloat16
        and norm_e_weight.dtype == torch.bfloat16
        and norm_h_weight.dtype == torch.bfloat16
        and os.getenv("VLLM_SM120_CUDA_MTP_FUSIONS", "1") != "0"
        and not torch.cuda.is_current_stream_capturing()
        and current_platform.has_device_capability(80)
        and hasattr(torch.ops._C, "megatron_norm_concat_sm120")
    ):
        torch.ops._C.megatron_norm_concat_sm120(
            out,
            e2,
            h2,
            norm_e_weight.contiguous(),
            norm_h_weight.contiguous(),
            float(eps),
            int(col_start),
            int(col_end),
        )
        return out
    block = triton.next_power_of_2(dim)
    _megatron_norm_concat_kernel[(m,)](
        e2,
        h2,
        norm_e_weight,
        norm_h_weight,
        out,
        e2.stride(0),
        h2.stride(0),
        out.stride(0),
        DIM=dim,
        COL_START=col_start,
        COL_END=col_end,
        EPS=eps,
        BLOCK=block,
        num_warps=8 if block >= 2048 else 4,
    )
    return out


def _fused_residual_add_two_rms_norm(
    residual: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    r2 = residual.reshape(-1, residual.shape[-1]).contiguous()
    a2 = routed.reshape(-1, routed.shape[-1]).contiguous()
    b2 = shared.reshape(-1, shared.shape[-1]).contiguous()
    m, dim = r2.shape
    out = torch.empty_like(r2)
    if m == 0:
        return out
    if (
        r2.is_cuda
        and r2.dtype == torch.bfloat16
        and a2.dtype == torch.bfloat16
        and b2.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and os.getenv("VLLM_SM120_CUDA_MTP_FUSIONS", "1") != "0"
        and not torch.cuda.is_current_stream_capturing()
        and current_platform.has_device_capability(80)
        and hasattr(torch.ops._C, "residual_add_two_rms_norm_sm120")
    ):
        torch.ops._C.residual_add_two_rms_norm_sm120(
            out, r2, a2, b2, weight.contiguous(), float(eps)
        )
        return out
    block = triton.next_power_of_2(dim)
    _residual_add_two_rms_norm_kernel[(m,)](
        r2,
        a2,
        b2,
        weight,
        out,
        r2.stride(0),
        a2.stride(0),
        b2.stride(0),
        out.stride(0),
        DIM=dim,
        EPS=eps,
        BLOCK=block,
        num_warps=8 if block >= 2048 else 4,
    )
    return out


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        norm_e: RMSNorm | None = None,
        norm_h: RMSNorm | None = None,
    ) -> torch.Tensor:
        if (
            norm_e is not None
            and norm_h is not None
            and inputs_embeds.is_cuda
            and inputs_embeds.dtype == torch.bfloat16
            and hidden_states.dtype == torch.bfloat16
        ):
            hidden_size = inputs_embeds.shape[-1]
            total_size = 2 * hidden_size
            if self.input_is_parallel:
                shard_size = total_size // self.tp_size
                col_start = self.tp_rank * shard_size
                col_end = col_start + shard_size
            else:
                col_start = 0
                col_end = total_size
            proj_in = _fused_megatron_norm_concat(
                inputs_embeds,
                hidden_states,
                norm_e.weight,
                norm_h.weight,
                float(norm_e.variance_epsilon),
                col_start,
                col_end,
            )
            out, _ = super().forward(proj_in)
            return out
        if norm_e is not None:
            assert norm_h is not None
            inputs_embeds = norm_e(inputs_embeds)
            hidden_states = norm_h(hidden_states)
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        moe_side_stream: torch.cuda.Stream | None = None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        self.prefix = prefix
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
            if (
                moe_side_stream is not None
                and os.getenv("VLLM_SM120_MTP_MOE_OVERLAP", "1") != "0"
            ):
                self.routed_moe_overlap = RoutedMoEOverlap.register(
                    self.mlp.experts,
                    moe_side_stream,
                    prefix,
                    vllm_config.compilation_config,
                    self.mlp.routed_prologue,
                    self.mlp.routed_epilogue,
                    self.mlp.latent_size,
                )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        final_norm: RMSNorm | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        overlap = self.routed_moe_overlap if isinstance(self.mlp, MistralLatentMoE) else None
        overlap_shortcut: torch.Tensor | None = None
        overlap_token: torch.Tensor | None = None
        if (
            overlap is not None
            and isinstance(self.mlp, MistralLatentMoE)
            and self.has_shortcut
            and self.mlp.shortcut_norm is not None
            and shortcut_in is not None
        ):
            from vllm.utils.torch_utils import _encode_layer_name

            overlap_layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut = self.mlp.shortcut_norm(shortcut_in)
            overlap_token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                overlap_shortcut, normed_attn, None, None, overlap_layer_name
            )

        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if overlap is not None and overlap_token is not None and overlap_shortcut is not None:
                from vllm.utils.torch_utils import _encode_layer_name

                overlap_layer_name = _encode_layer_name(overlap.name)
                shared_out = self.mlp.shared_experts(normed_ffn)
                routed_out = torch.ops.vllm.mistral_large5_routed_moe_join(
                    overlap_token,
                    overlap_shortcut,
                    None,
                    None,
                    shared_out,
                    overlap_layer_name,
                    self.hidden_size
                    if overlap.tp1_side_epilogue
                    else overlap.latent_size,
                )
                if not overlap.pending_final:
                    routed_out = self.mlp.routed_epilogue(routed_out, reduced=False)
            else:
                if self.has_shortcut:
                    assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                    routed_in = self.mlp.shortcut_norm(shortcut_in)
                else:
                    routed_in = normed_ffn
                routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            if final_norm is not None and residual.is_cuda and residual.dtype == torch.bfloat16:
                return (
                    _fused_residual_add_two_rms_norm(
                        residual,
                        routed_out,
                        shared_out,
                        final_norm.weight,
                        float(final_norm.variance_epsilon),
                    ),
                    None,
                )
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        _idx_topk_env = os.getenv("VLLM_ML5_INDEX_TOPK", "").strip()
        if _idx_topk_env:
            _idx_topk_val = int(_idx_topk_env)
            if _idx_topk_val > 0 and getattr(config, "index_topk", None) is not None:
                config.index_topk = _idx_topk_val
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )
        maybe_enable_bf16_c12(self.eagle_linear, max_gemv_m=6)

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        moe_side_stream = (
            make_routed_moe_stream(vllm_config)
            if os.getenv("VLLM_SM120_MTP_MOE_OVERLAP", "1") != "0"
            else None
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    moe_side_stream=moe_side_stream,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        x = self.eagle_linear(
            inputs_embeds,
            hidden_states,
            norm_e=self.norm_e,
            norm_h=self.norm_h,
        )
        residual: torch.Tensor | None = None
        num_layers = self.config.num_hidden_layers
        for i in range(num_layers):
            layer = self.layers[str(self.layer_offset + i)]
            is_last = i == num_layers - 1
            x, residual = layer(x, residual, final_norm=self.norm if is_last else None)
        if residual is not None:
            x, _ = self.norm(x, residual)
        elif num_layers == 0:
            x = self.norm(x)
        return x


class MistralLarge5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return not name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if hasattr(weights, "filtered"):
            mtp_weights = weights.filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_ml5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}
