# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral Large 5 (ML5) model implementation for NVIDIA GPUs.

Implements ML5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `MistralLarge5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`MistralLarge5ForConditionalGeneration`).
"""

from collections.abc import Callable, Iterable, Sequence
from typing import ClassVar, cast
import os

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.mistral.common.layer_pattern import (
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.abliteration import (
    maybe_create_ml5_abliterator,
    maybe_create_ml5_heal_patcher,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
)
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name

logger = init_logger(__name__)

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        # Positive normal power-of-two IEEE-754 float32 has sign=0, mantissa=0,
        # and biased exponent in [1, 254].
        assert torch.all((bits & 0x807FFFFF) == 0).item(), (
            "MXFP8 weight scales must be positive powers of 2"
        )
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254)).item(), (
            "MXFP8 scale exponent out of E8M0 range"
        )
        return exp.to(torch.uint8)
    # On accelerator, avoid per-tensor host syncs during 77k-tensor loads.
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight using its FP32 or E8M0 uint8 block scale."""
    m, n = scale.shape
    assert weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"Weight shape {tuple(weight.shape)} is not divisible by scale shape "
        f"{tuple(scale.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_fp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 weight + block/tensor scale (FP32 or E8M0) to BF16."""
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residual_streams: int,
    residual_in_fp32: bool,
):
    width = hidden_size * num_residual_streams

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        stream_dtype = torch.float32 if residual_in_fp32 else dtype
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, width), dtype=stream_dtype, device=device
                )
            }
        )

    return make_empty_intermediate_tensors


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter path to vLLM-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a Mistral consolidated ML5 weight name to `MistralLarge5ForCausalLM`."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: MistralLarge5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    vllm_config=vllm_config,
                    config=config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )
                if moe_side_stream is not None:
                    self.routed_moe_overlap = RoutedMoEOverlap.register(
                        self.mlp.experts,
                        moe_side_stream,
                        prefix,
                        vllm_config.compilation_config,
                        self.mlp.routed_prologue,
                        self.mlp.routed_epilogue,
                        self.mlp.latent_size,
                    )
                    if self.routed_moe_overlap is not None:
                        self.mlp.shared_experts.w2.reduce_results = False
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )

        mixer_reduce = self.routed_moe_overlap is None and not self.fuse_wide_ar
        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
        else:
            assert topk_indices_buffer is not None, (
                "Sparse MQA layer requires a shared topk_indices_buffer"
            )
            self.self_attn = MistralSparseMQAAttention(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                has_indexer=spec.has_indexer,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )

        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None

    def sp_residual_mxfp8_readers(
        self,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        """Single-reader MXFP8 projections for `sp_residual`'s local prologue."""
        mixer: nn.Module | None = None
        if (
            isinstance(self.self_attn, MistralSparseMQAAttention)
            and self.self_attn.indexer is None
        ):
            mixer = self.self_attn.qkv_proj
        ffn: nn.Module | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            ffn = self.mlp.shared_experts.w1
        elif isinstance(self.mlp, ClampedReLU2FeedForward):
            ffn = self.mlp.w1
        return mixer, ffn

    def input_reads(self) -> tuple[WideRead, ...]:
        """Wide-residual reads consumed at the start of this block."""
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.wqkv_gate,
            )
        elif self.self_attn.indexer is None:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.qkv_proj,
                store_normed=False,
            )
        else:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
            )

        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut_read = WideRead(
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
                self.mlp.routed_expert_down_proj,
            )
            return (mixer_read, shortcut_read)
        return (mixer_read,)

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        num_tokens = positions.shape[-1]
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None
        local: LocalPrologue | None = None
        if sp_residual:
            gather, scatter = sp_residual_ops(num_tokens)
            local = self.sp_residual_local_prologue
            if local is not None and num_tokens < local.min_tokens:
                local = None
        reduce_update = self.fuse_wide_ar and not sp_residual
        overlap = self.routed_moe_overlap

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        if block_input is None:
            _, block_input = wide_reads(residual_streams, reads_for(self.input_reads()))

        normed: torch.Tensor | None
        linear_input: torch.Tensor | QuantizedActivation
        if gather is not None:
            normed_mixer = stored_normed(block_input[0])
            if local is not None and local.mxfp8_mixer:
                normed = None
                linear_input = gather_mxfp8(normed_mixer, num_tokens)
            else:
                gathered = gather(normed_mixer)
                normed = gathered
                linear_input = gathered
        else:
            normed, linear_input = block_input[0]

        quant_data: torch.Tensor | None = None
        quant_scale: torch.Tensor | None = None
        if overlap is not None and gather is not None:
            assert isinstance(self.mlp, MistralLatentMoE)
            layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut, router_logits = self.mlp.sp_routed_prologue(
                stored_normed(block_input[1]),
                gather,
                local is not None and local.local_moe,
            )
            token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                overlap_shortcut, router_logits, layer_name
            )
        elif overlap is not None:
            layer_name = _encode_layer_name(overlap.name)
            normed_shortcut, overlap_down_proj_input = block_input[1]
            assert normed_shortcut is not None, "The router reads the normed shortcut"
            overlap_shortcut = normed_shortcut
            if isinstance(overlap_down_proj_input, QuantizedActivation):
                quant_data = overlap_down_proj_input.data
                quant_scale = overlap_down_proj_input.scale
            token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                overlap_shortcut,
                linear_input.data
                if isinstance(linear_input, QuantizedActivation)
                else linear_input,
                quant_data,
                quant_scale,
                layer_name,
            )

        # shortcut_moe_pos1: kick off async 3-SSD expert prefetch at block entry
        # so DirectStorage / IoRing reads + H2D DMA overlap completely behind
        # GDP/SparseMQA attention + shared experts!
        stream_prefetched = None
        if (
            overlap is None
            and gather is None
            and isinstance(self.mlp, MistralLatentMoE)
            and self.mlp.uses_streaming_experts
            and os.getenv("VLLM_ML5_EXPERT_ASYNC_PREFETCH", "1") != "0"
        ):
            sc_opt, sc_down_in = block_input[1]
            assert sc_opt is not None
            stream_prefetched = self.mlp.prepare_and_prefetch_experts(
                sc_opt, sc_down_in
            )

        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)

        connection = self.attention_wide_residual
        update = (
            maybe_scatter_sublayer(self.self_attn, mixer_output, scatter)
            if scatter is not None
            else mixer_output
        )
        if overlap is not None:
            torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                        overlap_shortcut, update, layer_name, 2
                    )

        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if gather is not None:
                ffn_read = WideRead(
                    self.ffn_wide_residual, self.post_attention_layernorm
                )
            else:
                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                )
            residual_streams, (ffn_result,) = connection.write_and_read(
                residual_streams,
                update,
                None,
                (ffn_read,),
                reduce_update=reduce_update,
            )
            if overlap is not None and reduce_update and overlap.runs_side_all_reduce:
                torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                    overlap_shortcut, residual_streams, layer_name, 2
                )
            if gather is not None:
                normed_ffn = stored_normed(ffn_result)
                ffn_input: torch.Tensor | QuantizedActivation = (
                    gather_mxfp8(normed_ffn, num_tokens)
                    if local is not None and local.mxfp8_ffn
                    else gather(normed_ffn)
                )
            else:
                ffn_input = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif overlap.runs_side_all_reduce:
                        routed_output, shared_output = (
                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(
                                token,
                                overlap_shortcut,
                                quant_data,
                                quant_scale,
                                shared_output,
                                layer_name,
                                self.hidden_size,
                                not reduce_update,
                            )
                        )
                    else:
                        if not reduce_update:
                            shared_output = tensor_model_parallel_all_reduce(
                                shared_output
                            )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            quant_data,
                            quant_scale,
                            shared_output,
                            layer_name,
                            self.hidden_size
                            if overlap.tp1_side_epilogue
                            else overlap.latent_size,
                        )
                        if not overlap.pending_final:
                            routed_output = self.mlp.routed_epilogue(
                                routed_output, reduced=False
                            )
                else:
                    use_local_moe = (
                        gather is not None and local is not None and local.local_moe
                    )
                    if gather is not None:
                        shortcut = stored_normed(block_input[1])
                        if not use_local_moe:
                            shortcut = gather(shortcut)
                        down_proj_input: torch.Tensor | QuantizedActivation = shortcut
                    else:
                        shortcut_opt, down_proj_input = block_input[1]
                        assert shortcut_opt is not None
                        shortcut = shortcut_opt
                    routed_output, shared_output = self.mlp(
                        ffn_input,
                        shortcut,
                        down_proj_input,
                        scatter=scatter,
                        gather_routed=gather if use_local_moe else None,
                        prefetched=stream_prefetched,
                    )
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                if reduce_update:
                    update, extra_update = shared_output, routed_output
                else:
                    update, extra_update = routed_output, shared_output
            else:
                update = self.mlp(ffn_input)
                if scatter is not None:
                    update = maybe_scatter_sublayer(self.mlp, update, scatter)

        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            reads_for(self.next_wide_reads()),
            reduce_update=reduce_update,
        )


@support_torch_compile
class MistralLarge5Model(nn.Module, EagleModelMixin):
    """ML5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        _idx_topk_env = os.getenv("VLLM_ML5_INDEX_TOPK", "").strip()
        if _idx_topk_env:
            _idx_topk_val = int(_idx_topk_env)
            if _idx_topk_val > 0 and getattr(config, "index_topk", None) is not None:
                config.index_topk = _idx_topk_val
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                has_mxfp8=vllm_config.quant_config is not None,
            )
        moe_side_stream = make_routed_moe_stream(vllm_config)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: MistralLarge5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )

        if get_pp_group().is_last_rank:
            self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.wide_residual_readout = PPMissingLayer()
            self.norm = PPMissingLayer()

        # Wire cross-block wide-residual write+read fusion.
        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(
                MistralLarge5DecoderLayer, self.layers[self.end_layer - 1]
            )
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        self.sp_residual = make_sp_residual(vllm_config, self)

        self.make_empty_intermediate_tensors = (
            _make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _ml5_stream_read_weights(self, idx: int) -> torch.Tensor:
        if idx < self.end_layer - 1:
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            w = torch.sigmoid(next_layer.attention_wide_residual.read_logit.float())
        else:
            w = torch.sigmoid(self.wide_residual_readout.read_logit.float())
        return w / w.sum().clamp_min(1e-8)

    def _ml5_ensure_heal_hooks(
        self, role: str, capture_b39: bool, joint: bool, b_start: int, b_end: int
    ) -> None:
        cfg_key = (role, capture_b39, joint, b_start, b_end)
        if getattr(self, "_ml5_heal_hooks_registered", None) == cfg_key:
            return
        for h in getattr(self, "_ml5_heal_handles", []):
            h.remove()
        self._ml5_heal_handles: list = []
        self._ml5_heal_inputs: dict[int, torch.Tensor] = {}
        self._ml5_heal_attn_inputs: dict[int, torch.Tensor] = {}
        self._ml5_heal_b39_x: torch.Tensor | None = None
        if role == "strip":
            lo = max(b_start, self.start_layer)
            hi = min(b_end + 1, self.end_layer)
            for idx in range(lo, hi):
                layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
                if isinstance(layer.mlp, MistralLatentMoE):
                    def _make_moe_hook(b_idx: int):
                        def _hook(_m, inputs):
                            x = inputs[0]
                            if isinstance(x, torch.Tensor):
                                self._ml5_heal_inputs[b_idx] = x.detach()
                            elif hasattr(x, "data"):
                                self._ml5_heal_inputs[b_idx] = x.data.detach()
                        return _hook
                    self._ml5_heal_handles.append(
                        layer.mlp.routed_expert_up_proj.register_forward_pre_hook(_make_moe_hook(idx))
                    )
                if joint and isinstance(layer.self_attn, MistralGDPAttention):
                    def _make_attn_hook(b_idx: int):
                        def _hook(_m, inputs):
                            x = inputs[0]
                            if isinstance(x, torch.Tensor):
                                self._ml5_heal_attn_inputs[b_idx] = x.detach()
                            elif hasattr(x, "data"):
                                self._ml5_heal_attn_inputs[b_idx] = x.data.detach()
                        return _hook
                    self._ml5_heal_handles.append(
                        layer.self_attn.o_proj.register_forward_pre_hook(_make_attn_hook(idx))
                    )
                elif (not joint) and layer.mlp is None:
                    def _make_gdp_hook(b_idx: int):
                        def _hook(_m, inputs):
                            x = inputs[0]
                            if isinstance(x, torch.Tensor):
                                self._ml5_heal_inputs[b_idx] = x.detach()
                            elif hasattr(x, "data"):
                                self._ml5_heal_inputs[b_idx] = x.data.detach()
                        return _hook
                    self._ml5_heal_handles.append(
                        layer.self_attn.o_proj.register_forward_pre_hook(_make_gdp_hook(idx))
                    )
            if capture_b39 and self.end_layer > 39:
                layer39 = cast(MistralLarge5DecoderLayer, self.layers[39])

                def _b39_hook(_m, inputs):
                    x = inputs[0]
                    if isinstance(x, torch.Tensor):
                        self._ml5_heal_b39_x = x.detach()
                self._ml5_heal_handles.append(
                    layer39.mlp.w2.register_forward_pre_hook(_b39_hook)
                )
        self._ml5_heal_hooks_registered = cfg_key

    def _ml5_handle_heal_reset(
        self, heal_dir: str, role: str, capture_b39: bool, joint: bool
    ) -> None:
        self._ml5_heal_stock_lists: dict[int, list[torch.Tensor]] = {}
        self._ml5_heal_seq_lens: list[int] = []
        self._ml5_heal_G: dict[int, torch.Tensor] = {}
        self._ml5_heal_R: dict[int, torch.Tensor] = {}
        self._ml5_heal_role_id: dict[int, int] = {}
        self._ml5_heal_stock_D: dict[int, torch.Tensor] = {}
        self._ml5_heal_offset = 0
        self._ml5_heal_total_tokens = 0
        self._ml5_heal_b39_x_list: list[torch.Tensor] = []
        self._ml5_heal_b39_h_list: list[torch.Tensor] = []
        self._ml5_heal_b39_keep_lens: list[int] = []
        self._ml5_heal_b39_alpha: torch.Tensor | None = None
        if role == "strip" and not capture_b39:
            from safetensors.torch import load_file

            fname = "stock_deltas_raw.safetensors" if joint else "stock_deltas.safetensors"
            stock_path = os.path.join(heal_dir, fname)
            raw = load_file(stock_path, device="cpu")
            for k, v in raw.items():
                if k.startswith("D."):
                    self._ml5_heal_stock_D[int(k.split(".", 1)[1])] = v
            self._ml5_heal_expected_tokens = int(raw["meta.seq_lens"].sum().item())
            logger.info(
                "ML5 heal capture (strip, joint=%s): loaded %s with %d blocks, %d expected tokens",
                joint,
                fname,
                len(self._ml5_heal_stock_D),
                self._ml5_heal_expected_tokens,
            )
        self._ml5_heal_active = True

    def _ml5_handle_heal_save(
        self, heal_dir: str, role: str, capture_b39: bool, joint: bool, b_start: int, b_end: int
    ) -> None:
        from safetensors.torch import save_file

        os.makedirs(heal_dir, exist_ok=True)
        if role == "stock":
            payload: dict[str, torch.Tensor] = {}
            for b_idx, chunks in sorted(self._ml5_heal_stock_lists.items()):
                payload[f"D.{b_idx}"] = torch.cat(chunks, dim=0).contiguous()
            payload["meta.seq_lens"] = torch.tensor(
                self._ml5_heal_seq_lens, dtype=torch.int64
            )
            fname = "stock_deltas_raw.safetensors" if joint else "stock_deltas.safetensors"
            out_path = os.path.join(heal_dir, fname)
            save_file(payload, out_path)
            logger.info(
                "ML5 heal capture (stock, joint=%s): saved %s (%d blocks, %d seqs, %d tokens)",
                joint,
                out_path,
                len(self._ml5_heal_stock_lists),
                len(self._ml5_heal_seq_lens),
                sum(self._ml5_heal_seq_lens),
            )
        elif role == "strip":
            if capture_b39:
                assert self._ml5_heal_b39_x_list, "No block-39 tokens captured!"
                assert self._ml5_heal_b39_alpha is not None
                b39_payload = {
                    "x71": torch.cat(self._ml5_heal_b39_x_list, dim=0).contiguous(),
                    "h_base": torch.cat(self._ml5_heal_b39_h_list, dim=0).contiguous(),
                    "alpha": self._ml5_heal_b39_alpha.detach().to("cpu", dtype=torch.float32).reshape(1).contiguous(),
                    "seq_lens": torch.tensor(self._ml5_heal_seq_lens, dtype=torch.int64),
                    "keep_lens": torch.tensor(self._ml5_heal_b39_keep_lens, dtype=torch.int64),
                }
                out_b39 = os.path.join(heal_dir, "b39_capture.safetensors")
                save_file(b39_payload, out_b39)
                logger.info(
                    "ML5 heal capture (strip b39): saved %s (%d seqs, %d kept tokens, x71=%s)",
                    out_b39,
                    len(self._ml5_heal_seq_lens),
                    int(b39_payload["keep_lens"].sum().item()),
                    tuple(b39_payload["x71"].shape),
                )
            else:
                expected = getattr(self, "_ml5_heal_expected_tokens", -1)
                assert self._ml5_heal_offset == expected, (
                    f"Token alignment mismatch in strip capture: got {self._ml5_heal_offset}, expected {expected}"
                )
                payload = {}
                id_key = "mode_id" if joint else "role_id"
                for b_idx in sorted(self._ml5_heal_G):
                    payload[f"G.{b_idx}"] = self._ml5_heal_G[b_idx].to("cpu", dtype=torch.float64).contiguous()
                    payload[f"R.{b_idx}"] = self._ml5_heal_R[b_idx].to("cpu", dtype=torch.float64).contiguous()
                    payload[f"{id_key}.{b_idx}"] = torch.tensor(
                        [self._ml5_heal_role_id[b_idx]], dtype=torch.int64
                    )
                payload["meta.tokens"] = torch.tensor(
                    [self._ml5_heal_offset], dtype=torch.int64
                )
                payload["meta.seq_lens"] = torch.tensor(
                    self._ml5_heal_seq_lens, dtype=torch.int64
                )
                fname = (
                    f"strip_stats_joint_b{b_start}_{b_end}.safetensors"
                    if joint
                    else "strip_stats.safetensors"
                )
                out_stats = os.path.join(heal_dir, fname)
                save_file(payload, out_stats)
                logger.info(
                    "ML5 heal capture (strip stats, joint=%s): saved %s (%d blocks, %d tokens)",
                    joint,
                    out_stats,
                    len(self._ml5_heal_G),
                    self._ml5_heal_offset,
                )
        self._ml5_heal_active = False

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        num_tokens = positions.shape[-1]
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input: tuple[WideReadResult, ...] | None = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    residual_streams, block_input = layer(
                        positions, residual_streams, block_input, sp_residual=True
                    )
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        block_input = None
        cov_path = os.getenv("VLLM_ML5_CAPTURE_COV_PATH", "").strip()
        capture_cov = bool(cov_path) and num_tokens > 8
        if capture_cov:
            if not hasattr(self, "_ml5_cov_accum"):
                self._ml5_cov_accum: dict[int, torch.Tensor] = {}
                self._ml5_cov_tokens = 0
            if os.path.exists(cov_path + ".reset"):
                self._ml5_cov_accum.clear()
                self._ml5_cov_tokens = 0
                try:
                    os.remove(cov_path + ".reset")
                except OSError:
                    pass

        heal_dir = os.getenv("VLLM_ML5_HEAL_CAPTURE_DIR", "").strip()
        heal_role = os.getenv("VLLM_ML5_HEAL_CAPTURE_ROLE", "").strip()
        capture_b39 = os.getenv("VLLM_ML5_HEAL_CAPTURE_B39", "0").strip() == "1"
        heal_joint = os.getenv("VLLM_ML5_HEAL_JOINT", "0").strip() == "1"
        heal_b_start = int(os.getenv("VLLM_ML5_HEAL_BLOCK_START", "8"))
        heal_b_end = int(os.getenv("VLLM_ML5_HEAL_BLOCK_END", "39" if heal_joint else "37"))
        heal_enabled = bool(heal_dir) and heal_role in ("stock", "strip") and num_tokens > 8
        do_heal_step = False
        if heal_enabled:
            self._ml5_ensure_heal_hooks(heal_role, capture_b39, heal_joint, heal_b_start, heal_b_end)
            reset_flag = os.path.join(heal_dir, f"{heal_role}.reset")
            save_flag = os.path.join(heal_dir, f"{heal_role}.save")
            if os.path.exists(reset_flag):
                self._ml5_handle_heal_reset(heal_dir, heal_role, capture_b39, heal_joint)
                try:
                    os.remove(reset_flag)
                except OSError:
                    pass
                do_heal_step = False
            elif os.path.exists(save_flag):
                self._ml5_handle_heal_save(heal_dir, heal_role, capture_b39, heal_joint, heal_b_start, heal_b_end)
                try:
                    os.remove(save_flag)
                except OSError:
                    pass
                do_heal_step = False
            else:
                do_heal_step = bool(getattr(self, "_ml5_heal_active", False))
            if do_heal_step:
                self._ml5_heal_inputs.clear()
                self._ml5_heal_attn_inputs.clear()
                self._ml5_heal_b39_x = None

        think_mean_path = os.getenv("VLLM_ML5_CAPTURE_THINK_MEAN_PATH", "").strip()
        think_enabled = bool(think_mean_path) and num_tokens > 8
        do_think_step = False
        think_mask: torch.Tensor | None = None
        if think_enabled:
            t_reset = think_mean_path + ".reset"
            t_save = think_mean_path + ".save"
            t_mask = think_mean_path + ".mask"
            if os.path.exists(t_reset):
                self._ml5_think_sum: dict[int, torch.Tensor] = {}
                self._ml5_think_tokens = 0
                self._ml5_think_active = True
                try:
                    os.remove(t_reset)
                except OSError:
                    pass
                try:
                    if os.path.exists(t_mask):
                        os.remove(t_mask)
                except OSError:
                    pass
            elif os.path.exists(t_save):
                from safetensors.torch import save_file

                cnt = max(int(getattr(self, "_ml5_think_tokens", 0)), 1)
                t_payload = {
                    f"M.{k}": (v / cnt).to("cpu", dtype=torch.float64).contiguous()
                    for k, v in getattr(self, "_ml5_think_sum", {}).items()
                }
                t_payload["meta.tokens"] = torch.tensor(
                    [int(getattr(self, "_ml5_think_tokens", 0))], dtype=torch.int64
                )
                save_file(t_payload, think_mean_path)
                self._ml5_think_active = False
                try:
                    os.remove(t_save)
                except OSError:
                    pass
            else:
                do_think_step = bool(getattr(self, "_ml5_think_active", False))
            if do_think_step:
                mask_list: list[bool] | None = None
                if os.path.exists(t_mask):
                    import json as _json
                    with open(t_mask, encoding="utf-8") as _mf:
                        raw_m = _json.load(_mf)
                    try:
                        os.remove(t_mask)
                    except OSError:
                        pass
                    if len(raw_m) == int(num_tokens):
                        mask_list = [bool(x) for x in raw_m]
                elif input_ids is not None:
                    ids_flat = input_ids.reshape(-1).detach().to("cpu").tolist()
                    mask_list = [False] * len(ids_flat)
                    in_think = False
                    for ti, tid in enumerate(ids_flat):
                        if tid == 34:  # [THINK]
                            in_think = True
                            continue
                        if tid == 35:  # [/THINK]
                            in_think = False
                            continue
                        if in_think:
                            mask_list[ti] = True
                if mask_list and any(mask_list):
                    think_mask = torch.tensor(mask_list, dtype=torch.bool, device=residual_streams.device)
                    self._ml5_think_tokens += int(sum(mask_list))
                else:
                    do_think_step = False

        capture_taps_dir = os.getenv("VLLM_ML5_CAPTURE_DFLASH_TAPS_DIR", "").strip()
        capture_taps = bool(capture_taps_dir) and num_tokens > 8
        do_tap_step = False
        if capture_taps:
            taps_reset = os.path.join(capture_taps_dir, ".reset")
            taps_stop = os.path.join(capture_taps_dir, ".stop")
            if os.path.exists(taps_reset):
                self._ml5_tap_counter = 0
                self._ml5_tap_active = True
                try:
                    os.remove(taps_reset)
                except OSError:
                    pass
            elif os.path.exists(taps_stop):
                self._ml5_tap_active = False
                try:
                    os.remove(taps_stop)
                except OSError:
                    pass
            else:
                do_tap_step = bool(getattr(self, "_ml5_tap_active", False))

        cap_b_end = int(os.getenv("VLLM_ML5_CAPTURE_BLOCK_END", "35")) if (capture_cov or think_enabled) else 35
        aux_hidden_states: list[torch.Tensor] = []
        collect_aux = bool(self.aux_hidden_state_layers)
        for idx in range(self.start_layer, self.end_layer):
            layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            track_delta = (
                do_heal_step
                and heal_b_start <= idx <= heal_b_end
                and not (heal_role == "strip" and capture_b39)
            )
            pre_streams = residual_streams.detach() if track_delta else None
            residual_streams, block_input = layer(
                positions, residual_streams, block_input
            )
            if collect_aux and (idx + 1) in self.aux_hidden_state_layers:
                if block_input is not None and block_input[0][0] is not None:
                    tap = block_input[0][0]
                elif idx < self.end_layer - 1:
                    next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
                    tap = next_layer.attention_wide_residual.read_normed(
                        residual_streams, next_layer.input_layernorm
                    )
                else:
                    tap = self.wide_residual_readout.read_normed(
                        residual_streams, self.norm
                    )
                aux_hidden_states.append(tap)
            if track_delta and pre_streams is not None:
                T_cur = int(num_tokens)
                H_dim = self.config.hidden_size
                w_read = self._ml5_stream_read_weights(idx)
                ret_attn = 1.0 - layer.attention_wide_residual.max_forget * torch.sigmoid(
                    -layer.attention_wide_residual.retention_logit.float()
                )
                if layer.ffn_wide_residual is not None:
                    ret_ffn = 1.0 - layer.ffn_wide_residual.max_forget * torch.sigmoid(
                        -layer.ffn_wide_residual.retention_logit.float()
                    )
                    ret_tot = ret_attn * ret_ffn
                    write_ffn = 2.0 * torch.sigmoid(
                        layer.ffn_wide_residual.write_logit.float()
                    )
                    write_attn = 2.0 * torch.sigmoid(
                        layer.attention_wide_residual.write_logit.float()
                    )
                    alpha_ffn = (w_read * write_ffn).sum().clamp_min(1e-6)
                    alpha_attn = (w_read * ret_ffn * write_attn).sum().clamp_min(1e-6)
                else:
                    ret_tot = ret_attn
                    write_attn = 2.0 * torch.sigmoid(
                        layer.attention_wide_residual.write_logit.float()
                    )
                    alpha_ffn = (w_read * write_attn).sum().clamp_min(1e-6)
                    alpha_attn = alpha_ffn

                delta_s = (
                    residual_streams.detach().view(T_cur, self.num_residual_streams, H_dim).float()
                    - pre_streams.view(T_cur, self.num_residual_streams, H_dim).float()
                    * ret_tot[None, :, None]
                )
                delta_h_raw = (delta_s * w_read[None, :, None]).sum(dim=1)
                if heal_role == "stock":
                    store_h = delta_h_raw if heal_joint else (delta_h_raw / alpha_ffn)
                    self._ml5_heal_stock_lists.setdefault(idx, []).append(
                        store_h.to(torch.bfloat16).cpu()
                    )
                elif heal_role == "strip" and heal_joint:
                    has_moe = idx in self._ml5_heal_inputs
                    has_attn = idx in self._ml5_heal_attn_inputs
                    if has_moe or has_attn:
                        d_stock = self._ml5_heal_stock_D[idx][
                            self._ml5_heal_offset : self._ml5_heal_offset + T_cur
                        ].to(device=delta_h_raw.device, dtype=torch.float32)
                        err = (d_stock - delta_h_raw).to(torch.float64)
                        if has_moe and has_attn:
                            xm = self._ml5_heal_inputs[idx].reshape(T_cur, -1).to(torch.float64)
                            xa = self._ml5_heal_attn_inputs[idx].reshape(T_cur, -1).to(torch.float64)
                            Z = torch.cat([xm * float(alpha_ffn.item()), xa * float(alpha_attn.item())], dim=-1)
                            mode_id = 2
                        elif has_moe:
                            xm = self._ml5_heal_inputs[idx].reshape(T_cur, -1).to(torch.float64)
                            Z = xm * float(alpha_ffn.item())
                            mode_id = 0
                        else:
                            xa = self._ml5_heal_attn_inputs[idx].reshape(T_cur, -1).to(torch.float64)
                            Z = xa * float(alpha_attn.item())
                            mode_id = 1
                        g_add = Z.transpose(0, 1) @ Z
                        r_add = err.transpose(0, 1) @ Z
                        if idx not in self._ml5_heal_G:
                            self._ml5_heal_G[idx] = g_add.clone()
                            self._ml5_heal_R[idx] = r_add.clone()
                            self._ml5_heal_role_id[idx] = mode_id
                        else:
                            self._ml5_heal_G[idx].add_(g_add)
                            self._ml5_heal_R[idx].add_(r_add)
                elif heal_role == "strip" and idx in self._ml5_heal_inputs:
                    delta_h = delta_h_raw / alpha_ffn
                    x_in = self._ml5_heal_inputs[idx]
                    d_stock = self._ml5_heal_stock_D[idx][
                        self._ml5_heal_offset : self._ml5_heal_offset + T_cur
                    ].to(device=delta_h.device, dtype=torch.float32)
                    err = (d_stock - delta_h).to(torch.float64)
                    x64 = x_in.reshape(T_cur, -1).to(torch.float64)
                    g_add = x64.transpose(0, 1) @ x64
                    r_add = err.transpose(0, 1) @ x64
                    if idx not in self._ml5_heal_G:
                        self._ml5_heal_G[idx] = g_add.clone()
                        self._ml5_heal_R[idx] = r_add.clone()
                        self._ml5_heal_role_id[idx] = (
                            0 if isinstance(layer.mlp, MistralLatentMoE) else 1
                        )
                    else:
                        self._ml5_heal_G[idx].add_(g_add)
                        self._ml5_heal_R[idx].add_(r_add)

            if do_think_step and think_mask is not None and 8 <= idx <= cap_b_end:
                w_th = self._ml5_stream_read_weights(idx)
                h_th = (
                    residual_streams.detach()
                    .view(-1, self.num_residual_streams, self.config.hidden_size)
                    .float()
                    * w_th[None, :, None]
                ).sum(dim=1)
                s_vec = h_th[think_mask].to(torch.float64).sum(dim=0)
                prev_t = self._ml5_think_sum.get(idx)
                if prev_t is None:
                    self._ml5_think_sum[idx] = s_vec.detach().clone()
                else:
                    prev_t.add_(s_vec.detach())

            if capture_cov and 8 <= idx <= cap_b_end:
                w_cov = self._ml5_stream_read_weights(idx)
                h = (
                    residual_streams.view(
                        -1, self.num_residual_streams, self.config.hidden_size
                    ).float()
                    * w_cov[None, :, None]
                ).sum(dim=1)
                gram = h.transpose(0, 1) @ h
                prev = self._ml5_cov_accum.get(idx)
                if prev is None:
                    self._ml5_cov_accum[idx] = gram.detach().clone()
                else:
                    prev.add_(gram.detach())

        if do_heal_step:
            T_cur = int(num_tokens)
            self._ml5_heal_seq_lens.append(T_cur)
            if heal_role == "strip" and capture_b39:
                assert self._ml5_heal_b39_x is not None, (
                    "b39 pre-hook did not fire; ensure VLLM_SM120_FUSED_MLP_ACT_QUANT=0 and --enforce-eager"
                )
                k_keep = min(T_cur, 64)
                x_slice = self._ml5_heal_b39_x.reshape(T_cur, -1)[-k_keep:].to(torch.bfloat16).cpu()
                h_base_39 = self.wide_residual_readout.read(residual_streams.detach()).float()
                h_slice = h_base_39[-k_keep:].to(torch.bfloat16).cpu()
                if self._ml5_heal_b39_alpha is None:
                    layer39 = cast(MistralLarge5DecoderLayer, self.layers[39])
                    w_ro = torch.sigmoid(self.wide_residual_readout.read_logit.float())
                    wr39 = 2.0 * torch.sigmoid(layer39.ffn_wide_residual.write_logit.float())
                    self._ml5_heal_b39_alpha = (w_ro * wr39).sum().detach().clone()
                self._ml5_heal_b39_x_list.append(x_slice)
                self._ml5_heal_b39_h_list.append(h_slice)
                self._ml5_heal_b39_keep_lens.append(k_keep)
            elif heal_role == "strip":
                self._ml5_heal_offset += T_cur

        if capture_cov:
            self._ml5_cov_tokens += int(num_tokens)
            if os.path.exists(cov_path + ".save"):
                from safetensors.torch import save_file

                payload = {
                    f"C.{k}": (v / max(self._ml5_cov_tokens, 1)).to("cpu").contiguous()
                    for k, v in self._ml5_cov_accum.items()
                }
                payload["meta.tokens"] = torch.tensor(
                    [self._ml5_cov_tokens], dtype=torch.int64
                )
                save_file(payload, cov_path)
                try:
                    os.remove(cov_path + ".save")
                except OSError:
                    pass

        if do_tap_step and aux_hidden_states:
            os.makedirs(capture_taps_dir, exist_ok=True)
            tap_idx = int(getattr(self, "_ml5_tap_counter", 0))
            self._ml5_tap_counter = tap_idx + 1
            tap_payload: dict[str, object] = {
                "num_tokens": int(num_tokens),
                "taps": torch.stack(aux_hidden_states, dim=0)
                .detach()
                .to("cpu", dtype=torch.bfloat16)
                .contiguous(),
            }
            if input_ids is not None:
                tap_payload["input_ids"] = (
                    input_ids.detach().to("cpu", dtype=torch.int32).contiguous()
                )
            torch.save(
                tap_payload,
                os.path.join(capture_taps_dir, f"seq_{tap_idx:05d}.pt"),
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
        else:
            output = self.wide_residual_readout.read_normed(residual_streams, self.norm)
        if collect_aux:
            return output, aux_hidden_states
        return output


class MistralLarge5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for ML5."""

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MistralGDPAttention.state_dtype(
            cast(torch.dtype, vllm_config.model_config.dtype),
            vllm_config.cache_config,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MistralGDPAttention.state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_hybrid_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )


def _linear_precision_sets_for_module(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify checkpoint-expanded layer paths by target weight precision."""
    mxfp8_linears: set[str] = set()
    bf16_linears: set[str] = set()
    mxfp8_moe_prefixes: set[str] = set()
    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase):
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            expanded = [f"{parent}{dot}{shard}" for shard in shards]
            if isinstance(module.quant_method, UnquantizedLinearMethod):
                bf16_linears.update(expanded)
            elif hasattr(module, "weight") and module.weight.dtype == MXFP8_VALUE_DTYPE:
                mxfp8_linears.update(expanded)
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):
            mxfp4_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp4_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif (
            hasattr(module, "w13_weight")
            and module.w13_weight.dtype == MXFP8_VALUE_DTYPE
        ):
            mxfp8_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp8_moe_prefixes.add(name.removesuffix("routed_experts"))
    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging."""
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()
    already_bf16: set[str] = set()
    pending_bf16_fp8_weights: dict[str, torch.Tensor] = {}
    pending_bf16_scales: dict[str, torch.Tensor] = {}
    abliterator = maybe_create_ml5_abliterator()
    heal_patcher = maybe_create_ml5_heal_patcher()

    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue

        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (
            bool(mxfp8_moe_prefix_tuple) and layer.startswith(mxfp8_moe_prefix_tuple)
        )

        if is_mxfp8_target:
            if leaf == "qscale_act":
                continue
            if leaf == "qscale_weight":
                if layer in pending_bf16:
                    bf16_w = pending_bf16.pop(layer)
                    if abliterator is not None:
                        bf16_w, tensor = abliterator.maybe_apply(layer, bf16_w, tensor)
                    if heal_patcher is not None:
                        bf16_w, tensor = heal_patcher.maybe_apply(layer, bf16_w, tensor)
                    qweight, qscale = quantize_weight_to_mxfp8(bf16_w, tensor)
                    yield f"{layer}.weight", qweight
                    yield f"{layer}.weight_scale", qscale
                elif layer in already_fp8:
                    already_fp8.remove(layer)
                    yield f"{layer}.weight_scale", mxfp8_scale_exponents(tensor)
                else:
                    pending_scales[layer] = (
                        mxfp8_scale_exponents(tensor).detach().to("cpu", copy=True)
                    )
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    yield mapped_name, tensor
                    if layer in pending_scales:
                        yield f"{layer}.weight_scale", pending_scales.pop(layer)
                    else:
                        already_fp8.add(layer)
                else:
                    if layer in pending_scales:
                        scale = pending_scales.pop(layer)
                        if abliterator is not None:
                            tensor, scale = abliterator.maybe_apply(
                                layer, tensor, scale
                            )
                        if heal_patcher is not None:
                            tensor, scale = heal_patcher.maybe_apply(
                                layer, tensor, scale
                            )
                        qweight, qscale = quantize_weight_to_mxfp8(tensor, scale)
                        yield mapped_name, qweight
                        yield f"{layer}.weight_scale", qscale
                    else:
                        pending_bf16[layer] = tensor.detach().to("cpu", copy=True)
                continue
            yield mapped_name, tensor
            continue

        is_mxfp4_moe_target = bool(mxfp4_moe_prefix_tuple) and layer.startswith(
            mxfp4_moe_prefix_tuple
        )
        if is_mxfp4_moe_target:
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            if os.getenv("VLLM_ML5_EXPERT_SLAB_DIRS", "").strip():
                continue
            yield mapped_name, tensor
            continue

        if layer in bf16_linears:
            if leaf == "qscale_act":
                continue
            if leaf in ("qscale_weight", "weight_scale"):
                if layer in already_bf16:
                    continue
                if layer in pending_bf16_fp8_weights:
                    fp8_w = pending_bf16_fp8_weights.pop(layer)
                    yield (
                        f"{layer}.weight",
                        dequantize_fp8_weight_to_bf16(fp8_w, tensor),
                    )
                else:
                    pending_bf16_scales[layer] = tensor.detach().to("cpu", copy=True)
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    if layer in pending_bf16_scales:
                        scale = pending_bf16_scales.pop(layer)
                        yield (
                            f"{layer}.weight",
                            dequantize_fp8_weight_to_bf16(tensor, scale),
                        )
                    else:
                        pending_bf16_fp8_weights[layer] = tensor.detach().to(
                            "cpu", copy=True
                        )
                    continue
                pending_bf16_scales.pop(layer, None)
                already_bf16.add(layer)
                if abliterator is not None:
                    tensor, _ = abliterator.maybe_apply(layer, tensor, None)
                if heal_patcher is not None:
                    tensor, _ = heal_patcher.maybe_apply(layer, tensor, None)
                yield mapped_name, tensor
                continue

        yield mapped_name, tensor

    assert not pending_bf16, (
        f"MXFP8 target layers missing qscale_weight: {sorted(pending_bf16)[:8]}"
    )
    assert not pending_scales, (
        f"MXFP8 qscale_weight missing paired weight: {sorted(pending_scales)[:8]}"
    )
    assert not pending_bf16_fp8_weights, (
        f"Unpaired FP8 weights on BF16 layers: {sorted(pending_bf16_fp8_weights)[:8]}"
    )
    if abliterator is not None:
        abliterator.log_summary()
    if heal_patcher is not None:
        heal_patcher.log_summary()


class MistralLarge5ForCausalLM(
    nn.Module,
    MistralLarge5HybridState,
    SupportsPP,
    SupportsEagle3,
    MixtureOfExperts,
):
    """vLLM-native text CausalLM for Mistral Large 5."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "w_decay_beta": ["w_decay", "w_beta"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        _idx_topk_env = os.getenv("VLLM_ML5_INDEX_TOPK", "").strip()
        if _idx_topk_env:
            _idx_topk_val = int(_idx_topk_env)
            if _idx_topk_val > 0 and getattr(config, "index_topk", None) is not None:
                config.index_topk = _idx_topk_val
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MistralLarge5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, MistralLarge5DecoderLayer) and isinstance(
                layer.mlp, MistralLatentMoE
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = int(getattr(self.config, "n_group", 1))
        self.num_shared_experts = int(getattr(self.config, "n_shared_experts", 0))
        if example_moe is not None:
            moe_cfg = example_moe.experts.moe_config
            num_experts = int(getattr(self.config, "n_routed_experts", 0))
            redundant = int(
                getattr(
                    example_moe.experts.expert_map_manager,
                    "num_redundant_experts",
                    0,
                )
            )
            self.num_routed_experts = num_experts
            self.num_logical_experts = num_experts
            self.num_physical_experts = moe_cfg.num_experts
            self.num_local_physical_experts = moe_cfg.num_local_experts
            self.num_redundant_experts = redundant
        else:
            self.num_routed_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_redundant_experts = 0

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.moe_config.num_local_experts = num_local_physical_experts
            layer.moe_config.num_experts = num_physical_experts
            layer.expert_map_manager.num_redundant_experts = self.num_redundant_experts
            layer.update_expert_map()

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return (1, 11, 20, 30, 40)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for idx, spec in enumerate(self.model.layer_specs):
            attn = f"model.layers.{idx}.self_attn"
            if spec.is_linear_attention:
                stacked[f"{attn}.wq."] = (f"{attn}.wqkv_gate.", 0)
                stacked[f"{attn}.wk."] = (f"{attn}.wqkv_gate.", 1)
                stacked[f"{attn}.wv."] = (f"{attn}.wqkv_gate.", 2)
                stacked[f"{attn}.wo_gate."] = (f"{attn}.wqkv_gate.", 3)
                stacked[f"{attn}.w_decay."] = (f"{attn}.w_decay_beta.", 0)
                stacked[f"{attn}.w_beta."] = (f"{attn}.w_decay_beta.", 1)
                stacked[f"{attn}.q_conv1d."] = (f"{attn}.conv1d.", 0)
                stacked[f"{attn}.k_conv1d."] = (f"{attn}.conv1d.", 1)
                stacked[f"{attn}.v_conv1d."] = (f"{attn}.conv1d.", 2)
            else:
                stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
                stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
                stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
                stacked[f"{attn}.indexer.wk."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    0,
                )
                stacked[f"{attn}.indexer.weights_proj."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    1,
                )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_ml5_weight_name(raw_name, sublayer_blocks),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class MistralLarge5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    MistralLarge5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `MistralLarge5ForCausalLM`."""

    language_model: MistralLarge5ForCausalLM

    _trainer_vision_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"(^|\.)image_tokens_fake_quantizer(\.|$)"): None
        },
        orig_to_new_substr={
            "vision_language_projection.0.": "vision_language_adapter.w_in.",
            "vision_language_projection.2": "vision_language_adapter.w_out",
        },
        orig_to_new_prefix={"mm_embeddings.": "", "mtp_": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.vision_language_adapter, VisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh"
                if getattr(
                    self.config.vision_config,
                    "projector_gelu_tanh_approximate",
                    False,
                )
                else "none"
            )
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                vllm_config.model_config.hf_text_config.rms_norm_eps
            )
        self._sync_moe_metadata_from_language_model()

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        self.expert_weights = lm.expert_weights
        self.moe_layers = lm.moe_layers
        self.num_moe_layers = lm.num_moe_layers
        self.num_expert_groups = lm.num_expert_groups
        self.num_shared_experts = lm.num_shared_experts
        self.num_routed_experts = lm.num_routed_experts
        self.num_logical_experts = lm.num_logical_experts
        self.num_physical_experts = lm.num_physical_experts
        self.num_local_physical_experts = lm.num_local_physical_experts
        self.num_redundant_experts = lm.num_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.language_model.set_eplb_state(
            expert_load_view, logical_to_physical_map, logical_replica_count
        )
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self._sync_moe_metadata_from_language_model()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))
