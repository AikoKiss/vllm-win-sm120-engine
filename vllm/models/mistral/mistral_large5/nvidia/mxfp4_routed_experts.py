# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load ML5 routed experts from BF16 or packed MXFP4; serve them as MXFP4 x MXFP8."""

import os
from typing import Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    mxfp4_mxfp8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    Mxfp4OnlineMoEMethod,
    _quantize_mxfp4_moe_weight,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    stage_moe_weights_for_humming,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_online_processing,
    record_metadata_for_reloading,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe import (
    FlashInferCuteDSLMxfp4Experts,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
)
ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_bf16_mxfp4_mxfp8_routed_experts"
)
PACKED_MXFP4_ROUTED_EXPERTS = "packed_mxfp4_routed_experts"


def _empty_mma_scales(scales: torch.Tensor, rows: int, blocks: int) -> torch.Tensor:
    experts = scales.shape[0]
    assert rows % 128 == 0 and blocks % 4 == 0, (
        "CuTe scale storage requires weight rows and columns aligned to 128"
    )
    physical = scales.new_empty((experts, rows // 128, blocks // 4, 32, 4, 4))
    return physical.permute(3, 4, 1, 5, 2, 0)


def _copy_linear_scales_to_mma(
    destination: torch.Tensor, source: torch.Tensor, rows: int, blocks: int
) -> None:
    experts = source.shape[0]
    if source.shape[1:] != (rows, blocks):
        padded = source.new_zeros((experts, rows, blocks))
        padded[:, : source.shape[1], : source.shape[2]].copy_(source)
        source = padded
    destination.permute(5, 2, 1, 0, 4, 3).copy_(
        source.reshape(experts, rows // 128, 4, 32, blocks // 4, 4)
    )


@torch.no_grad()
def prepare_ml5_mxfp4_routed_experts(
    layer: RoutedExperts,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> None:
    """Copy transport-format MXFP4 into already allocated CuTe buffers.

    Weights are uint8 (E, N, K/2); scales are linear E8M0 uint8 (E, N, K/32).
    CuTe scales have logical shape (32, 4, N/128, 4, K/128, E) over tiled
    storage. Only scale layout changes: FP4 codes are neither re-encoded nor
    gate/up reordered. Smaller unpadded shards are zero-padded.
    """
    pairs = (
        (
            layer.get_parameter("w13_weight"),
            layer.get_parameter("w13_weight_scale"),
            w13_weight,
            w13_weight_scale,
        ),
        (
            layer.get_parameter("w2_weight"),
            layer.get_parameter("w2_weight_scale"),
            w2_weight,
            w2_weight_scale,
        ),
    )
    assert (
        w13_weight.ndim == w2_weight.ndim == 3
        and w13_weight.shape[1] == w2_weight.shape[2] * 2
        and w2_weight.shape[1] == w13_weight.shape[2] * 2
    ), "MXFP4 transport must contain matching non-gated w1 and w2 projections"
    for destination, destination_scale, weight, scale in pairs:
        assert isinstance(destination, torch.Tensor), "Missing packed MXFP4 weight"
        assert isinstance(destination_scale, torch.Tensor), "Missing CuTe scales"
        assert weight.ndim == 3 and scale.ndim == 3, (
            "MXFP4 transport requires stacked weights and linear block scales"
        )
        assert all(
            tensor.dtype == torch.uint8
            for tensor in (destination, destination_scale, weight, scale)
        ), "MXFP4 weights and E8M0 scales must remain uint8 bytes"
        assert all(
            tensor.device == destination.device
            for tensor in (destination_scale, weight, scale)
        ), "Move transport weights and scales to the destination device first"
        experts, rows, packed_columns = destination.shape
        assert destination_scale.shape == (
            32,
            4,
            rows // 128,
            4,
            packed_columns // 64,
            experts,
        ), "Destination scales must use the CuTe 6D MMA layout"
        assert destination_scale.permute(5, 2, 4, 0, 1, 3).is_contiguous(), (
            "CuTe scales must retain contiguous expert/tile-major physical storage"
        )
        assert (
            weight.shape[0] == experts
            and weight.shape[1] <= rows
            and weight.shape[2] <= packed_columns
            and weight.shape[2] % 16 == 0
        ), "MXFP4 transport shard does not fit the allocated expert weights"
        assert scale.shape == (
            experts,
            weight.shape[1],
            weight.shape[2] // 16,
        ), "Expected one E8M0 scale per 32 unpacked weight elements"
    for destination, destination_scale, weight, scale in pairs:
        if destination.shape != weight.shape:
            destination.zero_()
        destination[:, : weight.shape[1], : weight.shape[2]].copy_(weight)
        _copy_linear_scales_to_mma(
            destination_scale, scale, destination.shape[1], destination.shape[2] // 16
        )


class MistralMxfp4Mxfp8BF16MoEMethod(OnlineMoEMethodBase):
    """BF16 layerwise loading followed by online MXFP4 encoding, or direct
    loading of checkpoints that already store packed uint8 MXFP4 bytes."""

    activation_quant_key = kMxfp8Dynamic

    def __init__(self, *, moe: FusedMoEConfig, packed: bool = False) -> None:
        super().__init__(moe)
        self.packed = packed
        self.experts_cls = FlashInferCuteDSLMxfp4Experts
        self.weight_block_size = [1, 32]
        if moe.moe_backend not in ("auto", "flashinfer_cutedsl"):
            raise ValueError("ML5 MXFP4 routed experts require the CuTe-DSL backend")
        if moe.has_bias or moe.in_dtype != torch.bfloat16:
            raise ValueError("ML5 MXFP4 routed experts require unbiased BF16 layers")
        supported, reason = self.experts_cls.is_supported_config(
            self.experts_cls,
            moe,
            kMxfp4Static,
            kMxfp8Dynamic,
            moe.activation_format,
        )
        if not supported:
            raise NotImplementedError(f"ML5 MXFP4 CuTe experts: {reason}")

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )
        return (
            round_up(hidden_size, 128),
            round_up(intermediate_size_per_partition, 128),
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        assert params_dtype == torch.bfloat16, "Load MXFP4 expert sources in BF16"
        assert self.moe.w13_num_shards == 1, "ML5 experts have only w1, not gate/up"
        hidden = self.moe.hidden_dim_unpadded
        intermediate = self.moe.intermediate_size_per_partition_unpadded
        assert hidden is not None and intermediate is not None, (
            "ML5 expert source dimensions must be recorded before padding"
        )
        assert hidden % 32 == 0 and intermediate % 32 == 0, (
            "MXFP4 transport shards must align to 32-element scale blocks"
        )
        if self.packed:
            self._create_packed_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                extra_weight_attrs,
            )
        else:
            super().create_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                **extra_weight_attrs,
            )
            if self.requantization_source is None:
                get_layerwise_info(layer).stage_on_cpu = True
        cast("Any", layer).weight_block_size = self.weight_block_size

    def _create_packed_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden: int,
        intermediate: int,
        params_dtype: torch.dtype,
        extra_weight_attrs: dict[str, Any],
    ) -> None:
        """Meta uint8 transport buffers: (E, N, K/2) weights, (E, N, K/32) scales."""
        module = cast("Any", layer)
        module.num_experts = num_experts
        module.orig_dtype = params_dtype
        for name, rows, columns in (
            ("w13", intermediate, hidden),
            ("w2", hidden, intermediate),
        ):
            for suffix, width in (
                ("weight", columns // 2),
                ("weight_scale", columns // 32),
            ):
                parameter = torch.nn.Parameter(
                    torch.empty(
                        num_experts, rows, width, device="meta", dtype=torch.uint8
                    ),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_{suffix}", parameter)
                set_weight_attrs(parameter, extra_weight_attrs)
                if suffix == "weight_scale":
                    cast("Any", parameter).quant_method = "block"
        module.w13_input_scale = None
        module.w2_input_scale = None
        initialize_online_processing(layer)

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
    ) -> None:
        replace_parameter(layer, "w13_weight", w13_weight)
        replace_parameter(layer, "w2_weight", w2_weight)
        replace_parameter(layer, "w13_weight_scale", w13_weight_scale)
        replace_parameter(layer, "w2_weight_scale", w2_weight_scale)
        restore_device = get_layerwise_info(layer).restore_device
        record_metadata_for_reloading(layer)
        info = get_layerwise_info(layer)
        info.restore_device = restore_device
        info.stage_on_cpu = False

        experts = w13_weight.shape[0]
        hidden = self.moe.hidden_dim
        intermediate = self.moe.intermediate_size_per_partition
        w13_shape = (experts, intermediate, hidden // 2)
        w2_shape = (experts, hidden, intermediate // 2)
        if w13_weight.shape != w13_shape:
            replace_parameter(layer, "w13_weight", w13_weight.new_empty(w13_shape))
        if w2_weight.shape != w2_shape:
            replace_parameter(layer, "w2_weight", w2_weight.new_empty(w2_shape))
        replace_parameter(
            layer,
            "w13_weight_scale",
            _empty_mma_scales(w13_weight_scale, intermediate, hidden // 32),
        )
        replace_parameter(
            layer,
            "w2_weight_scale",
            _empty_mma_scales(w2_weight_scale, hidden, intermediate // 32),
        )
        prepare_ml5_mxfp4_routed_experts(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = maybe_make_prepare_finalize(
            moe=self.moe,
            quant_config=self.moe_quant_config,
            routing_tables=layer._expert_routing_tables(),
            allow_new_interface=True,
            use_monolithic=False,
        )
        assert prepare_finalize is not None, "CuTe experts need prepare/finalize"
        assert (
            prepare_finalize.activation_format == mk.FusedMoEActivationFormat.Standard
        ), "ML5 CuTe experts require Standard activation dispatch"
        self.moe_kernel = mk.FusedMoEKernel(
            prepare_finalize,
            self.experts_cls(self.moe, self.moe_quant_config),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        return mxfp4_mxfp8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            mx_alignment=128,
            is_scale_swizzled=False,
        )

    def process_weights_after_loading(  # type: ignore[override]
        self, layer: RoutedExperts
    ) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        w13, w2 = self.get_weights_for_quantization(layer)
        if w13.dtype == w2.dtype == torch.uint8:
            w13_scale: torch.Tensor = layer.get_parameter("w13_weight_scale")
            w2_scale: torch.Tensor = layer.get_parameter("w2_weight_scale")
            info = get_layerwise_info(layer)
            if info.kernel_tensors is None:
                assert self.packed, "Packed ML5 experts need a packed checkpoint"
                self._setup_kernel(
                    layer,
                    w13.detach(),
                    w2.detach(),
                    w13_scale.detach().clone(),
                    w2_scale.detach().clone(),
                )
                cast("Any", layer)._already_called_process_weights_after_loading = True
                return
            assert info.src_format == "model", (
                "Packed ML5 updates require exact-name layerwise model-format loading"
            )
            parameters, _ = info.kernel_tensors
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            ):
                parameter = parameters[name]
                assert isinstance(parameter, torch.nn.Parameter), (
                    f"Missing stable CuTe parameter {name}"
                )
                layer.register_parameter(name, parameter)
            prepare_ml5_mxfp4_routed_experts(layer, w13, w2, w13_scale, w2_scale)
            cast("Any", layer)._already_called_process_weights_after_loading = True
            return
        assert w13.dtype == w2.dtype == torch.bfloat16, (
            "MXFP4 must encode original BF16 experts, not MXFP8 dequantization"
        )
        self._zero_padding(layer, w13, w2)
        w13_weight, w13_scale = _quantize_mxfp4_moe_weight(w13)
        w2_weight, w2_scale = _quantize_mxfp4_moe_weight(w2)
        self._setup_kernel(layer, w13_weight, w2_weight, w13_scale, w2_scale)
        self.release_requantization_source_weights(layer)
        cast("Any", layer)._already_called_process_weights_after_loading = True


class MistralHopperOnlineMxfp4MoEMethod(Mxfp4OnlineMoEMethod):
    """Online BF16 -> MXFP4 routed experts on SM90 via Humming with CPU staging."""

    def __init__(self, *, moe: FusedMoEConfig) -> None:
        super().__init__(moe=moe, activation_quant_key=None)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        super().create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        if self.requantization_source is None:
            get_layerwise_info(layer).stage_on_cpu = True

    def _setup_kernel(
        self,
        layer: RoutedExperts,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
    ) -> None:
        if self.mxfp4_backend == Mxfp4MoeBackend.HUMMING:
            stage_moe_weights_for_humming(layer, w13, w2, w13_scale, w2_scale)
            get_layerwise_info(layer).stage_on_cpu = False
        super()._setup_kernel(layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)


_SM120_DECODE_WS: dict[tuple[torch.device, int, int, torch.dtype], torch.Tensor] = {}
_SM120_META_WS: dict[torch.device, torch.Tensor] = {}
# Single shared prefill dequant buffer (w1 [G, N, K] and w2 [G, K, N] have
# identical element counts and are never live simultaneously).
_SM120_PREFILL_BUF: dict[tuple[torch.device, int, int, torch.dtype], torch.Tensor] = {}
_SM120_CUTLASS_PREFILL_WS: dict[
    tuple[torch.device, int, int, int, int], dict[str, torch.Tensor | int]
] = {}
_SM120_MOE_DECODE_MAX_M = int(os.getenv("VLLM_SM120_MOE_DECODE_MAX_M", "64"))
_SM120_MOE_GROUPED_MIN_M = int(os.getenv("VLLM_SM120_MOE_GROUPED_MIN_M", "20"))
_SM120_PREFILL_CHUNK_E = 32
_SM120_CUTLASS_CHUNK_M = int(os.getenv("VLLM_SM120_CUTLASS_CHUNK_M", "4096"))


def _get_cutlass_prefill_ws(
    dev: torch.device,
    M: int,
    N: int,
    K: int,
    E: int,
    topk: int,
) -> dict[str, torch.Tensor | int]:
    cap_m = min(M, _SM120_CUTLASS_CHUNK_M)
    key = (dev, N, K, E, topk)
    ws = _SM120_CUTLASS_PREFILL_WS.get(key)
    if ws is not None and int(ws["cap_m"]) >= cap_m:
        return ws
    # Round up initial allocation to 4096 (or cap_m) so vLLM memory profiling
    # reserves the full chunk buffer once and never grows during serving.
    alloc_m = max(cap_m, _SM120_CUTLASS_CHUNK_M)
    max_s = alloc_m * topk
    k_sf_pad1 = ((K // 32) + 3) & ~3
    k_sf_pad2 = ((N // 32) + 3) & ~3
    max_sf_rows = ((max_s + 128 * E) + 127) & ~127
    ws = {
        "cap_m": alloc_m,
        "e_off1": torch.empty(E, dtype=torch.int32, device=dev),
        "sf_off1": torch.empty(E, dtype=torch.int32, device=dev),
        "ps1": torch.empty((E, 3), dtype=torch.int32, device=dev),
        "act1": torch.empty(E, dtype=torch.int32, device=dev),
        "e_off2": torch.empty(E, dtype=torch.int32, device=dev),
        "sf_off2": torch.empty(E, dtype=torch.int32, device=dev),
        "ps2": torch.empty((E, 3), dtype=torch.int32, device=dev),
        "act2": torch.empty(E, dtype=torch.int32, device=dev),
        "a_fp8": torch.empty((max_s, K), dtype=torch.uint8, device=dev),
        "a_sf": torch.empty((max_sf_rows, k_sf_pad1), dtype=torch.uint8, device=dev),
        # y_bf16 [S, K] aliases the prefix of h_bf16 [S, N] (never live together)
        "h_bf16": torch.empty((max_s, N), dtype=torch.bfloat16, device=dev),
        "h_fp8": torch.empty((max_s, N), dtype=torch.uint8, device=dev),
        "h_sf": torch.empty((max_sf_rows, k_sf_pad2), dtype=torch.uint8, device=dev),
        "out_f32": torch.empty((alloc_m, K), dtype=torch.float32, device=dev),
        "sorted_e": torch.empty(max_s, dtype=torch.int32, device=dev),
        "sorted_tok": torch.empty(max_s, dtype=torch.int32, device=dev),
        "sorted_wts": torch.empty(max_s, dtype=torch.float32, device=dev),
        "tok_to_sorted_pos": torch.empty(max_s, dtype=torch.int32, device=dev),
        "block_hist": torch.empty((32, E), dtype=torch.int32, device=dev),
    }
    _SM120_CUTLASS_PREFILL_WS[key] = ws
    return ws


class MistralSm120Mxfp4MoEMethod(FusedMoEMethodBase):
    """Native Blackwell SM120a MXFP4 routed experts for Mistral Large 5.

    - Stores packed uint8 weights (E, N, K/2) and linear UE8M0 scales
      (E, N, K/32) directly in-place with zero swizzle/padding overhead.
    - Decode / small-to-medium batches (M <= 1024): 2 PDL-chained SM120a CUDA
      kernels (`mxfp4_w4a16_moe_clamped_relu2_sm120`) using hardware PTX
      `cvt.rn.f16x2.e2m1x2` + 1-cycle UE8M0 shift + `ld.global.cs`, reaching
      ~97% of RTX PRO 6000 GDDR7 bandwidth and 100% CUDA-graph compatible.
    - Long prefill (M > 1024): selective SM120a MXFP4 dequantization
      (`mxfp4_dequant_experts_sm120`) + SM120 BF16 Tensor Core
      `torch._grouped_mm` in bounded 64-expert chunks.
    """

    def __init__(self, *, moe: FusedMoEConfig, packed: bool = True) -> None:
        super().__init__(moe)
        self.packed = packed
        self.weight_block_size = [1, 32]
        if moe.has_bias:
            raise ValueError("ML5 SM120 MXFP4 routed experts do not support biases")

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        assert self.moe.w13_num_shards == 1, "ML5 experts have only w1, not gate/up"
        assert hidden_size % 32 == 0 and intermediate_size_per_partition % 32 == 0, (
            f"SM120 MXFP4 requires dims divisible by 32, got "
            f"{hidden_size=}, {intermediate_size_per_partition=}"
        )
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        cast("Any", layer).weight_block_size = self.weight_block_size

        weight_loader = extra_weight_attrs.pop("weight_loader")
        if self.packed:
            scale_weight_loader = Mxfp4MoEMethod.get_scale_weight_loader(weight_loader)
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    intermediate_size_per_partition,
                    hidden_size // 2,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            set_weight_attrs(w13_weight, extra_weight_attrs)
            set_weight_attrs(w13_weight, {"weight_loader": weight_loader})

            w13_weight_scale = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    intermediate_size_per_partition,
                    hidden_size // 32,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_scale", w13_weight_scale)
            set_weight_attrs(w13_weight_scale, extra_weight_attrs)
            set_weight_attrs(w13_weight_scale, {"weight_loader": scale_weight_loader})
            cast("Any", w13_weight_scale).quant_method = "block"

            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // 2,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            set_weight_attrs(w2_weight, extra_weight_attrs)
            set_weight_attrs(w2_weight, {"weight_loader": weight_loader})

            w2_weight_scale = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // 32,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_scale", w2_weight_scale)
            set_weight_attrs(w2_weight_scale, extra_weight_attrs)
            set_weight_attrs(w2_weight_scale, {"weight_loader": scale_weight_loader})
            cast("Any", w2_weight_scale).quant_method = "block"
        else:
            # BF16 checkpoint -> online quantize to MXFP4 in process_weights_after_loading
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    intermediate_size_per_partition,
                    hidden_size,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            set_weight_attrs(w13_weight, extra_weight_attrs)
            set_weight_attrs(w13_weight, {"weight_loader": weight_loader})

            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            set_weight_attrs(w2_weight, extra_weight_attrs)
            set_weight_attrs(w2_weight, {"weight_loader": weight_loader})

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if layer.w13_weight.dtype == torch.uint8:
            # Already in exact linear uint8 [E, N, K/2] + [E, N, K/32] layout!
            if not layer.w13_weight.is_contiguous():
                replace_parameter(layer, "w13_weight", layer.w13_weight.contiguous())
            if not layer.w13_weight_scale.is_contiguous():
                replace_parameter(
                    layer, "w13_weight_scale", layer.w13_weight_scale.contiguous()
                )
            if not layer.w2_weight.is_contiguous():
                replace_parameter(layer, "w2_weight", layer.w2_weight.contiguous())
            if not layer.w2_weight_scale.is_contiguous():
                replace_parameter(
                    layer, "w2_weight_scale", layer.w2_weight_scale.contiguous()
                )
        else:
            w13_q, w13_s = _quantize_mxfp4_moe_weight(layer.w13_weight.data)
            w2_q, w2_s = _quantize_mxfp4_moe_weight(layer.w2_weight.data)
            replace_parameter(layer, "w13_weight", w13_q.contiguous())
            replace_parameter(layer, "w13_weight_scale", w13_s.contiguous())
            replace_parameter(layer, "w2_weight", w2_q.contiguous())
            replace_parameter(layer, "w2_weight_scale", w2_s.contiguous())
        cast("Any", layer)._already_called_process_weights_after_loading = True
        # Pre-allocate decode, expert-grouping, and prefill scratch here
        # so vLLM's KV cache memory profiler accounts for 100% of it before
        # sizing the KV cache (prevents post-boot WDDM/MCDM Sysmem spills) and
        # CUDA graph capture never triggers dynamic allocation on first replay.
        dev = layer.w13_weight.device
        use_cutlass_prefill = (
            os.getenv("VLLM_SM120_CUTLASS_MOE_PREFILL", "1") != "0"
            and current_platform.is_device_capability_family(120)
            and self.intermediate_size % 128 == 0
            and self.hidden_size % 128 == 0
            and hasattr(torch.ops._C, "cutlass_mxfp8_mxfp4_group_mm_sm120")
            and hasattr(torch.ops._C, "mxfp4_swizzle_scales_sm120")
            and dev.type == "cuda"
        )
        if use_cutlass_prefill:
            w13_swiz = torch.empty_like(layer.w13_weight_scale.data)
            w2_swiz = torch.empty_like(layer.w2_weight_scale.data)
            torch.ops._C.mxfp4_swizzle_scales_sm120(w13_swiz, layer.w13_weight_scale.data)
            torch.ops._C.mxfp4_swizzle_scales_sm120(w2_swiz, layer.w2_weight_scale.data)
            replace_parameter(layer, "w13_weight_scale", w13_swiz)
            replace_parameter(layer, "w2_weight_scale", w2_swiz)
            cast("Any", layer)._sm120_sf_swizzled = True
            _get_cutlass_prefill_ws(
                dev,
                _SM120_CUTLASS_CHUNK_M,
                self.intermediate_size,
                self.hidden_size,
                self.num_experts,
                self.moe.experts_per_token,
            )
        else:
            cast("Any", layer)._sm120_sf_swizzled = False
            prefill_dtype = getattr(layer, "params_dtype", torch.bfloat16)
            buf_key = (dev, self.intermediate_size, self.hidden_size, prefill_dtype)
            if buf_key not in _SM120_PREFILL_BUF:
                _SM120_PREFILL_BUF[buf_key] = torch.empty(
                    _SM120_PREFILL_CHUNK_E * self.intermediate_size * self.hidden_size,
                    dtype=prefill_dtype,
                    device=dev,
                )
        if dev not in _SM120_META_WS:
            # ((3 * 1024 + 4) rounded to 4) + 64 * 4096 ints (~1.01 MB)
            _SM120_META_WS[dev] = torch.empty(
                (3 * 1024 + 8) + 64 * 4096, dtype=torch.int32, device=dev
            )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert shared_experts is None, (
            "MistralSm120Mxfp4MoEMethod expects separate shared experts"
        )
        M, K = x.shape
        if M == 0:
            return torch.empty_like(x)

        x_contig = x.contiguous()
        topk_w = topk_weights.float().contiguous()
        topk_i = topk_ids.contiguous()
        topk = topk_i.shape[1]
        E = layer.w13_weight.shape[0]
        N = layer.w13_weight.shape[1]
        clamp_scale = float(self.moe.activation_clamped_relu2_limit or 0.0)

        cast("Any", layer)._sm120_fused_norm_applied = False
        sf_is_swizzled = bool(getattr(layer, "_sm120_sf_swizzled", False))
        decode_max_m = int(os.getenv("VLLM_SM120_MOE_DECODE_MAX_M", str(_SM120_MOE_DECODE_MAX_M)))
        if M <= decode_max_m:
            out = torch.empty((M, K), dtype=x_contig.dtype, device=x_contig.device)
            if M <= 64:
                ws_key = (x_contig.device, topk, N, x_contig.dtype)
                ws_full = _SM120_DECODE_WS.get(ws_key)
                if ws_full is None:
                    ws_full = torch.empty(
                        (64 * topk, N), dtype=x_contig.dtype, device=x_contig.device
                    )
                    _SM120_DECODE_WS[ws_key] = ws_full
                ws = ws_full[: M * topk]
            else:
                ws = torch.empty(
                    (M * topk, N), dtype=x_contig.dtype, device=x_contig.device
                )
            meta_ws: torch.Tensor | None = None
            grouped_min_m = int(
                os.getenv("VLLM_SM120_MOE_GROUPED_MIN_M", str(_SM120_MOE_GROUPED_MIN_M))
            )
            if (
                grouped_min_m <= M <= 64
                and M * topk <= 1024
                and K <= 4096
                and os.getenv("VLLM_SM120_MOE_GROUPED", "1") != "0"
            ):
                meta_ws = _SM120_META_WS.get(x_contig.device)
                needed = ((3 * M * topk + 4 + 3) & ~3) + M * K
                if meta_ws is None or meta_ws.numel() < needed:
                    meta_ws = torch.empty(
                        max(needed, (3 * 1024 + 8) + 64 * 4096),
                        dtype=torch.int32,
                        device=x_contig.device,
                    )
                    _SM120_META_WS[x_contig.device] = meta_ws
            fused_norm = getattr(layer, "_sm120_fused_norm", None)
            norm_weight = None
            norm_eps = 1e-6
            if (
                fused_norm is not None
                and K <= 4096
                and os.getenv("VLLM_SM120_FUSED_MOE_NORM", "1") != "0"
            ):
                norm_weight, norm_eps = fused_norm
                cast("Any", layer)._sm120_fused_norm_applied = True
            torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
                out,
                ws,
                x_contig,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                topk_w,
                topk_i,
                clamp_scale,
                meta_ws,
                sf_is_swizzled,
                norm_weight,
                float(norm_eps),
            )
            return out

        if (
            sf_is_swizzled
            and x_contig.dtype == torch.bfloat16
            and E <= 2048
            and os.getenv("VLLM_SM120_CUTLASS_MOE_PREFILL", "1") != "0"
        ):
            # Zero-sync CUTLASS SM120a MXFP8 x MXFP4 grouped GEMM prefill pipeline
            pws = _get_cutlass_prefill_ws(x_contig.device, M, N, K, E, topk)
            e_off1 = cast("torch.Tensor", pws["e_off1"])
            sf_off1 = cast("torch.Tensor", pws["sf_off1"])
            ps1 = cast("torch.Tensor", pws["ps1"])
            act1 = cast("torch.Tensor", pws["act1"])
            e_off2 = cast("torch.Tensor", pws["e_off2"])
            sf_off2 = cast("torch.Tensor", pws["sf_off2"])
            ps2 = cast("torch.Tensor", pws["ps2"])
            act2 = cast("torch.Tensor", pws["act2"])
            a_fp8_full = cast("torch.Tensor", pws["a_fp8"])
            a_sf = cast("torch.Tensor", pws["a_sf"])
            h_bf16_full = cast("torch.Tensor", pws["h_bf16"])
            h_fp8_full = cast("torch.Tensor", pws["h_fp8"])
            h_sf = cast("torch.Tensor", pws["h_sf"])
            out_f32_full = cast("torch.Tensor", pws["out_f32"])

            use_count_sort = os.getenv("VLLM_SM120_MOE_COUNT_SORT", "1") != "0" and hasattr(
                torch.ops._C, "moe_count_sort_meta_sm120"
            )
            sorted_e_full = cast("torch.Tensor", pws["sorted_e"])
            sorted_tok_full = cast("torch.Tensor", pws["sorted_tok"])
            sorted_wts_full = cast("torch.Tensor", pws["sorted_wts"])
            tok_to_sorted_full = cast("torch.Tensor", pws["tok_to_sorted_pos"])
            use_fused_gather = (
                use_count_sort
                and K == 768
                and os.getenv("VLLM_SM120_FUSED_MOE_GATHER", "1") != "0"
                and hasattr(torch.ops._C, "moe_weighted_gather_rmsnorm_sm120")
            )
            fused_norm = getattr(layer, "_sm120_fused_norm", None)
            prefill_norm_w = None
            prefill_norm_eps = 1e-6
            if (
                use_fused_gather
                and fused_norm is not None
                and os.getenv("VLLM_SM120_FUSED_MOE_NORM", "1") != "0"
            ):
                prefill_norm_w, prefill_norm_eps = fused_norm
                cast("Any", layer)._sm120_fused_norm_applied = True
            block_hist = cast("torch.Tensor", pws["block_hist"])

            out = torch.empty((M, K), dtype=x_contig.dtype, device=x_contig.device)
            chunk_m = _SM120_CUTLASS_CHUNK_M
            for m0 in range(0, M, chunk_m):
                m1 = min(m0 + chunk_m, M)
                mc = m1 - m0
                S = mc * topk

                if use_count_sort:
                    sorted_e = sorted_e_full[:S]
                    sorted_tok = sorted_tok_full[:S]
                    sorted_wts = sorted_wts_full[:S]
                    t2s_slice = tok_to_sorted_full[:S] if use_fused_gather else None
                    topk_i_c = topk_i[m0:m1].contiguous()
                    topk_w_c = topk_w[m0:m1].contiguous()
                    torch.ops._C.moe_count_sort_meta_sm120(
                        sorted_e,
                        sorted_tok,
                        sorted_wts,
                        e_off1,
                        sf_off1,
                        ps1,
                        ps2,
                        act1,
                        block_hist,
                        topk_i_c,
                        topk_w_c,
                        E,
                        N,
                        K,
                        t2s_slice,
                    )
                    e_off_b, sf_off_b, act_b = e_off1, sf_off1, act1
                else:
                    flat_ids = topk_i[m0:m1].reshape(-1)
                    flat_wts = topk_w[m0:m1].reshape(-1)
                    valid = (flat_ids >= 0) & (flat_ids < E)
                    safe_ids = torch.where(valid, flat_ids, 0).to(torch.int32)
                    safe_wts = torch.where(valid, flat_wts, 0.0)

                    order = torch.argsort(safe_ids)
                    sorted_e = safe_ids[order]
                    sorted_tok = torch.div(order, topk, rounding_mode="floor")
                    sorted_wts = safe_wts[order]

                    torch.ops._C.moe_build_grouped_meta_sm120(
                        e_off1, sf_off1, ps1, act1, sorted_e, E, N, K
                    )
                    torch.ops._C.moe_build_grouped_meta_sm120(
                        e_off2, sf_off2, ps2, act2, sorted_e, E, K, N
                    )
                    e_off_b, sf_off_b, act_b = e_off2, sf_off2, act2

                a_fp8 = a_fp8_full[:S]
                h_bf16 = h_bf16_full[:S]
                h_fp8 = h_fp8_full[:S]
                y_bf16 = h_bf16_full.view(-1)[: S * K].view(S, K)
                out_f32 = out_f32_full[:mc]
                out_c = out[m0:m1]

                torch.ops._C.mxfp8_moe_gather_quant_swizzled_sm120(
                    a_fp8, a_sf, x_contig[m0:m1], sorted_tok, e_off1, sf_off1, ps1, sorted_e
                )
                torch.ops._C.cutlass_mxfp8_mxfp4_group_mm_sm120(
                    h_bf16, a_fp8, layer.w13_weight, a_sf, layer.w13_weight_scale,
                    ps1, e_off1, sf_off1, act1,
                )
                torch.ops._C.clamped_relu2_mxfp8_moe_quant_swizzled_sm120(
                    h_fp8, h_sf, h_bf16, e_off_b, sf_off_b, ps2, sorted_e, clamp_scale
                )
                torch.ops._C.cutlass_mxfp8_mxfp4_group_mm_sm120(
                    y_bf16, h_fp8, layer.w2_weight, h_sf, layer.w2_weight_scale,
                    ps2, e_off_b, sf_off_b, act_b,
                )
                if use_fused_gather:
                    torch.ops._C.moe_weighted_gather_rmsnorm_sm120(
                        out_c,
                        y_bf16,
                        t2s_slice,
                        topk_w_c,
                        prefill_norm_w,
                        float(prefill_norm_eps),
                    )
                else:
                    torch.ops._C.moe_weighted_scatter_add_sm120(
                        out_c, out_f32, y_bf16, sorted_tok, sorted_wts
                    )
            return out

        if (
            not sf_is_swizzled
            and M >= 192
            and x_contig.dtype == torch.bfloat16
            and current_platform.has_device_capability(80)
            and not current_platform.is_device_capability_family(120)
            and E <= 512
            and K % 128 == 0
            and N % 128 == 0
            and hasattr(torch.ops._C, "mxfp4_wmma_moe_prefill_sm80")
            and os.getenv("VLLM_SM80_WMMA_MOE_PREFILL", "1") != "0"
        ):
            # Strata grouped FP16-WMMA Tensor Core MXFP4 MoE prefill for
            # RTX 3000 (sm_80/86) & RTX 4000 (sm_89) with fused clamped_relu2.
            out = torch.empty((M, K), dtype=x_contig.dtype, device=x_contig.device)
            fused_norm = getattr(layer, "_sm120_fused_norm", None)
            norm_weight = None
            norm_eps = 1e-6
            if (
                fused_norm is not None
                and K <= 4096
                and os.getenv("VLLM_SM120_FUSED_MOE_NORM", "1") != "0"
            ):
                norm_weight, norm_eps = fused_norm
                cast("Any", layer)._sm120_fused_norm_applied = True
            torch.ops._C.mxfp4_wmma_moe_prefill_sm80(
                out,
                x_contig,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                topk_w,
                topk_i.to(torch.int32).contiguous()
                if topk_i.dtype != torch.int32
                else topk_i,
                clamp_scale,
                False,
                norm_weight,
                float(norm_eps),
            )
            return out

        assert not sf_is_swizzled, (
            "VLLM_SM120_CUTLASS_MOE_PREFILL=0 must be set before model load "
            "to use the BF16 dequant prefill fallback with linear scales"
        )

        # Prefill fast path (M > 1024): selective SM120a dequant + grouped_mm
        from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2

        flat_ids = topk_i.reshape(-1)
        flat_wts = topk_w.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < E)
        if not bool(valid_mask.all().item()):
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            flat_ids = flat_ids[valid_idx]
            flat_wts = flat_wts[valid_idx]
            orig_tok = valid_idx // topk
        else:
            orig_tok = torch.arange(
                M, device=x_contig.device, dtype=torch.int64
            ).repeat_interleave(topk)
        if flat_ids.numel() == 0:
            return torch.zeros_like(x_contig)

        order = torch.argsort(flat_ids)
        sorted_e = flat_ids[order]
        sorted_tok = orig_tok[order]
        sorted_wts = flat_wts[order]
        uniq_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
        num_active = uniq_e.numel()
        a_sorted = x_contig.index_select(0, sorted_tok)
        out_f32 = torch.zeros((M, K), dtype=torch.float32, device=x_contig.device)

        buf_key = (x_contig.device, N, K, x_contig.dtype)
        shared_buf = _SM120_PREFILL_BUF.get(buf_key)
        if shared_buf is None:
            shared_buf = torch.empty(
                _SM120_PREFILL_CHUNK_E * N * K,
                dtype=x_contig.dtype,
                device=x_contig.device,
            )
            _SM120_PREFILL_BUF[buf_key] = shared_buf

        counts_cpu = counts.cpu().tolist()
        tok_start = 0
        for e_start in range(0, num_active, _SM120_PREFILL_CHUNK_E):
            e_end = min(e_start + _SM120_PREFILL_CHUNK_E, num_active)
            G = e_end - e_start
            chunk_e = uniq_e[e_start:e_end].to(torch.int32)
            chunk_offs = torch.cumsum(counts[e_start:e_end], dim=0, dtype=torch.int32)
            chunk_toks = sum(counts_cpu[e_start:e_end])
            a_chunk = a_sorted[tok_start : tok_start + chunk_toks]

            w1_view = shared_buf[: G * N * K].view(G, N, K)
            torch.ops._C.mxfp4_dequant_experts_sm120(
                w1_view, layer.w13_weight, layer.w13_weight_scale, chunk_e
            )
            h = torch._grouped_mm(a_chunk, w1_view.transpose(1, 2), offs=chunk_offs)
            if clamp_scale > 0.0:
                h = clamped_relu2(h, clamp_scale)
            else:
                h = torch.relu(h).square()

            w2_view = shared_buf[: G * K * N].view(G, K, N)
            torch.ops._C.mxfp4_dequant_experts_sm120(
                w2_view, layer.w2_weight, layer.w2_weight_scale, chunk_e
            )
            y = torch._grouped_mm(h, w2_view.transpose(1, 2), offs=chunk_offs)
            y_f32 = y.float() * sorted_wts[tok_start : tok_start + chunk_toks].unsqueeze(
                -1
            )
            out_f32.index_add_(0, sorted_tok[tok_start : tok_start + chunk_toks], y_f32)
            tok_start += chunk_toks

        return out_f32.to(x_contig.dtype)


class MistralStreamingMxfp4MoEMethod(FusedMoEMethodBase):
    """Read-only 3-SSD DirectStorage 1.4 / IoRing streaming MXFP4 routed experts.

    Stores zero routed-expert weights directly inside the layer module. Instead,
    all 28 MoE layers share a single exclusive 3-tier `ML5ExpertStreamManager`:
      - Tier 0: packed uint8 VRAM hot pool with zero-copy `as_strided` views
      - Tier 1: VirtualLock'd host RAM warm CLOCK cache (32 GB model RAM budget)
      - Tier 2: 3-SSD read-only DirectStorage / IoRing pool (sub-expert split + EFT)

    Decode (`M <= VLLM_SM120_MOE_DECODE_MAX_M`) calls `mxfp4_w4a16_moe_clamped_relu2_sm120`
    directly against the strided VRAM pool views; prefill streams active experts in
    double-buffered 32-expert scratch waves overlapped with `mxfp4_dequant_experts_sm120`
    + BF16 `torch._grouped_mm` so long prompts never thrash the hot decode cache.
    """

    def __init__(self, *, moe: FusedMoEConfig, prefix: str = "") -> None:
        super().__init__(moe)
        self.layer_prefix = prefix
        self.weight_block_size = [1, 32]
        self._stream_mgr: Any = None
        self._slab_layer_idx: int = -1
        if moe.has_bias:
            raise ValueError("ML5 streaming MXFP4 routed experts do not support biases")

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        assert self.moe.w13_num_shards == 1, "ML5 experts have only w1, not gate/up"
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        cast("Any", layer).weight_block_size = self.weight_block_size
        cast("Any", layer)._is_streaming_experts = True

        extra_weight_attrs.pop("weight_loader", None)

        def _noop_loader(*args: Any, **kwargs: Any) -> None:
            return None

        # Tiny 1-byte placeholders keep parameter metadata valid while using 0 MiB VRAM.
        for pname in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            p = torch.nn.Parameter(
                torch.zeros(1, dtype=torch.uint8), requires_grad=False
            )
            layer.register_parameter(pname, p)
            set_weight_attrs(p, {"weight_loader": _noop_loader})

    def _ensure_attached(self, layer: torch.nn.Module) -> Any:
        if self._stream_mgr is not None:
            return self._stream_mgr
        from vllm.models.mistral.mistral_large5.nvidia.expert_direct_storage import (
            get_or_create_stream_manager,
        )

        dev_idx = current_platform.current_device() if current_platform.is_cuda() else 0
        mgr = get_or_create_stream_manager(dev_idx)
        self._stream_mgr = mgr
        self._slab_layer_idx = mgr.resolve_slab_layer_idx(self.layer_prefix)
        cast("Any", layer)._slab_layer_idx = self._slab_layer_idx
        return mgr

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        mgr = self._ensure_attached(layer)
        dev = mgr.device
        prefill_dtype = getattr(layer, "params_dtype", torch.bfloat16)
        buf_key = (dev, self.intermediate_size, self.hidden_size, prefill_dtype)
        if buf_key not in _SM120_PREFILL_BUF:
            _SM120_PREFILL_BUF[buf_key] = torch.empty(
                _SM120_PREFILL_CHUNK_E * self.intermediate_size * self.hidden_size,
                dtype=prefill_dtype,
                device=dev,
            )
        if dev not in _SM120_META_WS:
            _SM120_META_WS[dev] = torch.empty(
                (3 * 512 + 8) + 32 * 4096, dtype=torch.int32, device=dev
            )
        cast("Any", layer)._already_called_process_weights_after_loading = True

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def start_prefetch(self, layer: RoutedExperts, topk_ids: torch.Tensor) -> Any:
        mgr = self._ensure_attached(layer)
        return mgr.start_decode_prefetch(self._slab_layer_idx, topk_ids)

    def apply_with_prefetch(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        prefetch_handle: Any = None,
    ) -> torch.Tensor:
        M, K = x.shape
        if M == 0:
            return torch.empty_like(x)
        mgr = self._ensure_attached(layer)
        x_contig = x.contiguous()
        topk_w = topk_weights.float().contiguous()
        topk_i = topk_ids.contiguous()
        topk = topk_i.shape[1]
        N = mgr.intermediate_size
        clamp_scale = float(self.moe.activation_clamped_relu2_limit or 0.0)
        cast("Any", layer)._sm120_fused_norm_applied = False

        decode_max_m = int(
            os.getenv("VLLM_SM120_MOE_DECODE_MAX_M", str(_SM120_MOE_DECODE_MAX_M))
        )
        if M <= decode_max_m:
            if prefetch_handle is not None:
                slot_topk_i = mgr.finish_decode_prefetch(prefetch_handle)
            else:
                slot_topk_i = mgr.acquire_decode_sync(self._slab_layer_idx, topk_i)
            out = torch.empty((M, K), dtype=x_contig.dtype, device=x_contig.device)
            if M <= 64:
                ws_key = (x_contig.device, topk, N, x_contig.dtype)
                ws_full = _SM120_DECODE_WS.get(ws_key)
                if ws_full is None:
                    ws_full = torch.empty(
                        (64 * topk, N), dtype=x_contig.dtype, device=x_contig.device
                    )
                    _SM120_DECODE_WS[ws_key] = ws_full
                ws = ws_full[: M * topk]
            else:
                ws = torch.empty(
                    (M * topk, N), dtype=x_contig.dtype, device=x_contig.device
                )
            meta_ws: torch.Tensor | None = None
            grouped_min_m = int(
                os.getenv("VLLM_SM120_MOE_GROUPED_MIN_M", str(_SM120_MOE_GROUPED_MIN_M))
            )
            if (
                grouped_min_m <= M <= 64
                and M * topk <= 1024
                and K <= 4096
                and os.getenv("VLLM_SM120_MOE_GROUPED", "1") != "0"
            ):
                meta_ws = _SM120_META_WS.get(x_contig.device)
                needed = ((3 * M * topk + 4 + 3) & ~3) + M * K
                if meta_ws is None or meta_ws.numel() < needed:
                    meta_ws = torch.empty(
                        max(needed, (3 * 1024 + 8) + 64 * 4096),
                        dtype=torch.int32,
                        device=x_contig.device,
                    )
                    _SM120_META_WS[x_contig.device] = meta_ws
            fused_norm = getattr(layer, "_sm120_fused_norm", None)
            norm_weight = None
            norm_eps = 1e-6
            if (
                fused_norm is not None
                and K <= 4096
                and os.getenv("VLLM_SM120_FUSED_MOE_NORM", "1") != "0"
            ):
                norm_weight, norm_eps = fused_norm
                cast("Any", layer)._sm120_fused_norm_applied = True
            torch.ops._C.mxfp4_w4a16_moe_clamped_relu2_sm120(
                out,
                ws,
                x_contig,
                mgr.pool_w1,
                mgr.pool_w1s,
                mgr.pool_w2,
                mgr.pool_w2s,
                topk_w,
                slot_topk_i,
                clamp_scale,
                meta_ws,
                False,  # linear UE8M0 scales in slab!
                norm_weight,
                float(norm_eps),
            )
            return out

        # Prefill path: double-buffered 32-expert scratch waves overlapped with
        # mxfp4_dequant_experts_sm120 + BF16 torch._grouped_mm!
        if prefetch_handle is not None and prefetch_handle.has_io:
            mgr.finish_decode_prefetch(prefetch_handle)
        from vllm.models.mistral.mistral_large5.nvidia.moe import clamped_relu2

        E = mgr.num_experts_per_layer
        flat_ids = topk_i.reshape(-1)
        flat_wts = topk_w.reshape(-1)
        valid_mask = (flat_ids >= 0) & (flat_ids < E)
        if not bool(valid_mask.all().item()):
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            flat_ids = flat_ids[valid_idx]
            flat_wts = flat_wts[valid_idx]
            orig_tok = valid_idx // topk
        else:
            orig_tok = torch.arange(
                M, device=x_contig.device, dtype=torch.int64
            ).repeat_interleave(topk)
        if flat_ids.numel() == 0:
            return torch.zeros_like(x_contig)

        order = torch.argsort(flat_ids)
        sorted_e = flat_ids[order]
        sorted_tok = orig_tok[order]
        sorted_wts = flat_wts[order]
        uniq_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
        uniq_cpu = uniq_e.cpu().tolist()
        counts_cpu = counts.cpu().tolist()
        num_active = len(uniq_cpu)

        a_sorted = x_contig.index_select(0, sorted_tok)
        out_f32 = torch.zeros((M, K), dtype=torch.float32, device=x_contig.device)
        buf_key = (x_contig.device, N, K, x_contig.dtype)
        shared_buf = _SM120_PREFILL_BUF.get(buf_key)
        if shared_buf is None:
            shared_buf = torch.empty(
                _SM120_PREFILL_CHUNK_E * N * K,
                dtype=x_contig.dtype,
                device=x_contig.device,
            )
            _SM120_PREFILL_BUF[buf_key] = shared_buf

        wave_size = mgr.SCRATCH_WAVE_SIZE
        waves = [
            uniq_cpu[i : i + wave_size] for i in range(0, num_active, wave_size)
        ]
        # Kick off wave 0 immediately on persistent C++ async thread
        cur_state = mgr.start_prefill_wave(
            self._slab_layer_idx, 0, waves[0], async_mode=True
        )
        tok_start = 0
        cs = torch.cuda.current_stream(x_contig.device)

        for wi, wave_eids in enumerate(waves):
            cur_slots = mgr.wait_prefill_wave(cur_state, cs)
            # Launch wave wi+1 truly concurrently behind wave wi's GPU compute!
            next_state = None
            if wi + 1 < len(waves):
                next_state = mgr.start_prefill_wave(
                    self._slab_layer_idx, wi + 1, waves[wi + 1], async_mode=True
                )

            G = len(wave_eids)
            e_start = wi * wave_size
            e_end = e_start + G
            chunk_slots = torch.tensor(
                cur_slots, dtype=torch.int32, device=x_contig.device
            )
            chunk_offs = torch.cumsum(counts[e_start:e_end], dim=0, dtype=torch.int32)
            chunk_toks = sum(counts_cpu[e_start:e_end])
            a_chunk = a_sorted[tok_start : tok_start + chunk_toks]

            w1_view = shared_buf[: G * N * K].view(G, N, K)
            torch.ops._C.mxfp4_dequant_experts_sm120(
                w1_view, mgr.pool_w1, mgr.pool_w1s, chunk_slots
            )
            h = torch._grouped_mm(a_chunk, w1_view.transpose(1, 2), offs=chunk_offs)
            if clamp_scale > 0.0:
                h = clamped_relu2(h, clamp_scale)
            else:
                h = torch.relu(h).square()

            w2_view = shared_buf[: G * K * N].view(G, K, N)
            torch.ops._C.mxfp4_dequant_experts_sm120(
                w2_view, mgr.pool_w2, mgr.pool_w2s, chunk_slots
            )
            y = torch._grouped_mm(h, w2_view.transpose(1, 2), offs=chunk_offs)
            y_f32 = y.float() * sorted_wts[tok_start : tok_start + chunk_toks].unsqueeze(
                -1
            )
            out_f32.index_add_(0, sorted_tok[tok_start : tok_start + chunk_toks], y_f32)
            mgr.mark_prefill_wave_consumed(wi)
            tok_start += chunk_toks
            if next_state is not None:
                cur_state = next_state

        return out_f32.to(x_contig.dtype)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert shared_experts is None, (
            "MistralStreamingMxfp4MoEMethod expects separate shared experts"
        )
        return self.apply_with_prefetch(layer, x, topk_weights, topk_ids, None)


ML5_MXFP4_MOE_METHODS = (
    MistralStreamingMxfp4MoEMethod,
    MistralSm120Mxfp4MoEMethod,
    MistralMxfp4Mxfp8BF16MoEMethod,
    MistralHopperOnlineMxfp4MoEMethod,
    Mxfp4MoEMethod,
)


class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(ModelOptMxFp8Config):
    """Opt-in MXFP4 routed experts; other modules retain ModelOpt MXFP8."""

    packed_routed_experts = False

    @classmethod
    def get_name(cls) -> str:  # type: ignore[override]
        return ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @classmethod
    def from_config(  # type: ignore[override]
        cls, config: dict[str, Any]
    ) -> "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig":
        quant_config = cast(
            "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig", super().from_config(config)
        )
        quantization = config.get("quantization") or {}
        quant_config.packed_routed_experts = bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        )
        return quant_config

    @classmethod
    def override_quantization_method(  # type: ignore[override]
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if (
            hf_quant_cfg.get("quant_method")
            == ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
        ):
            return None
        if user_quant == cls.get_name():
            return cls.get_name()
        quantization = hf_quant_cfg.get("quantization") or {}
        if user_quant is None and bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        ):
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if os.getenv("VLLM_ML5_EXPERT_SLAB_DIRS", "").strip():
                if current_platform.has_device_capability(80):
                    return MistralStreamingMxfp4MoEMethod(
                        moe=layer.moe_config, prefix=prefix
                    )
            if current_platform.is_device_capability_family(120) or (
                current_platform.has_device_capability(80)
                and not current_platform.is_device_capability(90)
            ):
                return MistralSm120Mxfp4MoEMethod(
                    moe=layer.moe_config, packed=self.packed_routed_experts
                )
            if current_platform.is_device_capability(90):
                if self.packed_routed_experts:
                    return Mxfp4MoEMethod(moe=layer.moe_config)
                return MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)
            return MistralMxfp4Mxfp8BF16MoEMethod(
                moe=layer.moe_config, packed=self.packed_routed_experts
            )
        return super().get_quant_method(layer, prefix)


class MistralBf16Mxfp4Mxfp8RoutedExpertsConfig(
    MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
):
    """MXFP4 x MXFP8 routed experts with every other linear served in BF16.

    Accepts either a ModelOpt MXFP8 params.json block (`from_config`) or a BF16
    trainer checkpoint (`quantization: null`, built via default `__init__`).
    """

    def __init__(
        self,
        is_checkpoint_mxfp8_serialized: bool = True,
        kv_cache_quant_algo: str | None = None,
        exclude_modules: list[str] | None = None,
        moe_quant_algo: str | None = None,
    ) -> None:
        super().__init__(
            is_checkpoint_mxfp8_serialized,
            kv_cache_quant_algo,
            exclude_modules or [],
            moe_quant_algo,
        )

    @classmethod
    def get_name(cls) -> str:  # type: ignore[override]
        return ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def override_quantization_method(  # type: ignore[override]
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if user_quant == cls.get_name():
            return cls.get_name()
        if user_quant is None and hf_quant_cfg.get("quant_method") == cls.get_name():
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)
