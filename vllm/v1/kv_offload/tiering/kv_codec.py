# SPDX-License-Identifier: Apache-2.0
"""Sensitivity-aware adaptive precision codec selector (KVC1) for Tier 2 KV offload.

Policy:
  - Sensitive / Sink / System-Prompt chunks (`end_token <= sensitive_prefix_tokens`)
    -> RAW (100% bit-exact lossless FP8/BF16, zero quantization drift!)
  - Non-attention recurrent / state groups (Mamba / GDN / PLE / Conv / Indexer,
    automatically detected via `sliding_window_size_in_chunks == 1` or layer names)
    -> RAW (100% bit-exact lossless — never quantizes recurrent states!)
  - Cold bulk middle-context attention KV chunks (`end_token > sensitive_prefix_tokens`):
    - `codec="adaptive_fp8_nvfp4"` (default):
        * BF16/FP16 VRAM KV -> NVFP4 (3.55x smaller) or FP8 if `cold_precision="fp8"` (2.0x)
        * FP8 E4M3 VRAM KV  -> NVFP4 (1.78x smaller)
    - `codec="fp8"`: BF16/FP16 -> FP8 E4M3 (2.0x smaller)
    - `codec="nvfp4"`: BF16/FP16/FP8 -> NVFP4 (1.78x-3.55x smaller)
    - `codec="raw"` / `"none"`: always lossless RAW
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import OffloadKey, ReqContext

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

CODEC_RAW = 0
CODEC_FP8_FROM_BF16 = 1
CODEC_FP8_FROM_FP16 = 2
CODEC_NVFP4_FROM_BF16 = 3
CODEC_NVFP4_FROM_FP16 = 4
CODEC_NVFP4_FROM_FP8 = 5

_STATE_LAYER_TOKENS = ("mamba", "gdn", "linear_attn", "ple", "short_conv", "indexer")


def detect_sensitive_group_ids(offloading_spec: "OffloadingSpec") -> set[int]:
    """Identify recurrent/state/indexer KV groups that must ALWAYS stay lossless."""
    sensitive: set[int] = set()
    cfg = getattr(offloading_spec, "config", None)
    if cfg is None:
        return sensitive
    for grp in getattr(cfg, "groups", ()):
        if grp.sliding_window_size_in_chunks == 1:
            sensitive.add(grp.group_id)
            continue
        names = " ".join(grp.layer_names).lower()
        if any(tok in names for tok in _STATE_LAYER_TOKENS):
            sensitive.add(grp.group_id)
    return sensitive


def resolve_cold_codec_id(
    model_kv_dtype: str, codec_mode: str, cold_precision: str = "nvfp4"
) -> int:
    """Map (VRAM KV dtype, codec_mode, cold_precision) -> KVC1 codec_id for cold bulk chunks."""
    mode = (codec_mode or "raw").lower()
    if mode in ("raw", "none", "off"):
        return CODEC_RAW

    dt = (model_kv_dtype or "").lower()
    is_bf16 = "bfloat16" in dt or "bf16" in dt
    is_fp16 = ("float16" in dt or "fp16" in dt or "half" in dt) and not is_bf16
    is_fp8 = "fp8" in dt or "float8" in dt

    if mode == "fp8" or (mode == "adaptive_fp8_nvfp4" and cold_precision.lower() == "fp8"):
        if is_bf16:
            return CODEC_FP8_FROM_BF16
        if is_fp16:
            return CODEC_FP8_FROM_FP16
        return CODEC_RAW  # Already FP8 or lower

    if mode in ("nvfp4", "adaptive_fp8_nvfp4"):
        if is_bf16:
            return CODEC_NVFP4_FROM_BF16
        if is_fp16:
            return CODEC_NVFP4_FROM_FP16
        if is_fp8:
            return CODEC_NVFP4_FROM_FP8
        return CODEC_RAW

    return CODEC_RAW


def select_chunk_codec(
    key: OffloadKey,
    req_context: ReqContext | None,
    *,
    cold_codec_id: int,
    sensitive_prefix_tokens: int,
    sensitive_group_ids: set[int],
) -> int:
    """Choose KVC1 codec_id for one chunk based on sensitivity & token position."""
    if cold_codec_id == CODEC_RAW:
        return CODEC_RAW
    group_id = getattr(key, "group_id", 0)
    if group_id in sensitive_group_ids:
        return CODEC_RAW
    if req_context is None:
        return CODEC_RAW
    end_token = req_context.get_offload_key_position(key)
    if end_token is None or end_token <= sensitive_prefix_tokens:
        return CODEC_RAW
    return cold_codec_id
