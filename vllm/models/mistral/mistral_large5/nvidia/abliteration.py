# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time refined directional abliteration for Mistral Large 5."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

from vllm.logger import init_logger

logger = init_logger(__name__)

_TARGET_LAYER_RE = re.compile(
    r"(?:^|\.)model\.layers\.(\d+)\."
    r"(self_attn\.o_proj|mlp\.routed_expert_up_proj|mlp\.shared_experts\.w2|mlp\.w2)$"
)


@dataclass(frozen=True)
class ML5AbliterationConfig:
    path: str
    block_start: int
    block_end: int
    rank: int
    s_attn: float
    s_moe: float
    s_shared: float
    s_dense: float
    s_mtp: float
    taper: int
    norm_preserve: bool
    bf16_only: bool
    exclude_blocks: frozenset[int]

    @classmethod
    def from_env(cls) -> ML5AbliterationConfig | None:
        path = os.getenv("VLLM_ML5_ABLIT_PATH", "").strip()
        if not path:
            return None

        blocks_raw = os.getenv("VLLM_ML5_ABLIT_BLOCKS", "8-35").strip()
        if "-" in blocks_raw:
            start_s, end_s = blocks_raw.split("-", 1)
            block_start, block_end = int(start_s.strip()), int(end_s.strip())
        else:
            block_start = block_end = int(blocks_raw)

        excl_raw = os.getenv("VLLM_ML5_ABLIT_EXCLUDE_BLOCKS", "").strip()
        exclude_blocks = frozenset(
            int(tok.strip()) for tok in excl_raw.split(",") if tok.strip()
        )

        rank = max(1, min(3, int(os.getenv("VLLM_ML5_ABLIT_RANK", "3"))))
        s_attn = float(os.getenv("VLLM_ML5_ABLIT_S_ATTN", "1.0"))
        s_moe = float(os.getenv("VLLM_ML5_ABLIT_S_MOE", "1.15"))
        s_shared = float(os.getenv("VLLM_ML5_ABLIT_S_SHARED", str(s_moe)))
        s_dense = float(os.getenv("VLLM_ML5_ABLIT_S_DENSE", str(s_moe)))
        s_mtp = float(os.getenv("VLLM_ML5_ABLIT_S_MTP", "0.0"))
        taper = max(0, int(os.getenv("VLLM_ML5_ABLIT_TAPER", "0")))
        norm_preserve = os.getenv("VLLM_ML5_ABLIT_NORM_PRESERVE", "1").strip() not in (
            "0",
            "false",
            "False",
        )
        bf16_only = os.getenv("VLLM_ML5_ABLIT_BF16_ONLY", "0").strip() in (
            "1",
            "true",
            "True",
        )

        return cls(
            path=path,
            block_start=block_start,
            block_end=block_end,
            rank=rank,
            s_attn=s_attn,
            s_moe=s_moe,
            s_shared=s_shared,
            s_dense=s_dense,
            s_mtp=s_mtp,
            taper=taper,
            norm_preserve=norm_preserve,
            bf16_only=bf16_only,
            exclude_blocks=exclude_blocks,
        )

    def block_taper_factor(self, block_idx: int) -> float:
        if self.taper <= 0:
            return 1.0
        dist_start = block_idx - self.block_start
        dist_end = self.block_end - block_idx
        dist = min(dist_start, dist_end)
        if dist >= self.taper:
            return 1.0
        # Linear ramp into edge blocks: taper=2 -> 0.50, 0.75, 1.00, ...
        return (dist + 1) / (self.taper + 1)

    def strength_for_role(self, role: str, block_idx: int) -> float:
        if role == "self_attn.o_proj":
            base = self.s_attn
        elif role == "mlp.routed_expert_up_proj":
            base = self.s_moe
        elif role == "mlp.shared_experts.w2":
            base = self.s_shared
        elif role == "mlp.w2":
            base = self.s_dense
        else:
            return 0.0
        return base * self.block_taper_factor(block_idx)


def _recompute_mxfp8_scale(
    weight_f32: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    """Keep original power-of-2 block scales unless an edited block overflows FP8."""
    orig_dtype = scale.dtype
    orig_device = scale.device
    scale_dev = scale.to(weight_f32.device, non_blocking=True)
    if orig_dtype == torch.uint8:
        scale_f32 = (scale_dev.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale_dev.float()

    m, n = scale_f32.shape
    bm = weight_f32.shape[0] // m
    bn = weight_f32.shape[1] // n
    absmax = weight_f32.view(m, bm, n, bn).abs().amax(dim=(1, 3))

    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
    needed = (absmax / fp8_max).clamp_min(2.0**-126)
    needed_exp = torch.ceil(torch.log2(needed)).clamp(min=-126.0, max=127.0)
    needed_scale = torch.exp2(needed_exp)
    # Guard against log2 rounding 1 ulp below an exact power-of-two boundary.
    needed_scale = torch.where(
        absmax > needed_scale * fp8_max,
        (needed_scale * 2.0).clamp_max(2.0**127),
        needed_scale,
    )
    new_scale_f32 = torch.maximum(scale_f32, needed_scale)
    bumped = int((new_scale_f32 > scale_f32).sum().item())
    total = int(scale_f32.numel())

    if orig_dtype == torch.uint8:
        bits = new_scale_f32.contiguous().view(torch.int32)
        out_scale = ((bits >> 23) & 0xFF).clamp(1, 254).to(torch.uint8)
    else:
        out_scale = new_scale_f32.to(orig_dtype)
    return out_scale.to(orig_device, non_blocking=True), bumped, total


class ML5Abliterator:
    """Applies factored directional ablation bases to ML5 residual writers at load."""

    def __init__(self, config: ML5AbliterationConfig) -> None:
        self.config = config
        if not os.path.isfile(config.path):
            raise FileNotFoundError(
                f"VLLM_ML5_ABLIT_PATH does not exist: {config.path}"
            )
        raw = load_file(config.path, device="cpu")
        self._bases_cpu: dict[int, torch.Tensor] = {}
        for k, v in raw.items():
            if k.startswith("B."):
                block_idx = int(k.split(".", 1)[1])
                self._bases_cpu[block_idx] = v[:, : config.rank].float().contiguous()
        self._bases_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        self.bf16_edited = 0
        self.mxfp8_edited = 0
        self.mxfp8_skipped = 0
        self.mtp_edited = 0
        self.mxfp8_blocks_bumped = 0
        self.mxfp8_blocks_total = 0
        self._mtp_basis_block = max(self._bases_cpu) if self._bases_cpu else -1

        logger.info(
            "ML5 load-time abliteration enabled: path=%s blocks=%d-%d exclude=%s rank=%d "
            "s_attn=%.3f s_moe=%.3f s_shared=%.3f s_dense=%.3f s_mtp=%.3f taper=%d "
            "norm_preserve=%s bf16_only=%s (loaded %d basis blocks)",
            config.path,
            config.block_start,
            config.block_end,
            sorted(config.exclude_blocks),
            config.rank,
            config.s_attn,
            config.s_moe,
            config.s_shared,
            config.s_dense,
            config.s_mtp,
            config.taper,
            config.norm_preserve,
            config.bf16_only,
            len(self._bases_cpu),
        )

    def _get_basis(self, block_idx: int, device: torch.device) -> torch.Tensor:
        key = (block_idx, device)
        b = self._bases_cache.get(key)
        if b is None:
            b = self._bases_cpu[block_idx].to(device, non_blocking=True)
            self._bases_cache[key] = b
        return b

    def maybe_apply(
        self,
        layer: str,
        weight: torch.Tensor,
        scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        m = _TARGET_LAYER_RE.search(layer)
        if m is None:
            return weight, scale

        block_idx = int(m.group(1))
        role = m.group(2)
        is_mtp = (
            block_idx == 40
            and role == "mlp.routed_expert_up_proj"
            and scale is None
            and not math.isclose(self.config.s_mtp, 0.0, abs_tol=1e-12)
        )
        if is_mtp:
            basis_block = self._mtp_basis_block
            if basis_block not in self._bases_cpu:
                return weight, scale
            strength = self.config.s_mtp
        else:
            if (
                not (self.config.block_start <= block_idx <= self.config.block_end)
                or block_idx in self.config.exclude_blocks
            ):
                return weight, scale
            basis_block = block_idx
            if basis_block not in self._bases_cpu:
                return weight, scale
            strength = self.config.strength_for_role(role, block_idx)
            if math.isclose(strength, 0.0, abs_tol=1e-12):
                return weight, scale

        if scale is not None and self.config.bf16_only:
            self.mxfp8_skipped += 1
            return weight, scale

        if weight.ndim != 2 or weight.shape[0] != self._bases_cpu[basis_block].shape[0]:
            logger.warning(
                "ML5 abliteration skipping %s: unexpected weight shape %s vs basis %s",
                layer,
                tuple(weight.shape),
                tuple(self._bases_cpu[basis_block].shape),
            )
            return weight, scale

        orig_dtype = weight.dtype
        orig_device = weight.device
        compute_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else orig_device
        )

        with torch.no_grad():
            w_f32 = weight.to(compute_device, dtype=torch.float32, non_blocking=True)
            basis = self._get_basis(basis_block, compute_device)  # [3072, r]

            orig_norm = (
                w_f32.norm(dim=0, keepdim=True) if self.config.norm_preserve else None
            )
            coeff = basis.transpose(0, 1) @ w_f32  # [r, in_dim]
            w_proj = w_f32 - strength * (basis @ coeff)

            if orig_norm is not None:
                new_norm = w_proj.norm(dim=0, keepdim=True).clamp_min(1e-8)
                ratio = (orig_norm / new_norm).clamp(0.5, 1.5)
                w_proj = w_proj * ratio

            new_scale = scale
            if scale is not None:
                new_scale, bumped, total = _recompute_mxfp8_scale(w_proj, scale)
                self.mxfp8_edited += 1
                self.mxfp8_blocks_bumped += bumped
                self.mxfp8_blocks_total += total
            elif is_mtp:
                self.mtp_edited += 1
            else:
                self.bf16_edited += 1

            out_weight = w_proj.to(orig_device, dtype=orig_dtype, non_blocking=True)
            return out_weight, new_scale

    def log_summary(self) -> None:
        pct = (
            100.0 * self.mxfp8_blocks_bumped / self.mxfp8_blocks_total
            if self.mxfp8_blocks_total
            else 0.0
        )
        logger.info(
            "ML5 load-time abliteration summary: bf16_edited=%d mxfp8_edited=%d "
            "mxfp8_skipped=%d mtp_edited=%d total_edited=%d mxfp8_blocks_bumped=%d/%d (%.3f%%)",
            self.bf16_edited,
            self.mxfp8_edited,
            self.mxfp8_skipped,
            self.mtp_edited,
            self.bf16_edited + self.mxfp8_edited + self.mtp_edited,
            self.mxfp8_blocks_bumped,
            self.mxfp8_blocks_total,
            pct,
        )


def maybe_create_ml5_abliterator() -> ML5Abliterator | None:
    cfg = ML5AbliterationConfig.from_env()
    if cfg is None:
        return None
    return ML5Abliterator(cfg)
