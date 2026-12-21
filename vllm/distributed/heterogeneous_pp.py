# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Heterogeneous GPU role recommendation and VRAM-aware layer-split planner.

Adapted from Strata's MULTI_GPU.md / gpu_roles.py / gpu_fit.py rules so mixed
NVIDIA setups (e.g., RTX PRO 6000 96 GB + RTX 5080 16 GB, RTX 4090 + RTX 3090)
automatically partition pipeline stages proportionally to usable VRAM and
place the fastest/largest card last as Main (LM head + MTP drafter + verify).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    cc_major: int
    cc_minor: int
    sm_count: int
    clock_khz: int
    free_bytes: int
    total_bytes: int

    @property
    def speed_score(self) -> int:
        # Strata rule: SMs * max clock approximates compute/issue throughput.
        return self.sm_count * max(1, self.clock_khz)

    @property
    def arch_bw_factor(self) -> float:
        # Approximate memory/tensor efficiency scaling by generation (lossless heuristic).
        if self.cc_major >= 12:
            return 1.35  # Blackwell GDDR7 / sm_120
        if self.cc_major == 10:
            return 1.45  # Blackwell DC / sm_100
        if self.cc_major == 9:
            return 1.25  # Hopper
        if self.cc_major == 8 and self.cc_minor >= 9:
            return 1.05  # Ada Lovelace (4000 series)
        return 0.85      # Ampere (3000 series)

    @property
    def balanced_score(self) -> float:
        return float(self.speed_score) * self.arch_bw_factor

    @property
    def free_mib(self) -> float:
        return self.free_bytes / (1024.0 * 1024.0)

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)


@dataclass(frozen=True)
class GPULinkInfo:
    src: int
    dst: int
    can_p2p: bool
    pcie_gen_src: int | None = None
    pcie_width_src: int | None = None
    pcie_gen_dst: int | None = None
    pcie_width_dst: int | None = None
    same_arch: bool = False


def _query_pcie_links(indices: Sequence[int]) -> dict[int, tuple[int | None, int | None]]:
    out: dict[int, tuple[int | None, int | None]] = {}
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in raw.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                idx = int(parts[0])
                if idx in indices:
                    g = int(parts[1]) if parts[1].isdigit() else None
                    w = int(parts[2]) if parts[2].isdigit() else None
                    out[idx] = (g, w)
    except Exception:
        pass
    return out


def probe_gpu_links(gpus: list[GPUInfo] | None = None) -> list[GPULinkInfo]:
    """Probe pairwise PCIe/P2P capability between GPUs without allocating tensors."""
    if gpus is None:
        gpus = probe_local_gpus()
    if len(gpus) < 2:
        return []
    pcie = _query_pcie_links([g.index for g in gpus])
    links: list[GPULinkInfo] = []
    for i, ga in enumerate(gpus):
        for gb in gpus[i + 1 :]:
            can_p2p = False
            try:
                can_p2p = bool(
                    torch.cuda.can_device_access_peer(ga.index, gb.index)
                    and torch.cuda.can_device_access_peer(gb.index, ga.index)
                )
            except Exception:
                can_p2p = False
            gs, ws = pcie.get(ga.index, (None, None))
            gd, wd = pcie.get(gb.index, (None, None))
            links.append(
                GPULinkInfo(
                    src=ga.index,
                    dst=gb.index,
                    can_p2p=can_p2p,
                    pcie_gen_src=gs,
                    pcie_width_src=ws,
                    pcie_gen_dst=gd,
                    pcie_width_dst=wd,
                    same_arch=(ga.cc_major == gb.cc_major and ga.cc_minor == gb.cc_minor),
                )
            )
    return links


def recommend_parallel_topology(
    model_size_gib: float = 60.0,
    gpus: list[GPUInfo] | None = None,
    links: list[GPULinkInfo] | None = None,
) -> dict[str, object]:
    """Recommend single-GPU, TP, PP (peer-direct), or PP (WinShm) topology."""
    if gpus is None:
        gpus = probe_local_gpus()
    if not gpus:
        return {"topology": "none", "reason": "No CUDA GPUs detected", "roles": {}}
    roles = recommend_gpu_roles(gpus)
    main_gpu = next((idx for idx, role in roles.items() if role == "main"), gpus[0].index)
    main_info = next(g for g in gpus if g.index == main_gpu)
    if main_info.free_bytes / (1024**3) >= model_size_gib + 10.0:
        return {
            "topology": "single",
            "main_gpu": main_gpu,
            "roles": roles,
            "links": [],
            "reason": f"Model ({model_size_gib:.1f} GiB) fits comfortably in GPU {main_gpu} ({main_info.name}).",
        }
    if len(gpus) == 1:
        return {
            "topology": "single_streamed",
            "main_gpu": main_gpu,
            "roles": roles,
            "links": [],
            "reason": "Single GPU cannot fit full model; enable RAM+SSD expert streaming.",
        }
    if links is None:
        links = probe_gpu_links(gpus)
    active = [g for g in gpus if roles.get(g.index) != "off"]
    all_same_arch = len({(g.cc_major, g.cc_minor) for g in active}) == 1
    total_vram = [g.total_bytes for g in active]
    near_equal_vram = (
        len(active) >= 2 and min(total_vram) >= int(0.85 * max(total_vram))
    )
    all_p2p = bool(links) and all(lk.can_p2p for lk in links)
    if all_same_arch and near_equal_vram and all_p2p:
        topo = "tp"
        reason = "Matched GPU arch + VRAM with bidirectional P2P enables Tensor Parallelism."
    elif all_p2p:
        topo = "pp_peer_direct"
        reason = "Mixed GPUs with bidirectional P2P: use heterogeneous PP with VLLM_WIN_SHM_TRY_P2P=1."
    else:
        topo = "pp_win_shm"
        reason = "Mixed GPUs without P2P: use heterogeneous PP over WinShm pinned host ring (VLLM_PP_LAYER_PARTITION=auto)."
    return {
        "topology": topo,
        "main_gpu": main_gpu,
        "roles": roles,
        "links": [
            {
                "src": lk.src,
                "dst": lk.dst,
                "can_p2p": lk.can_p2p,
                "same_arch": lk.same_arch,
                "pcie_gen_src": lk.pcie_gen_src,
                "pcie_width_src": lk.pcie_width_src,
                "pcie_gen_dst": lk.pcie_gen_dst,
                "pcie_width_dst": lk.pcie_width_dst,
            }
            for lk in links
        ],
        "reason": reason,
    }


def probe_local_gpus() -> list[GPUInfo]:
    """Probe all visible CUDA GPUs without mutating device allocations."""
    if not torch.cuda.is_available():
        return []
    count = torch.cuda.device_count()
    gpus: list[GPUInfo] = []
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
        except Exception:
            free_b = props.total_memory
            total_b = props.total_memory
        clock_khz = int(getattr(props, "clock_rate", 1_000_000) or 1_000_000)
        gpus.append(
            GPUInfo(
                index=idx,
                name=props.name,
                cc_major=int(props.major),
                cc_minor=int(props.minor),
                sm_count=int(props.multi_processor_count),
                clock_khz=clock_khz,
                free_bytes=int(free_b),
                total_bytes=int(total_b),
            )
        )
    return gpus


def recommend_gpu_roles(gpus: list[GPUInfo] | None = None) -> dict[int, str]:
    """Recommend Main / Helper / Off role per GPU following Strata's rule.

    - Main (placed last in PP order): fastest card (SMs * clock), ties within
      5% broken by larger VRAM then lower index. A card with clearly more VRAM
      beats a faster card that is at least half as fast.
    - Helper: every other card with > 8 GiB VRAM (or another card if all <= 8 GiB).
    - Off: integrated or <= 8 GiB beside a larger card.
    """
    if gpus is None:
        gpus = probe_local_gpus()
    if not gpus:
        return {}
    if len(gpus) == 1:
        return {gpus[0].index: "main"}

    max_vram = max(g.total_bytes for g in gpus)
    max_speed = max(g.speed_score for g in gpus)

    def _main_key(g: GPUInfo) -> tuple[int, int, int]:
        # Prefer cards with substantially more VRAM if at least half peak speed.
        big_fast = 1 if (g.total_bytes >= int(0.85 * max_vram) and g.speed_score >= int(0.5 * max_speed)) else 0
        # Bucket speeds within 5% so VRAM breaks near-ties.
        speed_bucket = int(round(g.speed_score / max(1.0, 0.05 * max_speed)))
        return (big_fast, g.total_bytes if big_fast else speed_bucket, -g.index)

    # More direct comparison implementing Strata's exact tie-break prose:
    ordered = sorted(gpus, key=_main_key, reverse=True)
    main_idx = ordered[0].index

    roles: dict[int, str] = {}
    has_large = max_vram > 8 * (1024**3)
    for g in gpus:
        if g.index == main_idx:
            roles[g.index] = "main"
        elif g.total_bytes < 4 * (1024**3):
            roles[g.index] = "off"
        elif has_large and g.total_bytes <= 8 * (1024**3):
            roles[g.index] = "off"
        else:
            roles[g.index] = "helper"
    return roles


def compute_heterogeneous_pp_partition(
    num_hidden_layers: int,
    pp_size: int,
    gpus: list[GPUInfo] | None = None,
    vram_reserve_mib: int | None = None,
    stage0_embed_mib: int | None = None,
    last_stage_head_mtp_mib: int | None = None,
    balance_mode: str | None = None,
    layer_weights: Sequence[float] | None = None,
) -> list[int]:
    """Allocate contiguous layers proportional to each GPU's usable VRAM (or VRAM+compute).

    Modes (`balance_mode` or `VLLM_PP_BALANCE_MODE`):
      - `"vram"` (default): proportional to usable free VRAM after reserves.
      - `"balanced"`: geometric blend `sqrt(usable_mib) * sqrt(balanced_score / max_score)`
        capped by VRAM share so fast smaller GPUs aren't starved and large slow GPUs
        don't bottleneck pipeline latency.

    If `layer_weights` is provided (`len == num_hidden_layers`), partitions contiguous
    weight prefix sums (e.g. dense vs MoE layers) proportionally to stage capacity.
    Guarantees `sum(partitions) == num_hidden_layers` and `>= 1` layer per stage
    whenever `num_hidden_layers >= pp_size`.
    """
    if pp_size <= 1:
        return [num_hidden_layers]
    if gpus is None:
        gpus = probe_local_gpus()
    if len(gpus) < pp_size:
        # Fallback to balanced integer split when hardware metadata is unavailable.
        base = num_hidden_layers // pp_size
        parts = [base] * pp_size
        for i in range(num_hidden_layers % pp_size):
            parts[i] += 1
        return parts

    mode = (
        (os.getenv("VLLM_PP_BALANCE_MODE", "vram") if balance_mode is None else balance_mode)
        .strip()
        .lower()
    )
    if mode not in ("vram", "balanced"):
        mode = "vram"

    reserve_mib = (
        int(os.getenv("VLLM_PP_VRAM_RESERVE_MIB", "1536"))
        if vram_reserve_mib is None
        else int(vram_reserve_mib)
    )
    embed_mib = (
        int(os.getenv("VLLM_PP_EMBED_MIB", "1536"))
        if stage0_embed_mib is None
        else int(stage0_embed_mib)
    )
    head_mtp_mib = (
        int(os.getenv("VLLM_PP_HEAD_MTP_MIB", "3072"))
        if last_stage_head_mtp_mib is None
        else int(last_stage_head_mtp_mib)
    )

    selected = gpus[:pp_size]
    usable_mib: list[float] = []
    for i, g in enumerate(selected):
        overhead = reserve_mib
        if i == 0:
            overhead += embed_mib
        if i == pp_size - 1:
            overhead += head_mtp_mib
        avail = max(256.0, g.free_mib - overhead)
        usable_mib.append(avail)

    if mode == "balanced":
        max_bscore = max(g.balanced_score for g in selected) or 1.0
        max_usable = max(usable_mib) or 1.0
        caps: list[float] = []
        for g, u in zip(selected, usable_mib):
            # Geometric blend of VRAM share and compute/BW share, capped by 1.15x VRAM share
            # so a fast small card is never assigned more layers than its VRAM holds.
            v_norm = u / max_usable
            c_norm = g.balanced_score / max_bscore
            blended = (v_norm**0.5) * (c_norm**0.5)
            caps.append(min(blended, v_norm * 1.15))
        weights_stage = caps
    else:
        weights_stage = usable_mib

    total_cap = sum(weights_stage) or 1.0
    min_per_stage = 1 if num_hidden_layers >= pp_size else 0

    if layer_weights is not None and len(layer_weights) == num_hidden_layers:
        lw = [max(1e-6, float(w)) for w in layer_weights]
        total_lw = sum(lw)
        parts = [0] * pp_size
        idx = 0
        cum_target = 0.0
        cum_actual = 0.0
        for s in range(pp_size):
            cum_target += total_lw * (weights_stage[s] / total_cap)
            if s == pp_size - 1:
                parts[s] = num_hidden_layers - idx
                break
            max_idx = num_hidden_layers - min_per_stage * (pp_size - 1 - s)
            start_idx = idx
            if min_per_stage and idx < max_idx:
                cum_actual += lw[idx]
                idx += 1
            while idx < max_idx:
                nxt = cum_actual + lw[idx]
                if abs(nxt - cum_target) <= abs(cum_actual - cum_target):
                    cum_actual = nxt
                    idx += 1
                else:
                    break
            parts[s] = idx - start_idx
    else:
        # Start with 1 layer per stage (if possible), distribute remaining by capacity weight.
        remaining = num_hidden_layers - min_per_stage * pp_size
        raw = [remaining * (u / total_cap) for u in weights_stage]
        parts = [min_per_stage + int(r) for r in raw]
        leftover = num_hidden_layers - sum(parts)
        # Largest-remainder assignment for exact sum.
        order = sorted(
            range(pp_size),
            key=lambda i: (raw[i] - int(raw[i]), weights_stage[i]),
            reverse=True,
        )
        for k in range(leftover):
            parts[order[k % pp_size]] += 1

    desc = ", ".join(
        f"stage {i} ({selected[i].name}, {selected[i].cc_major}.{selected[i].cc_minor}, "
        f"free={selected[i].free_mib:.0f} MiB, usable={usable_mib[i]:.0f} MiB): {parts[i]} layers"
        for i in range(pp_size)
    )
    logger.info(
        "Heterogeneous PP auto-partition [%d layers, mode=%s]: %s",
        num_hidden_layers,
        mode,
        desc,
    )
    return parts
