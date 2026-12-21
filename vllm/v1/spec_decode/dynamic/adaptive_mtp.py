# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online acceptance-adaptive Dynamic MTP controller.

Dynamically chooses the optimal speculative draft depth ``k`` in
``[min_k, cap(batch_size)]`` per scheduler step using:
- Per-position conditional acceptance EMAs (zero GPU syncs, pure CPU O(K))
- Optional batch-size upper-bound ceiling from
  ``num_speculative_tokens_per_batch_size`` (FULL CUDA graph compatible)
- Hysteresis & cooldown to prevent depth thrashing
- Periodic upward probing when the deepest active draft position stays hot

100% lossless: target model verifies every drafted token identically.
"""
from __future__ import annotations

import os
from typing import Any

from prometheus_client import Gauge

from vllm.logger import init_logger

logger = init_logger(__name__)

_DYNAMIC_MTP_GAUGE: Gauge | None = None
_DYNAMIC_MTP_GAUGE_TRIED = False


def get_dynamic_mtp_k_gauge() -> Gauge | None:
    """Return singleton Prometheus gauge ``vllm:dynamic_mtp_current_k``."""
    global _DYNAMIC_MTP_GAUGE, _DYNAMIC_MTP_GAUGE_TRIED
    if _DYNAMIC_MTP_GAUGE_TRIED:
        return _DYNAMIC_MTP_GAUGE
    _DYNAMIC_MTP_GAUGE_TRIED = True
    try:
        from vllm.v1.metrics.prometheus import get_prometheus_registry

        registry = get_prometheus_registry()
        _DYNAMIC_MTP_GAUGE = Gauge(
            name="vllm:dynamic_mtp_current_k",
            documentation=(
                "Current dynamically selected MTP speculative draft depth k."
            ),
            registry=registry,
        )
    except ValueError:
        # Already registered (e.g., in-process re-initialization or tests).
        try:
            from vllm.v1.metrics.prometheus import get_prometheus_registry

            registry = get_prometheus_registry()
            collector = getattr(registry, "_names_to_collectors", {}).get(
                "vllm:dynamic_mtp_current_k"
            )
            if isinstance(collector, Gauge):
                _DYNAMIC_MTP_GAUGE = collector
        except Exception:
            pass
    except Exception:
        pass
    return _DYNAMIC_MTP_GAUGE


def parse_dynamic_mtp_schedule_env(spec: str) -> list[tuple[int, int, int]]:
    """Parse ``"1-2:3,3-6:2,7-12:1,13-16:0"`` into ``[(1, 2, 3), ...]``.

    Also accepts single batch sizes like ``"1:3,2-4:2"``.
    """
    ranges: list[tuple[int, int, int]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Invalid VLLM_DYNAMIC_MTP_SCHEDULE entry {part!r}; "
                "expected 'start-end:k' or 'bs:k'."
            )
        bs_part, k_part = part.split(":", 1)
        bs_part = bs_part.strip()
        k_val = int(k_part.strip())
        if "-" in bs_part:
            lo_s, hi_s = bs_part.split("-", 1)
            lo_bs, hi_bs = int(lo_s.strip()), int(hi_s.strip())
        else:
            lo_bs = hi_bs = int(bs_part)
        ranges.append((lo_bs, hi_bs, k_val))
    if not ranges:
        raise ValueError(f"Empty VLLM_DYNAMIC_MTP_SCHEDULE: {spec!r}")
    return ranges


def reachable_k_max_batch_sizes(
    max_num_seqs: int,
    max_k: int,
    min_k: int = 0,
    batch_size_caps: list[int] | None = None,
) -> dict[int, int]:
    """Compute ``{k: max_batch_size}`` for every ``k`` reachable at runtime.

    Guarantees FULL CUDA graph capture covers 100% of reachable ``(BS, k)``
    combinations without wasting VRAM capturing impossible combinations.
    """
    if max_num_seqs <= 0 or max_k < 0:
        return {}
    min_k_clamped = max(0, min(min_k, max_k))
    reachable: dict[int, int] = {}
    for bs in range(1, max_num_seqs + 1):
        if batch_size_caps is not None:
            cap = batch_size_caps[min(bs, len(batch_size_caps) - 1)]
        else:
            cap = max_k
        cap = max(0, min(cap, max_k))
        lo = min(min_k_clamped, cap)
        for k in range(lo, cap + 1):
            # bs iterates ascending, so the final write keeps the widest BS.
            reachable[k] = bs
    return reachable


class DynamicMtpController:
    """Zero-sync online acceptance-adaptive draft-depth controller for MTP."""

    def __init__(
        self,
        max_k: int,
        min_k: int = 0,
        batch_size_caps: list[int] | None = None,
        ema_alpha: float = 0.15,
        cooldown_steps: int | None = None,
        probe_steps: int | None = None,
        probe_threshold: float | None = None,
        hysteresis_margin: float | None = None,
        draft_cost_ratio: float | None = None,
        verify_cost_ratio: float | None = None,
        bs1_verify_cost_ratio: float | None = None,
        batch_verify_slope: float | None = None,
        enable_metrics: bool = True,
    ) -> None:
        if max_k <= 0:
            raise ValueError(f"max_k must be > 0, got {max_k}")
        if cooldown_steps is None:
            cooldown_steps = int(os.getenv("VLLM_DYNAMIC_MTP_COOLDOWN", "4"))
        if probe_steps is None:
            probe_steps = int(os.getenv("VLLM_DYNAMIC_MTP_PROBE_STEPS", "10"))
        if probe_threshold is None:
            probe_threshold = float(
                os.getenv("VLLM_DYNAMIC_MTP_PROBE_THRESHOLD", "0.62")
            )
        if hysteresis_margin is None:
            hysteresis_margin = float(
                os.getenv("VLLM_DYNAMIC_MTP_HYSTERESIS", "0.02")
            )
        if draft_cost_ratio is None:
            draft_cost_ratio = float(
                os.getenv("VLLM_DYNAMIC_MTP_DRAFT_COST_RATIO", "0.08")
            )
        if verify_cost_ratio is None:
            verify_cost_ratio = float(
                os.getenv("VLLM_DYNAMIC_MTP_VERIFY_COST_RATIO", "0.035")
            )
        if bs1_verify_cost_ratio is None:
            raw_bs1 = os.getenv("VLLM_DYNAMIC_MTP_BS1_VERIFY_COST_RATIO", "").strip()
            if raw_bs1:
                parsed_bs1 = float(raw_bs1)
                if parsed_bs1 >= 0.0:
                    bs1_verify_cost_ratio = parsed_bs1
        if batch_verify_slope is None:
            batch_verify_slope = float(
                os.getenv("VLLM_DYNAMIC_MTP_BATCH_SLOPE", "0.08")
            )
        self.max_k = int(max_k)
        self.min_k = max(0, min(int(min_k), self.max_k))
        self.batch_size_caps = list(batch_size_caps) if batch_size_caps else None
        self.ema_alpha = float(ema_alpha)
        self.cooldown_steps = max(1, int(cooldown_steps))
        self.probe_steps = max(1, int(probe_steps))
        self.probe_threshold = float(probe_threshold)
        self.hysteresis_margin = max(0.0, float(hysteresis_margin))
        self.draft_cost_ratio = max(0.0, float(draft_cost_ratio))
        self.verify_cost_ratio = max(0.0, float(verify_cost_ratio))
        self.bs1_verify_cost_ratio = (
            max(0.0, float(bs1_verify_cost_ratio))
            if bs1_verify_cost_ratio is not None
            else None
        )
        self.batch_verify_slope = max(0.0, float(batch_verify_slope))

        # Conservative geometric cold-start conditional acceptance rates.
        self.pos_ema: list[float] = [
            0.78 * (0.85**i) for i in range(self.max_k)
        ]
        self.pos_obs: list[int] = [0] * self.max_k

        self.current_k: int = min(self.max_k, max(self.min_k, 2))
        self.steps_since_change: int = self.cooldown_steps
        self.high_accept_streak: int = 0
        self.total_switches: int = 0
        self.steps_by_k: dict[int, int] = {k: 0 for k in range(self.max_k + 1)}
        self._gauge = get_dynamic_mtp_k_gauge() if enable_metrics else None
        if self._gauge is not None:
            try:
                self._gauge.set(self.current_k)
            except Exception:
                pass

    def _cap_for_batch(self, batch_size: int) -> int:
        if self.batch_size_caps is None:
            return self.max_k
        idx = max(1, min(batch_size, len(self.batch_size_caps) - 1))
        return max(0, min(int(self.batch_size_caps[idx]), self.max_k))

    def _expected_tokens(self, k: int) -> float:
        total = 1.0
        survival = 1.0
        for i in range(k):
            survival *= self.pos_ema[i]
            total += survival
        return total

    def _score(self, k: int, batch_size: int) -> float:
        # Linear step cost model: bonus target pass = 1.0; each draft step adds
        # draft overhead plus batch-scaled verification overhead.
        if batch_size == 1 and self.bs1_verify_cost_ratio is not None:
            per_draft_cost = self.bs1_verify_cost_ratio + self.draft_cost_ratio
        else:
            per_draft_cost = (
                self.verify_cost_ratio
                * (1.0 + self.batch_verify_slope * max(0, batch_size - 1))
                + self.draft_cost_ratio
            )
        cost = 1.0 + per_draft_cost * k
        return self._expected_tokens(k) / cost

    def observe(self, num_draft_tokens: int, num_accepted: int) -> None:
        """Update per-position conditional acceptance EMAs from one request."""
        if num_draft_tokens <= 0:
            return
        n_draft = min(int(num_draft_tokens), self.max_k)
        n_acc = max(0, min(int(num_accepted), n_draft))
        alpha = self.ema_alpha

        for j in range(n_acc):
            self.pos_ema[j] = (1.0 - alpha) * self.pos_ema[j] + alpha * 1.0
            self.pos_obs[j] += 1

        last_obs = n_acc - 1
        if n_acc < n_draft:
            self.pos_ema[n_acc] = (1.0 - alpha) * self.pos_ema[n_acc]
            self.pos_obs[n_acc] += 1
            last_obs = n_acc

        # Gently anchor deeper unobserved positions to the last observed rate
        # using geometric decay so upward probes remain responsive.
        for j in range(last_obs + 1, self.max_k):
            anchor = max(0.05, self.pos_ema[j - 1] * 0.85)
            self.pos_ema[j] = (1.0 - alpha * 0.25) * self.pos_ema[j] + (
                alpha * 0.25
            ) * anchor

    def select_k(self, batch_size: int) -> int:
        """Select optimal draft depth ``k`` for the current scheduled batch."""
        bs = max(1, int(batch_size))
        cap = self._cap_for_batch(bs)
        lo = min(self.min_k, cap)
        old_k = self.current_k

        # Strict batch-size ceiling/floor enforcement (preserves FULL CUDA graph).
        if self.current_k > cap:
            self.current_k = cap
            self.steps_since_change = 0
            self.high_accept_streak = 0
        elif self.current_k < lo:
            self.current_k = lo
            self.steps_since_change = 0
            self.high_accept_streak = 0
        else:
            best_k = self.current_k
            best_score = self._score(self.current_k, bs)
            for k in range(lo, cap + 1):
                sc = self._score(k, bs)
                if sc > best_score:
                    best_score = sc
                    best_k = k

            cur_score = self._score(self.current_k, bs)
            switched = False
            if (
                best_k != self.current_k
                and self.steps_since_change >= self.cooldown_steps
                and best_score >= cur_score * (1.0 + self.hysteresis_margin)
            ):
                # Move smoothly by at most 1 step per switch.
                self.current_k += 1 if best_k > self.current_k else -1
                self.steps_since_change = 0
                self.high_accept_streak = 0
                switched = True

            if not switched:
                if (
                    0 < self.current_k < cap
                    and self.pos_ema[self.current_k - 1] >= self.probe_threshold
                ):
                    self.high_accept_streak += 1
                    if (
                        self.high_accept_streak >= self.probe_steps
                        and self.steps_since_change >= self.cooldown_steps
                    ):
                        self.current_k += 1
                        self.steps_since_change = 0
                        self.high_accept_streak = 0
                        switched = True
                else:
                    self.high_accept_streak = 0

            if not switched:
                self.steps_since_change += 1

        if self.current_k != old_k:
            self.total_switches += 1
            if logger.isEnabledFor(10):  # DEBUG
                logger.debug(
                    "Dynamic MTP k: %d -> %d (bs=%d, cap=%d, ema=%s)",
                    old_k,
                    self.current_k,
                    bs,
                    cap,
                    [round(x, 3) for x in self.pos_ema],
                )

        self.steps_by_k[self.current_k] = (
            self.steps_by_k.get(self.current_k, 0) + 1
        )
        if self._gauge is not None:
            try:
                self._gauge.set(self.current_k)
            except Exception:
                pass
        return self.current_k

    def stats(self) -> dict[str, Any]:
        return {
            "current_k": self.current_k,
            "max_k": self.max_k,
            "min_k": self.min_k,
            "pos_ema": [round(x, 4) for x in self.pos_ema],
            "pos_obs": list(self.pos_obs),
            "total_switches": self.total_switches,
            "steps_by_k": dict(self.steps_by_k),
        }


def resolve_dynamic_mtp_env_overrides() -> dict[str, Any]:
    """Read optional ``VLLM_DYNAMIC_MTP*`` env overrides for SpeculativeConfig."""
    out: dict[str, Any] = {}
    if os.getenv("VLLM_DYNAMIC_MTP", "0") == "1":
        out["dynamic_mtp_enabled"] = True
    min_k_raw = os.getenv("VLLM_DYNAMIC_MTP_MIN_K")
    if min_k_raw is not None and min_k_raw.strip() != "":
        out["dynamic_mtp_min_tokens"] = int(min_k_raw.strip())
    sched_raw = os.getenv("VLLM_DYNAMIC_MTP_SCHEDULE")
    if sched_raw is not None and sched_raw.strip() != "":
        out["num_speculative_tokens_per_batch_size"] = (
            parse_dynamic_mtp_schedule_env(sched_raw.strip())
        )
    return out
