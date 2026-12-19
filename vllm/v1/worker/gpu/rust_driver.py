# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy loader for the in-process Rust 2-frame CUDA graph driver (`vllm_rust_driver.pyd`)."""

import os
import sys
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_DRIVER_LOADED = False
_DRIVER_MOD: Any | None = None
_SPIN_LIMIT_US: int = 15000


def is_rust_driver_enabled() -> bool:
    return sys.platform == "win32" and os.getenv("VLLM_WIN_RUST_GRAPH_DRIVER", "1") != "0"


def get_spin_limit_us() -> int:
    return _SPIN_LIMIT_US


def get_rust_driver() -> Any | None:
    """Return the loaded `vllm_rust_driver` PyO3 module, or `None` if unavailable/disabled."""
    global _DRIVER_LOADED, _DRIVER_MOD, _SPIN_LIMIT_US
    if _DRIVER_LOADED:
        return _DRIVER_MOD
    _DRIVER_LOADED = True

    if not is_rust_driver_enabled():
        return None

    try:
        _SPIN_LIMIT_US = max(0, int(os.getenv("VLLM_WIN_RUST_SPIN_US", "15000")))
    except ValueError:
        _SPIN_LIMIT_US = 15000

    try:
        from vllm.v1.worker.gpu import vllm_rust_driver as mod  # type: ignore[attr-defined]

        caps = mod.init_driver()
        if not caps.get("driver_ok", False):
            logger.warning("Rust CUDA graph driver loaded but nvcuda.dll init failed.")
            return None
        _DRIVER_MOD = mod
        logger.info(
            "Rust 2-frame CUDA graph driver active (batch_memcpy=%s, spin_us=%d).",
            bool(caps.get("has_batch_memcpy", False)),
            _SPIN_LIMIT_US,
        )
        return _DRIVER_MOD
    except (ImportError, OSError) as exc:
        logger.debug("Rust CUDA graph driver unavailable: %s", exc)
        return None
