# SPDX-License-Identifier: Apache-2.0
"""Aiko Super Inference Engine — built-in web dashboard for vLLM.

UI adapted from Basalt (MIT License, see web/LICENSE_BASALT_MIT.txt),
rebranded and themed in Midnight Blue & Pastel Sakura Pink for
native Windows SM120a / SM89 / SM86 vLLM serving.
"""

from .api_router import attach_aiko_dashboard
from .state import AikoDashboardState

__all__ = ["AikoDashboardState", "attach_aiko_dashboard"]
