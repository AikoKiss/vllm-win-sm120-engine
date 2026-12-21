# SPDX-License-Identifier: Apache-2.0
"""Standalone launcher / preview server for the Aiko Super Inference Engine dashboard.

Note: The dashboard is also built directly into ``vllm serve`` at ``/`` and
``/api-monitor`` (disable with ``VLLM_AIKO_DASHBOARD=0``). This helper lets you
preview the live NVML + system telemetry dashboard standalone on a free port.
"""
from __future__ import annotations

import argparse
import os
import sys

from fastapi import FastAPI
import uvicorn

from vllm.entrypoints.serve.aiko_dashboard import attach_aiko_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aiko Super Inference Engine standalone dashboard server"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8109)
    parser.add_argument("--model", default=os.getenv("VLLM_SERVED_MODEL_NAME", "NemoChonk-Nano-95B-A7B-Preview"))
    args = parser.parse_args()

    os.environ.setdefault("VLLM_SERVED_MODEL_NAME", args.model)
    app = FastAPI(title="Aiko Super Inference Engine")
    app.state.aiko_preview_loaded = True
    state = attach_aiko_dashboard(app)
    state.logs.push("info", "aiko", f"Standalone preview listening on http://{args.host}:{args.port}/ (LAN: http://192.168.0.101:{args.port}/)")

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "Aiko Super Inference Engine"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": state.snapshot()["models"]}

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
