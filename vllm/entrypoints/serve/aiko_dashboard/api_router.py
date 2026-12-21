# SPDX-License-Identifier: Apache-2.0
"""FastAPI router and zero-overhead streaming ASGI monitor for Aiko Dashboard."""
from __future__ import annotations

import asyncio
import json
import mimetypes
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from .state import ENGINE_NAME, AikoDashboardState

WEB_DIR = Path(__file__).resolve().parent / "web"
FONTS_DIR = WEB_DIR / "fonts"

MONITORED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
    }
)

MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".txt": "text/plain; charset=utf-8",
}


def _safe_file(base: Path, rel_path: str) -> Path | None:
    try:
        base_r = base.resolve()
        target = (base_r / rel_path).resolve()
        target.relative_to(base_r)
        if target.is_file():
            return target
    except (ValueError, OSError):
        pass
    return None


def _media_type(path: Path) -> str:
    return MIME_MAP.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"


class AikoMonitorMiddleware:
    """Pure ASGI middleware that monitors OpenAI/Anthropic inference calls with zero SSE buffering delay."""

    def __init__(self, app, state: AikoDashboardState):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        path = (scope.get("path") or "").rstrip("/")
        if path not in MONITORED_PATHS:
            await self.app(scope, receive, send)
            return

        # Read request body once and replay it cleanly to downstream FastAPI handler.
        body_chunks: list[bytes] = []
        more = True
        while more:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            chunk = msg.get("body", b"")
            if chunk:
                body_chunks.append(chunk)
            more = msg.get("more_body", False)
        full_body = b"".join(body_chunks)

        try:
            req_json = json.loads(full_body.decode("utf-8", errors="replace"))
            if not isinstance(req_json, dict):
                req_json = {}
        except Exception:
            req_json = {}

        rec = self.state.begin_request(path, req_json)
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        status_code = 200
        is_sse = False
        sse_buf = ""
        resp_chunks: list[bytes] = []
        resp_bytes = 0
        max_resp_bytes = 256 * 1024
        finished = False

        async def tap_send(message):
            nonlocal status_code, is_sse, sse_buf, resp_bytes, finished
            mtype = message["type"]
            if mtype == "http.response.start":
                status_code = int(message.get("status", 200))
                for k, v in message.get("headers") or []:
                    if k.lower() == b"content-type" and b"text/event-stream" in v.lower():
                        is_sse = True
                        break
                await send(message)
                return

            if mtype == "http.response.body":
                chunk = message.get("body", b"")
                # Forward downstream chunk immediately — zero latency added to TTFT/decode.
                await send(message)
                if chunk:
                    if is_sse:
                        sse_buf += chunk.decode("utf-8", errors="replace")
                        while "\n" in sse_buf:
                            line, sse_buf = sse_buf.split("\n", 1)
                            line = line.rstrip("\r")
                            if line:
                                self.state.feed_sse_line(rec, line)
                    elif resp_bytes < max_resp_bytes:
                        take = chunk[: max_resp_bytes - resp_bytes]
                        resp_chunks.append(take)
                        resp_bytes += len(take)
                if not message.get("more_body", False) and not finished:
                    finished = True
                    if is_sse and sse_buf.strip():
                        self.state.feed_sse_line(rec, sse_buf.strip())
                    raw = (
                        b"".join(resp_chunks).decode("utf-8", errors="replace")
                        if not is_sse
                        else None
                    )
                    self.state.finish_request(rec, status_code, raw_response=raw)
                return

            await send(message)

        try:
            await self.app(scope, replay_receive, tap_send)
        except Exception as exc:
            if not finished:
                finished = True
                self.state.finish_request(rec, 500, error_msg=str(exc))
            raise
        finally:
            if not finished:
                self.state.finish_request(rec, status_code)


def _make_router(state: AikoDashboardState) -> APIRouter:
    router = APIRouter()

    def _index_html() -> HTMLResponse:
        idx = WEB_DIR / "index.html"
        return HTMLResponse(
            content=idx.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    @router.get("/", include_in_schema=False)
    async def aiko_console_home():
        return _index_html()

    @router.get("/api-monitor", include_in_schema=False)
    async def aiko_requests_monitor():
        return _index_html()

    @router.get("/web/{asset_path:path}", include_in_schema=False)
    async def aiko_web_asset(asset_path: str):
        fp = _safe_file(WEB_DIR, asset_path)
        if fp is None:
            return JSONResponse({"error": {"message": "asset not found"}}, status_code=404)
        return FileResponse(fp, media_type=_media_type(fp))

    @router.get("/fonts/{font_path:path}", include_in_schema=False)
    async def aiko_font_asset(font_path: str):
        fp = _safe_file(FONTS_DIR, font_path)
        if fp is None:
            return JSONResponse({"error": {"message": "font not found"}}, status_code=404)
        return FileResponse(
            fp,
            media_type=_media_type(fp),
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @router.get("/status", include_in_schema=False)
    async def aiko_status():
        return JSONResponse(state.snapshot())

    @router.get("/props", include_in_schema=False)
    async def aiko_props():
        snap = state.snapshot()
        return JSONResponse(
            {
                "default_generation_settings": {
                    "n_ctx": snap["engine"]["max_context"],
                    "params": {"n_predict": -1},
                },
                "total_slots": snap["live"]["slots"]["total"],
                "model_alias": snap["engine"]["model"],
                "modalities": {"vision": False, "video": False},
                "models_autoload": False,
                "is_sleeping": not state._engine_loaded(),
                "build_info": f"{ENGINE_NAME} ({snap['engine']['version']})",
                "basalt": {"version": snap["engine"]["version"], "capabilities": ["logprobs"]},
            }
        )

    @router.get("/api/state/stream", include_in_schema=False)
    async def aiko_state_stream(request: Request):
        async def gen():
            version = 0
            # Emit initial snapshot right away.
            initial = json.dumps(state.snapshot(), ensure_ascii=False)
            yield f"event: state\ndata: {initial}\n\n"
            while not await request.is_disconnected():
                nxt_v, payload = await asyncio.to_thread(
                    state.wait_next_frame, version, 10.0
                )
                if payload is not None:
                    version = nxt_v
                    yield f"event: state\ndata: {payload}\n\n"
                else:
                    yield ": heartbeat\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/api/logs", include_in_schema=False)
    async def aiko_logs(
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=300, ge=1, le=500),
    ):
        lines, last = state.logs.since(after, limit)
        return JSONResponse({"lines": lines, "last": last})

    @router.get("/api/logs/stream", include_in_schema=False)
    async def aiko_logs_stream(
        request: Request,
        after: int | None = Query(default=None, ge=0),
        limit: int = Query(default=300, ge=1, le=500),
        instance: str | None = Query(default=None),
    ):
        async def gen():
            cur_after = after
            cur_inst = instance
            first = True
            last_hb = time.monotonic()
            while not await request.is_disconnected():
                data = state.logs.snapshot(cur_after, limit, cur_inst)
                if first or data["lines"] or data["reset"]:
                    yield f"event: logs\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    cur_after = data["next"]
                    cur_inst = data["instance_id"]
                    first = False
                    last_hb = time.monotonic()
                elif time.monotonic() - last_hb >= 10.0:
                    yield ": heartbeat\n\n"
                    last_hb = time.monotonic()
                await asyncio.sleep(0.35)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/api/monitor", include_in_schema=False)
    async def aiko_monitor(id: str | None = Query(default=None)):
        snap = state.monitor_snapshot(id)
        if snap is None:
            return JSONResponse({"error": {"message": "request not found"}}, status_code=404)
        return JSONResponse(snap)

    @router.post("/api/monitor/clear", include_in_schema=False)
    async def aiko_monitor_clear():
        return JSONResponse(state.monitor_clear())

    @router.post("/api/pricing", include_in_schema=False)
    async def aiko_pricing(request: Request):
        body = await request.json()
        return JSONResponse(state.update_pricing(body if isinstance(body, dict) else {}))

    @router.post("/api/totals-reset", include_in_schema=False)
    async def aiko_totals_reset():
        return JSONResponse(state.reset_totals())

    @router.get("/api/aiko/config", include_in_schema=False)
    @router.get("/api/salty/config", include_in_schema=False)
    async def aiko_config():
        return JSONResponse(state.settings_view())

    @router.get("/api/bench/metrics", include_in_schema=False)
    async def aiko_bench_metrics():
        from .state import _read_prometheus_metrics

        prom = _read_prometheus_metrics()
        # Also pull spec_decode_num_drafts_total directly if present
        drafts = 0.0
        try:
            from vllm.v1.metrics.prometheus import get_prometheus_registry

            for metric in get_prometheus_registry().collect():
                if metric.name.startswith("vllm:spec_decode_num_drafts"):
                    for sample in metric.samples:
                        if sample.name == "vllm:spec_decode_num_drafts_total" and isinstance(sample.value, (int, float)):
                            drafts += float(sample.value)
        except Exception:
            pass
        return JSONResponse(
            {
                "prefix_cache_hits": float(prom.get("vllm:prefix_cache_hits_total", 0.0)),
                "prefix_cache_queries": float(prom.get("vllm:prefix_cache_queries_total", 0.0)),
                "spec_drafts": drafts,
                "spec_draft_tokens": float(prom.get("vllm:spec_decode_num_draft_tokens_total", 0.0)),
                "spec_accepted_tokens": float(prom.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)),
                "dynamic_mtp_k": prom.get("vllm:dynamic_mtp_current_k"),
            }
        )

    @router.get("/api/aiko/ssd-budget", include_in_schema=False)
    async def aiko_ssd_budget(
        profile: str | None = Query(default=None),
    ):
        import os as _os

        env_report = _os.getenv("AIKO_SSD_REPORT_PATH")
        candidates = [
            Path(profile) if profile else None,
            Path(env_report) if env_report else None,
            Path(__file__).resolve().parents[4] / "win-sm120" / "ssd_expert_limit_report.json",
            Path(__file__).resolve().parents[4] / "win-sm120" / "aiko_tuned_profile.json",
            Path.cwd() / "win-sm120" / "ssd_expert_limit_report.json",
        ]
        for p in candidates:
            if p is not None and p.is_file():
                try:
                    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
                except Exception as exc:
                    return JSONResponse({"error": str(exc)}, status_code=500)
        return JSONResponse(
            {
                "status": "not_calibrated",
                "message": "Run win-sm120/ssd_expert_limit.py to generate ssd_expert_limit_report.json.",
            },
            status_code=200,
        )

    @router.get("/api/docs/search", include_in_schema=False)
    async def aiko_docs_search(q: str = Query(default="")):
        return JSONResponse({"results": state.search_docs(q)})

    @router.get("/api/docs/read", include_in_schema=False)
    async def aiko_docs_read(path: str = Query(default=""), section: str | None = Query(default=None)):
        return JSONResponse(state.read_doc(path, section))

    @router.post("/sleep", include_in_schema=False)
    async def aiko_sleep(request: Request):
        ec = getattr(request.app.state, "engine_client", None)
        if ec is not None and hasattr(ec, "sleep"):
            await ec.sleep(level=1)
            return JSONResponse({"ok": True, "state": "asleep"})
        return JSONResponse(
            {"error": {"message": "sleep mode is not enabled on this engine"}},
            status_code=400,
        )

    @router.post("/wake", include_in_schema=False)
    async def aiko_wake(request: Request):
        ec = getattr(request.app.state, "engine_client", None)
        if ec is not None and hasattr(ec, "wake_up"):
            await ec.wake_up()
            return JSONResponse({"ok": True, "state": "awake"})
        return JSONResponse(
            {"error": {"message": "sleep mode is not enabled on this engine"}},
            status_code=400,
        )

    @router.post("/v1/load", include_in_schema=False)
    async def aiko_load():
        return JSONResponse({"ok": True, "message": "Model is already loaded in vLLM."})

    @router.post("/v1/unload", include_in_schema=False)
    async def aiko_unload():
        return JSONResponse(
            {"error": {"message": "Dynamic unload is not supported in single-model vLLM mode."}},
            status_code=400,
        )

    return router


def attach_aiko_dashboard(app: FastAPI) -> AikoDashboardState:
    """Attach the Aiko Super Inference Engine dashboard routes and ASGI monitor."""
    existing = getattr(app.state, "aiko_dashboard_state", None)
    if isinstance(existing, AikoDashboardState):
        return existing
    state = AikoDashboardState(app=app)
    app.state.aiko_dashboard_state = state
    app.include_router(_make_router(state))
    app.add_middleware(AikoMonitorMiddleware, state=state)
    return state
