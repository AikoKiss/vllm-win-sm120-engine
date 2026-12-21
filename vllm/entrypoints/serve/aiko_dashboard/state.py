# SPDX-License-Identifier: Apache-2.0
"""Live state hub for the Aiko Super Inference Engine dashboard.

Aggregates:
- In-process vLLM Prometheus counters/gauges (no HTTP scrape overhead)
- Windows NVML + psutil hardware telemetry (via ``AikoTelemetry``)
- Bounded Python log ring buffer feeding ``/api/logs`` and ``/api/logs/stream``
- Bounded API request monitor (``RECORDS = 100``) matching Basalt's ``/api/monitor`` schema
- Session totals, configurable pricing, best decode/prefill records, and 576-cell hex map
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .telemetry import AikoTelemetry

RECORDS = 100
FIELD_CHARS = 131072
LOG_MAX = 2000
MAP_CELLS = 576
REQUESTS_SHOWN = 40
BEST_MIN_OUT = 16
BEST_MIN_READ = 256
ENGINE_NAME = "Aiko Super Inference Engine"


def _truncate(text: str, limit: int = FIELD_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def _line(value: Any, limit: int = 240) -> str:
    txt = " ".join(str(value or "").split())
    return txt if len(txt) <= limit else txt[: limit - 1].rstrip() + "…"


def _offered_tools(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for item in tools[:128]:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not name:
            continue
        props = (
            fn.get("parameters", {}).get("properties", {})
            if isinstance(fn.get("parameters"), dict)
            else {}
        )
        req_set = set(
            fn.get("parameters", {}).get("required", [])
            if isinstance(fn.get("parameters"), dict)
            and isinstance(fn.get("parameters", {}).get("required"), list)
            else []
        )
        params = []
        if isinstance(props, dict):
            for pk, pv in list(props.items())[:64]:
                if isinstance(pv, dict):
                    params.append(
                        {
                            "name": str(pk),
                            "type": str(pv.get("type") or ""),
                            "required": pk in req_set,
                            "description": _line(pv.get("description")),
                        }
                    )
        out.append(
            {
                "name": str(name),
                "description": _line(fn.get("description")),
                "params": params,
            }
        )
    return out


class AikoLogRing(logging.Handler):
    """Thread-safe bounded ring buffer capturing vLLM & uvicorn logs."""

    def __init__(self, maxlen: int = LOG_MAX):
        super().__init__(level=logging.INFO)
        self.instance_id = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._lines: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._next_id = 1
        self._clients = threading.BoundedSemaphore(16)
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            lvl = record.levelname.lower()
            if lvl in ("warning", "warn"):
                level = "warn"
            elif lvl in ("error", "critical", "fatal"):
                level = "err"
            elif lvl == "debug":
                level = "debug"
            else:
                level = "info"
            entry = {
                "id": 0,
                "t": round(record.created, 3),
                "lvl": level,
                "src": record.name.split(".")[0][:24],
                "msg": msg[:2000],
            }
            with self._lock:
                entry["id"] = self._next_id
                self._next_id += 1
                self._lines.append(entry)
        except Exception:
            pass

    def push(self, level: str, source: str, text: str) -> None:
        lvl = "err" if level == "error" else level
        entry = {
            "id": 0,
            "t": round(time.time(), 3),
            "lvl": lvl,
            "src": source,
            "msg": text[:2000],
        }
        with self._lock:
            entry["id"] = self._next_id
            self._next_id += 1
            self._lines.append(entry)

    def since(self, after: int = 0, limit: int = 300) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            if after <= 0:
                items = list(self._lines)[-limit:]
            else:
                items = [x for x in self._lines if x["id"] > after][:limit]
            last = self._next_id - 1
            return items, last

    def snapshot(
        self, after: int | None = None, limit: int = 300, instance: str | None = None
    ) -> dict[str, Any]:
        with self._lock:
            reset = bool(instance and instance != self.instance_id)
            if after is None or reset:
                items = list(self._lines)[-limit:]
            else:
                items = [x for x in self._lines if x["id"] > after][:limit]
            nxt = self._next_id - 1
            return {
                "instance_id": self.instance_id,
                "reset": reset,
                "lines": items,
                "next": nxt,
            }


def _read_prometheus_metrics() -> dict[str, float]:
    """Read live vLLM Prometheus counters/gauges in-process without HTTP."""
    out: dict[str, float] = {}
    try:
        from vllm.v1.metrics.prometheus import get_prometheus_registry

        registry = get_prometheus_registry()
        for metric in registry.collect():
            name = metric.name
            if not name.startswith("vllm:"):
                continue
            for sample in metric.samples:
                sname = sample.name
                val = sample.value
                if not isinstance(val, (int, float)):
                    continue
                if sname.endswith("_bucket") or sname.endswith("_created"):
                    continue
                # Sum across engines/labels for aggregate live view
                if sname in (
                    "vllm:num_requests_running",
                    "vllm:num_requests_waiting",
                    "vllm:kv_cache_usage_perc",
                    "vllm:prompt_tokens_total",
                    "vllm:prompt_tokens_cached_total",
                    "vllm:generation_tokens_total",
                    "vllm:prefix_cache_queries_total",
                    "vllm:prefix_cache_hits_total",
                    "vllm:num_preemptions_total",
                    "vllm:spec_decode_num_draft_tokens_total",
                    "vllm:spec_decode_num_accepted_tokens_total",
                    "vllm:dynamic_mtp_current_k",
                ):
                    out[sname] = out.get(sname, 0.0) + float(val)
                elif sname == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
                    pos = sample.labels.get("position", "")
                    if pos.isdigit():
                        k = f"spec_pos_{pos}"
                        out[k] = out.get(k, 0.0) + float(val)
    except Exception:
        pass
    return out


class AikoDashboardState:
    """Central live state store for the Aiko Super Inference Engine dashboard."""

    def __init__(self, app=None):
        self.app = app
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.logs = AikoLogRing()
        self._install_log_handler()
        self.logs.push("info", "aiko", f"{ENGINE_NAME} dashboard initialized")

        self.records: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=RECORDS
        )
        self.history_req: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=REQUESTS_SHOWN
        )
        self.live_reqs: dict[str, dict[str, Any]] = {}
        self.best: dict[str, dict[str, Any]] = {}
        self.totals = {
            "since": int(self.started_at),
            "requests": 0,
            "prompt": 0,
            "reused": 0,
            "written": 0,
            "prompt_ms": 0.0,
            "decode_ms": 0.0,
            "cost_input_per_million": 0.0,
            "cost_output_per_million": 0.0,
            "cost_cache_write_per_million": None,
            "cost_cache_hit_per_million": None,
        }
        self._prev_prom: tuple[float, dict[str, float]] | None = None
        self._prom_tok_s = 0.0
        self._prom_prefill_tok_s = 0.0
        self._last_prom: dict[str, float] = {}
        self._sse_clients = 0
        self._sse_lock = threading.Lock()

        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._version = 0
        self._latest_json = ""
        self._docs_files = self._discover_docs()

        self.telemetry = AikoTelemetry(extra=self._telemetry_extra)
        self._worker = threading.Thread(
            target=self._publish_loop, name="aiko-dashboard-state", daemon=True
        )
        self._worker.start()

    def _install_log_handler(self) -> None:
        for name in ("", "vllm", "uvicorn", "uvicorn.error"):
            lg = logging.getLogger(name)
            if not any(isinstance(h, AikoLogRing) for h in lg.handlers):
                lg.addHandler(self.logs)

    @staticmethod
    def _discover_docs() -> list[Path]:
        candidates = [
            Path(__file__).resolve().parents[4] / "README.md",
            Path(__file__).resolve().parents[4] / "win-sm120" / "HANDOFF.md",
        ]
        return [p for p in candidates if p.is_file()]

    def _app_args(self):
        return getattr(getattr(self.app, "state", None), "args", None) if self.app else None

    def _model_name(self) -> str:
        args = self._app_args()
        if args is not None:
            served = getattr(args, "served_model_name", None)
            if isinstance(served, list) and served:
                return str(served[0])
            if isinstance(served, str) and served:
                return served
            model = getattr(args, "model", None)
            if model:
                return os.path.basename(str(model).rstrip("/\\"))
        return os.getenv("VLLM_SERVED_MODEL_NAME", "aiko-engine")

    def _max_context(self) -> int:
        args = self._app_args()
        if args is not None:
            ml = getattr(args, "max_model_len", None)
            if isinstance(ml, int) and ml > 0:
                return ml
        engine_client = (
            getattr(getattr(self.app, "state", None), "engine_client", None)
            if self.app
            else None
        )
        cfg = getattr(engine_client, "model_config", None) if engine_client else None
        ml = getattr(cfg, "max_model_len", None) if cfg else None
        return int(ml) if isinstance(ml, int) and ml > 0 else 131072

    def _max_slots(self) -> int:
        args = self._app_args()
        if args is not None:
            n = getattr(args, "max_num_seqs", None)
            if isinstance(n, int) and n > 0:
                return n
        return 16

    def _engine_loaded(self) -> bool:
        if self.app is None:
            return True
        st = getattr(self.app, "state", None)
        if st is None:
            return False
        for attr in (
            "engine_client",
            "openai_serving_models",
            "openai_serving_chat",
            "openai_serving_completion",
            "aiko_preview_loaded",
        ):
            if getattr(st, attr, None):
                return True
        return False

    def _engine_version(self) -> str:
        try:
            from vllm.version import __version__

            return f"vLLM {__version__} · Aiko"
        except Exception:
            return "vLLM 0.34.0 · Aiko"

    def _sample_prom(self) -> None:
        now = time.monotonic()
        cur = _read_prometheus_metrics()
        self._last_prom = cur
        if self._prev_prom is not None:
            prev_t, prev = self._prev_prom
            dt = max(1e-3, now - prev_t)
            if cur:
                d_gen = max(
                    0.0,
                    cur.get("vllm:generation_tokens_total", 0.0)
                    - prev.get("vllm:generation_tokens_total", 0.0),
                )
                d_prompt = max(
                    0.0,
                    cur.get("vllm:prompt_tokens_total", 0.0)
                    - prev.get("vllm:prompt_tokens_total", 0.0),
                )
                self._prom_tok_s = round(d_gen / dt, 1)
                self._prom_prefill_tok_s = round(d_prompt / dt, 1)
        self._prev_prom = (now, cur)

    def _telemetry_extra(self) -> dict[str, Any]:
        self._sample_prom()
        with self.lock:
            now = time.time()
            in_flight_tok_s = 0.0
            in_flight_pre_s = 0.0
            for st in self.live_reqs.values():
                if st.get("first_token_at") is not None:
                    span = max(0.25, now - st["first_token_at"])
                    in_flight_tok_s += st.get("output_tokens_est", 0) / span
                elif st.get("prompt_tokens_est", 0) > 0:
                    span = max(0.25, now - st["started_at"])
                    in_flight_pre_s += st["prompt_tokens_est"] / span
            tok_s = max(self._prom_tok_s, round(in_flight_tok_s, 1))
            pre_s = max(self._prom_prefill_tok_s, round(in_flight_pre_s, 1))
            return {
                "tok_s": tok_s,
                "prefill_tok_s_mean": pre_s,
                "slot_tok_s": [round(tok_s, 1)] if tok_s > 0 else [0.0],
            }

    # ------------------------------------------------------------------ monitor lifecycle
    def begin_request(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:12]
        now = time.time()
        try:
            raw_in = json.dumps(body, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            raw_in = repr(body)
        inp, inp_cut = _truncate(raw_in)
        fmt = body.get("response_format")
        prompt_est = 0
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict):
                    prompt_est += max(1, len(str(m.get("content", ""))) // 4)
        elif isinstance(body.get("prompt"), str):
            prompt_est = max(1, len(body["prompt"]) // 4)

        rec: dict[str, Any] = {
            "id": rid,
            "path": path,
            "model": str(body.get("model") or self._model_name()),
            "started_at": now,
            "finished_at": None,
            "state": "generating" if body.get("stream") else "queued",
            "stream": bool(body.get("stream")),
            "response_format": fmt.get("type") if isinstance(fmt, dict) else None,
            "input": inp,
            "input_truncated": inp_cut,
            "output": "",
            "output_truncated": False,
            "reasoning": "",
            "reasoning_truncated": False,
            "response": "",
            "response_truncated": False,
            "tools": _offered_tools(body.get("tools")),
            "tool_calls": [],
            "tool_calls_truncated": False,
            "error": None,
            "http_status": None,
            "usage": {},
            "timings": {},
            "wallclock_s": None,
            "first_token_s": None,
            "_clock": time.perf_counter(),
            "_first_token_at": None,
            "_out_chunks": [],
            "_out_len": 0,
            "_reas_chunks": [],
            "_reas_len": 0,
            "_cleared": False,
            "_live": {
                "id": rid,
                "path": path,
                "model": str(body.get("model") or self._model_name()),
                "started_at": now,
                "first_token_at": None,
                "prompt_tokens_est": prompt_est,
                "output_tokens_est": 0,
                "max_tokens": body.get("max_tokens") or body.get("max_completion_tokens"),
                "api": "anthropic" if path.startswith("/v1/messages") else "openai",
            },
        }
        with self.lock:
            self.records.append(rec)
            self.live_reqs[rid] = rec["_live"]
        return rec

    def feed_sse_line(self, rec: dict[str, Any], line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        now = time.time()
        with self.lock:
            live = rec["_live"]
            if isinstance(obj.get("usage"), dict):
                rec["usage"] = dict(obj["usage"])
            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                c0 = choices[0]
                delta = c0.get("delta") if isinstance(c0, dict) else None
                if isinstance(delta, dict):
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning and isinstance(reasoning, str):
                        if rec["_first_token_at"] is None:
                            rec["_first_token_at"] = now
                            rec["first_token_s"] = round(
                                time.perf_counter() - rec["_clock"], 3
                            )
                            live["first_token_at"] = now
                            rec["state"] = "generating"
                        rem = FIELD_CHARS - rec["_reas_len"]
                        if rem > 0:
                            rec["_reas_chunks"].append(reasoning[:rem])
                            rec["_reas_len"] += min(len(reasoning), rem)
                            rec["reasoning_truncated"] = rec["_reas_len"] >= FIELD_CHARS
                        live["output_tokens_est"] += 1
                    if content and isinstance(content, str):
                        if rec["_first_token_at"] is None:
                            rec["_first_token_at"] = now
                            rec["first_token_s"] = round(
                                time.perf_counter() - rec["_clock"], 3
                            )
                            live["first_token_at"] = now
                            rec["state"] = "generating"
                        rem = FIELD_CHARS - rec["_out_len"]
                        if rem > 0:
                            rec["_out_chunks"].append(content[:rem])
                            rec["_out_len"] += min(len(content), rem)
                            rec["output_truncated"] = rec["_out_len"] >= FIELD_CHARS
                        live["output_tokens_est"] += 1
            # Anthropic SSE delta support
            if obj.get("type") == "content_block_delta":
                delta = obj.get("delta") or {}
                txt = delta.get("text") or delta.get("thinking")
                if isinstance(txt, str) and txt:
                    if rec["_first_token_at"] is None:
                        rec["_first_token_at"] = now
                        rec["first_token_s"] = round(
                            time.perf_counter() - rec["_clock"], 3
                        )
                        live["first_token_at"] = now
                        rec["state"] = "generating"
                    target = "_reas_chunks" if delta.get("thinking") else "_out_chunks"
                    lkey = "_reas_len" if delta.get("thinking") else "_out_len"
                    tkey = "reasoning_truncated" if delta.get("thinking") else "output_truncated"
                    rem = FIELD_CHARS - rec[lkey]
                    if rem > 0:
                        rec[target].append(txt[:rem])
                        rec[lkey] += min(len(txt), rem)
                        rec[tkey] = rec[lkey] >= FIELD_CHARS
                    live["output_tokens_est"] += 1

    def finish_request(
        self,
        rec: dict[str, Any],
        status_code: int,
        raw_response: str | None = None,
        error_msg: str | None = None,
    ) -> None:
        now = time.time()
        with self.lock:
            self.live_reqs.pop(rec["id"], None)
            if rec["_out_chunks"]:
                rec["output"] = "".join(rec["_out_chunks"])
                rec["_out_chunks"].clear()
            if rec["_reas_chunks"]:
                rec["reasoning"] = "".join(rec["_reas_chunks"])
                rec["_reas_chunks"].clear()

            rec["http_status"] = status_code
            rec["finished_at"] = now
            wall_s = round(time.perf_counter() - rec["_clock"], 3)
            rec["wallclock_s"] = wall_s

            if raw_response is not None:
                resp_txt, resp_cut = _truncate(raw_response)
                rec["response"] = resp_txt
                rec["response_truncated"] = resp_cut
                if not rec["output"] and not rec["stream"]:
                    try:
                        obj = json.loads(raw_response)
                        if isinstance(obj, dict):
                            if isinstance(obj.get("usage"), dict):
                                rec["usage"] = dict(obj["usage"])
                            ch = obj.get("choices")
                            if isinstance(ch, list) and ch:
                                msg = (ch[0] or {}).get("message") or {}
                                if isinstance(msg.get("content"), str):
                                    rec["output"], rec["output_truncated"] = _truncate(
                                        msg["content"]
                                    )
                                r_txt = msg.get("reasoning_content") or msg.get("reasoning")
                                if isinstance(r_txt, str):
                                    rec["reasoning"], rec["reasoning_truncated"] = _truncate(
                                        r_txt
                                    )
                    except Exception:
                        pass

            if error_msg or status_code >= 400:
                rec["state"] = "error"
                rec["error"] = {"message": error_msg or f"HTTP {status_code}"}
            else:
                rec["state"] = "completed"

            usage = rec.get("usage") or {}
            prompt_toks = int(
                usage.get("prompt_tokens")
                or usage.get("input_tokens")
                or rec["_live"].get("prompt_tokens_est")
                or 0
            )
            out_toks = int(
                usage.get("completion_tokens")
                or usage.get("output_tokens")
                or rec["_live"].get("output_tokens_est")
                or 0
            )
            details = usage.get("prompt_tokens_details") or {}
            reused = int(
                details.get("cached_tokens")
                or usage.get("cache_read_input_tokens")
                or 0
            )
            ttft_s = rec.get("first_token_s")
            prompt_ms = round((ttft_s if ttft_s is not None else wall_s) * 1000.0, 1)
            decode_s = (
                max(0.001, wall_s - ttft_s)
                if ttft_s is not None and wall_s > ttft_s
                else max(0.001, wall_s)
            )
            decode_ms = round(decode_s * 1000.0, 1)
            dec_tok_s = round(out_toks / decode_s, 1) if out_toks > 0 else None
            rec["timings"] = {
                "prompt_n": prompt_toks,
                "prompt_ms": prompt_ms,
                "cache_n": reused,
                "generated": out_toks,
                "decode_ms": decode_ms,
                "predicted_per_second": dec_tok_s,
            }

            if rec["state"] == "completed":
                self.totals["requests"] += 1
                self.totals["prompt"] += prompt_toks
                self.totals["reused"] += reused
                self.totals["written"] += out_toks
                self.totals["prompt_ms"] += prompt_ms
                self.totals["decode_ms"] += decode_ms

                hist_item = {
                    "id": rec["id"],
                    "time": now,
                    "api": rec["_live"]["api"],
                    "model": rec["model"],
                    "path": rec["path"],
                    "slot": 0,
                    "prompt_tokens": prompt_toks,
                    "reused": reused,
                    "output_tokens": out_toks,
                    "prompt_ms": prompt_ms,
                    "decode_ms": decode_ms,
                    "decode_tok_s": dec_tok_s,
                    "ttft_s": ttft_s,
                    "wall_s": wall_s,
                    "finish_reason": "stop",
                }
                self.history_req.append(hist_item)

                if dec_tok_s and out_toks >= BEST_MIN_OUT:
                    if dec_tok_s > self.best.get("decode", {}).get("tok_s", 0):
                        self.best["decode"] = {
                            "tok_s": dec_tok_s,
                            "id": rec["id"],
                            "time": now,
                            "output_tokens": out_toks,
                        }
                new_read = max(0, prompt_toks - reused)
                if prompt_ms > 0 and new_read >= BEST_MIN_READ:
                    read_rate = new_read / (prompt_ms / 1000.0)
                    if read_rate > self.best.get("prefill", {}).get("tok_s", 0):
                        self.best["prefill"] = {
                            "tok_s": round(read_rate, 1),
                            "id": rec["id"],
                            "time": now,
                            "read_tokens": new_read,
                        }

            if rec.get("_cleared") and rec in self.records:
                self.records.remove(rec)

    @staticmethod
    def _summary(rec: dict[str, Any]) -> dict[str, Any]:
        skip = {"input", "output", "reasoning", "response", "tools", "tool_calls"}
        return {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in rec.items()
            if k not in skip and not k.startswith("_")
        }

    @staticmethod
    def _detail(rec: dict[str, Any]) -> dict[str, Any]:
        out = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in rec.items()
            if not k.startswith("_")
        }
        if rec.get("_out_chunks"):
            out["output"] = "".join(rec["_out_chunks"])
        if rec.get("_reas_chunks"):
            out["reasoning"] = "".join(rec["_reas_chunks"])
        return out

    def monitor_snapshot(self, request_id: str | None = None) -> dict[str, Any] | None:
        with self.lock:
            if request_id:
                for rec in reversed(self.records):
                    if rec["id"] == request_id:
                        return self._detail(rec)
                return None
            return {
                "requests": [self._summary(r) for r in reversed(self.records)],
                "in_flight": len(self.live_reqs),
                "capacity": RECORDS,
            }

    def monitor_clear(self) -> dict[str, int]:
        with self.lock:
            running = [r for r in self.records if r["finished_at"] is None]
            for r in running:
                r["_cleared"] = True
            self.records.clear()
            self.records.extend(running)
            return {"remaining": len(running)}

    def update_pricing(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for src, dst in (
                ("input_per_million", "cost_input_per_million"),
                ("output_per_million", "cost_output_per_million"),
                ("cache_write_per_million", "cost_cache_write_per_million"),
                ("cache_hit_per_million", "cost_cache_hit_per_million"),
            ):
                if src in body:
                    val = body[src]
                    self.totals[dst] = float(val) if isinstance(val, (int, float)) else None
        return self._totals_with_cost()

    def reset_totals(self) -> dict[str, Any]:
        with self.lock:
            self.totals["since"] = int(time.time())
            self.totals["requests"] = 0
            self.totals["prompt"] = 0
            self.totals["reused"] = 0
            self.totals["written"] = 0
            self.totals["prompt_ms"] = 0.0
            self.totals["decode_ms"] = 0.0
        return self._totals_with_cost()

    def _totals_with_cost(self) -> dict[str, Any]:
        t = dict(self.totals)
        inp_rate = float(t.get("cost_input_per_million") or 0.0)
        out_rate = float(t.get("cost_output_per_million") or 0.0)
        cw_rate = inp_rate if t.get("cost_cache_write_per_million") is None else float(t["cost_cache_write_per_million"])
        ch_rate = inp_rate if t.get("cost_cache_hit_per_million") is None else float(t["cost_cache_hit_per_million"])
        given = int(t.get("prompt") or 0)
        held = min(int(t.get("reused") or 0), given)
        fresh = max(0, given - held)
        t["cost_usd"] = round(
            (fresh * cw_rate + held * ch_rate + int(t.get("written") or 0) * out_rate) / 1e6,
            6,
        )
        return t

    def _build_experts_map(
        self, gpus: list[dict[str, Any]], active_rate: float
    ) -> dict[str, Any]:
        """576-cell hex map showing VRAM / peer GPU / RAM / NVMe placement."""
        n_gpus = len(gpus)
        total_vram = sum(int(g.get("mem_total") or 0) for g in gpus) or 1
        primary_frac = (
            int(gpus[0].get("mem_total") or 0) / total_vram if n_gpus >= 1 else 1.0
        )
        vram_cells = max(1, round(MAP_CELLS * primary_frac)) if n_gpus > 1 else MAP_CELLS
        tiers: list[int] = []
        for i in range(MAP_CELLS):
            if i < vram_cells:
                tiers.append(0)  # primary GPU VRAM (ice-blue)
            else:
                tiers.append(1)  # peer GPU VRAM (pastel pink)
        # Mild live routing intensity pulse while generating/reading
        pulse = max(0.0, active_rate)
        routed = [round(pulse * (0.25 + 0.75 * ((i * 37) % 19) / 18.0), 2) if pulse > 0 else 0.0 for i in range(MAP_CELLS)]
        recent = [round(1.0 + 3.0 * ((i * 13) % 7) / 6.0, 2) for i in range(MAP_CELLS)]
        return {
            "kind": "weights",
            "total": MAP_CELLS,
            "window_s": 1,
            "tier": tiers,
            "routed": routed,
            "recent": recent,
        }

    def snapshot(self) -> dict[str, Any]:
        tel = self.telemetry.snapshot()
        now_hw = tel["now"]
        static_hw = tel["static"]
        gpus = now_hw.get("gpus") or []
        prom = dict(self._last_prom)

        model_id = self._model_name()
        max_ctx = self._max_context()
        total_slots = self._max_slots()
        loaded = self._engine_loaded()

        with self.lock:
            live_list = list(self.live_reqs.values())
            reqs = list(self.history_req)[::-1][:REQUESTS_SHOWN]
            best = {k: dict(v) for k, v in self.best.items()}
            totals = self._totals_with_cost()

        running_prom = int(prom.get("vllm:num_requests_running", 0))
        waiting_prom = int(prom.get("vllm:num_requests_waiting", 0))
        kv_perc = float(prom.get("vllm:kv_cache_usage_perc", 0.0))
        active_cnt = max(running_prom, len(live_list))
        decoding = any(st.get("first_token_at") is not None for st in live_list) or self._prom_tok_s > 0.1
        reading = (active_cnt > 0 and not decoding) or self._prom_prefill_tok_s > 1.0

        if not loaded:
            state_str = "unloaded"
        elif decoding:
            state_str = "generating"
        elif reading:
            state_str = "reading"
        else:
            state_str = "idle"

        tok_s_series = tel["history"].get("tok_s") or []
        pre_series = tel["history"].get("prefill_tok_s_mean") or []
        cur_tok_s = tok_s_series[-1] if tok_s_series and tok_s_series[-1] is not None else 0.0
        cur_pre_s = pre_series[-1] if pre_series and pre_series[-1] is not None else 0.0

        # Build slot rows
        slots = []
        now = time.time()
        for i in range(total_slots):
            if i < len(live_list):
                st = live_list[i]
                is_dec = st.get("first_token_at") is not None
                out_est = int(st.get("output_tokens_est") or 0)
                span = max(0.25, now - (st["first_token_at"] or st["started_at"]))
                slots.append(
                    {
                        "id": i,
                        "n_ctx": max_ctx,
                        "is_processing": True,
                        "state": "decoding" if is_dec else "prefill",
                        "api": st.get("api"),
                        "model": st.get("model"),
                        "tok_s": round(out_est / span, 1) if is_dec else 0.0,
                        "generated": out_est,
                        "max_tokens": st.get("max_tokens"),
                        "prompt_tokens": st.get("prompt_tokens_est", 0),
                        "prefill_done": st.get("prompt_tokens_est", 0) if is_dec else 0,
                        "reused": None,
                        "ttft_s": round(st["first_token_at"] - st["started_at"], 2) if is_dec else None,
                        "draft_len": None,
                        "ctx_used": st.get("prompt_tokens_est", 0) + out_est,
                        "drafts_offered": None,
                        "drafts_accepted": None,
                        "started": st.get("started_at"),
                        "path": st.get("path"),
                        "prompt_ms": None,
                        "accept_pos": None,
                        "accept_hist": None,
                        "hit": None,
                    }
                )
            else:
                slots.append(
                    {
                        "id": i,
                        "n_ctx": max_ctx,
                        "is_processing": False,
                        "state": "idle",
                        "api": None,
                        "model": None,
                        "tok_s": 0.0,
                        "generated": 0,
                        "max_tokens": None,
                        "prompt_tokens": 0,
                        "prefill_done": 0,
                        "reused": None,
                        "ttft_s": None,
                        "draft_len": None,
                        "ctx_used": 0,
                        "drafts_offered": None,
                        "drafts_accepted": None,
                        "started": None,
                        "path": None,
                        "prompt_ms": None,
                        "accept_pos": None,
                        "accept_hist": None,
                        "hit": None,
                    }
                )

        spec_draft = int(prom.get("vllm:spec_decode_num_draft_tokens_total", 0))
        spec_acc = int(prom.get("vllm:spec_decode_num_accepted_tokens_total", 0))
        dyn_mtp_k = (
            int(round(prom["vllm:dynamic_mtp_current_k"]))
            if "vllm:dynamic_mtp_current_k" in prom
            else None
        )
        if dyn_mtp_k is not None:
            prev_k = getattr(self, "_last_dyn_mtp_k", None)
            if prev_k is not None and prev_k != dyn_mtp_k:
                self.logs.push(
                    "info",
                    "aiko",
                    f"Dynamic MTP depth switched: k={prev_k} -> k={dyn_mtp_k}",
                )
            self._last_dyn_mtp_k = dyn_mtp_k
        preempted = int(prom.get("vllm:num_preemptions_total", 0))

        # Hardware dict formatted for Basalt's hardware pane
        hw_gpus = []
        for g in gpus:
            hw_gpus.append(
                {
                    **g,
                    "expert_slots": None,
                    "h2d_gbps": None,
                    "vram_parts": None,
                }
            )
        hardware = {
            **{k: v for k, v in now_hw.items() if k not in ("cpu_cores", "ram_cached")},
            "gpus": hw_gpus,
            "cpu_ccd": None,
            "ram_parts": None,
        }

        models_list = [
            {
                "id": model_id,
                "object": "model",
                "created": int(self.started_at),
                "owned_by": "aiko-super-inference-engine",
                "context_length": max_ctx,
                "status": {"value": "loaded" if loaded else "unloaded"},
                "asleep": False,
                "running": active_cnt,
                "queued": waiting_prom,
                "architecture": {"input_modalities": ["text"]},
                "basalt": {
                    "gpus": max(1, len(gpus)),
                    "kv": f"{kv_perc * 100:.0f}%" if kv_perc > 0 else "auto",
                    "slots": total_slots,
                    "video": False,
                    **({"mtp_k": dyn_mtp_k} if dyn_mtp_k is not None else {}),
                },
            }
        ]

        return {
            "engine": {
                "model": model_id,
                "max_context": max_ctx,
                "version": (
                    f"{self._engine_version()} · MTP k={dyn_mtp_k}"
                    if dyn_mtp_k is not None
                    else self._engine_version()
                ),
                "commit": "win-sm120",
                "spill": None,
                "expert_total": MAP_CELLS,
                "gpu_weight_bytes": sum(int(g.get("mem_used") or 0) for g in gpus),
                "host_weight_bytes": 0,
                "drafts_offered": spec_draft or None,
                "drafts_accepted": spec_acc or None,
                **({"dynamic_mtp_k": dyn_mtp_k} if dyn_mtp_k is not None else {}),
            },
            "live": {
                "state": state_str,
                "prompt_tokens": live_list[-1]["prompt_tokens_est"] if live_list else None,
                "generated": live_list[-1]["output_tokens_est"] if live_list else None,
                "elapsed_s": round(time.time() - live_list[-1]["started_at"], 1) if live_list else None,
                "tok_s": round(cur_tok_s, 1) if state_str == "generating" else None,
                "prefill_tok_s_mean": round(cur_pre_s, 1) if state_str == "reading" else None,
                "phase": None,
                "load": None,
                "queued": waiting_prom,
                "slots": {"total": total_slots, "active": active_cnt, "queue_depth": waiting_prom},
                "queue": [],
                "kv": {
                    "used_tokens": int(round(kv_perc * max_ctx)) if kv_perc > 0 else 0,
                    "capacity_tokens": max_ctx,
                },
                "preempted": preempted,
            },
            "slots": slots,
            "requests": reqs,
            "best": best,
            "experts_map": self._build_experts_map(gpus, cur_tok_s if state_str == "generating" else cur_pre_s * 0.05),
            "gaps": None,
            "started": int(self.started_at),
            "totals": totals,
            "conversation": {"parked": 0, "bytes": 0},
            "hardware": hardware,
            "hardware_static": static_hw,
            "history": tel["history"],
            "models": models_list,
            "swap": None,
        }

    def _publish_loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap = self.snapshot()
                data = json.dumps(snap, ensure_ascii=False)
                with self._cv:
                    self._latest_json = data
                    self._version += 1
                    self._cv.notify_all()
            except Exception as exc:
                self.logs.push("warn", "aiko", f"dashboard snapshot warning: {exc}")
            self._stop.wait(1.0)

    def wait_next_frame(self, last_version: int, timeout: float = 10.0) -> tuple[int, str | None]:
        with self._cv:
            if self._version == last_version and not self._stop.is_set():
                self._cv.wait(timeout=timeout)
            if self._stop.is_set():
                return last_version, None
            if self._version != last_version and self._latest_json:
                return self._version, self._latest_json
            return last_version, None

    def settings_view(self) -> dict[str, Any]:
        args = self._app_args()
        cmd = vars(args) if args is not None else {}
        safe = {
            k: v
            for k, v in cmd.items()
            if isinstance(v, (str, int, float, bool, type(None)))
            and not any(s in k.lower() for s in ("key", "token", "secret", "pass"))
        }
        return {
            "engine": ENGINE_NAME,
            "version": self._engine_version(),
            "model": self._model_name(),
            "max_context": self._max_context(),
            "args": safe,
        }

    def search_docs(self, query: str) -> list[dict[str, str]]:
        q = (query or "").strip().lower()
        results: list[dict[str, str]] = []
        for p in self._docs_files:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in re.finditer(r"(?m)^##?\s+(.+)$", text):
                heading = m.group(1).strip()
                snippet = text[m.start() : m.start() + 320].replace("\n", " ")
                if not q or q in heading.lower() or q in snippet.lower():
                    results.append(
                        {
                            "path": p.name,
                            "heading": heading,
                            "snippet": snippet[:220],
                        }
                    )
                    if len(results) >= 12:
                        return results
        return results

    def read_doc(self, name: str, section: str | None = None) -> dict[str, str]:
        for p in self._docs_files:
            if p.name == name:
                text = p.read_text(encoding="utf-8", errors="replace")
                return {"path": p.name, "section": section or "", "content": text[:16000]}
        return {"path": name, "section": section or "", "content": "Document not found."}

    def close(self) -> None:
        self._stop.set()
        self.telemetry.stop()
        with self._cv:
            self._cv.notify_all()
