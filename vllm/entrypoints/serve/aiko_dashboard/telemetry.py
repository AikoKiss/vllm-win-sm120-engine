# SPDX-License-Identifier: Apache-2.0
"""Hardware telemetry sampler for the Aiko Super Inference Engine dashboard.

Reads multi-GPU metrics directly from Windows ``nvml.dll`` (or ``libnvidia-ml.so.1``
on Linux) via ``ctypes`` — zero extra pip dependency on ``pynvml`` — with safe
fallback to ``torch.cuda``. Samples CPU, RAM, and disk read throughput via ``psutil``
every 1.0 s into a 60-sample rolling history matching the dashboard contract.
"""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import sys
import threading
import time
from typing import Any, Callable

HISTORY = 60

THROTTLE_REASONS = (
    (0x4, "power cap"),
    (0x8, "hardware slowdown"),
    (0x10, "sync boost"),
    (0x20, "thermal"),
    (0x40, "hardware thermal"),
    (0x80, "power brake"),
)

GPU_KEYS = (
    "util",
    "mem_used",
    "mem_total",
    "temp",
    "power",
    "power_limit",
    "pcie_gen",
    "pcie_gen_max",
    "pcie_width",
    "pcie_rx_mb",
    "pcie_tx_mb",
    "sm_clock",
    "mem_clock",
    "throttle",
)
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb")
GPU_SERIES = ("util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb")

_nvml_lock = threading.Lock()
_nvml_lib = None
_nvml_ready = False


def _load_nvml():
    """Load and initialize NVML once per process; returns None if unavailable."""
    global _nvml_lib, _nvml_ready
    with _nvml_lock:
        if _nvml_ready:
            return _nvml_lib
        if sys.platform == "win32":
            names = ["nvml.dll"]
            nvml_dll = os.path.join(
                os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll"
            )
            if os.path.exists(nvml_dll):
                names.insert(0, nvml_dll)
        else:
            names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        lib = None
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            _nvml_ready = True
            return None
        try:
            init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
            if init() != 0:
                return None
        except (AttributeError, OSError):
            _nvml_ready = True
            return None
        _nvml_lib = lib
        _nvml_ready = True
        return lib


def nvml_device_count() -> int:
    lib = _load_nvml()
    if lib is None:
        return 0
    cnt = ctypes.c_uint(0)
    try:
        fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount
        if fn(ctypes.byref(cnt)) == 0:
            return int(cnt.value)
    except (AttributeError, OSError):
        pass
    return 0


class _NvmlReader:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    class MemV2(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_uint),
            ("total", ctypes.c_ulonglong),
            ("reserved", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    class Pci(ctypes.Structure):
        _fields_ = [
            ("bus_id_legacy", ctypes.c_char * 16),
            ("domain", ctypes.c_uint),
            ("bus", ctypes.c_uint),
            ("device", ctypes.c_uint),
            ("pci_device_id", ctypes.c_uint),
            ("pci_subsystem_id", ctypes.c_uint),
            ("bus_id", ctypes.c_char * 32),
        ]

    def __init__(self, index: int = 0):
        self.index = index
        self.lib = _load_nvml()
        self.dev = None
        if self.lib is None:
            return
        try:
            handle = ctypes.c_void_p()
            get = (
                getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None)
                or self.lib.nvmlDeviceGetHandleByIndex
            )
            if get(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                self.lib = None
                return
            self.dev = handle
        except (AttributeError, OSError):
            self.lib = None

    def ok(self) -> bool:
        return self.lib is not None and self.dev is not None

    def _uint(self, fn_name: str, *args) -> int | None:
        val = ctypes.c_uint()
        try:
            fn = getattr(self.lib, fn_name)
            if fn(self.dev, *args, ctypes.byref(val)) == 0:
                return int(val.value)
        except (AttributeError, OSError):
            pass
        return None

    def _ull(self, fn_name: str, *args) -> int | None:
        val = ctypes.c_ulonglong()
        try:
            fn = getattr(self.lib, fn_name)
            if fn(self.dev, *args, ctypes.byref(val)) == 0:
                return int(val.value)
        except (AttributeError, OSError):
            pass
        return None

    def name(self) -> str:
        buf = ctypes.create_string_buffer(128)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(128)) == 0:
                return buf.value.decode("utf-8", errors="replace").strip()
        except (AttributeError, OSError):
            pass
        return f"GPU {self.index}"

    def bus_id(self) -> str | None:
        p = self.Pci()
        try:
            fn = (
                getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None)
                or self.lib.nvmlDeviceGetPciInfo
            )
            if fn(self.dev, ctypes.byref(p)) == 0:
                return f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0"
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self) -> str | None:
        buf = ctypes.create_string_buffer(80)
        try:
            if self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(80)) == 0:
                return buf.value.decode("utf-8", errors="replace").strip()
        except (AttributeError, OSError):
            pass
        return None

    def cuda_version(self) -> str | None:
        ver = ctypes.c_int(0)
        try:
            fn = getattr(self.lib, "nvmlSystemGetCudaDriverVersion_v2", None) or getattr(
                self.lib, "nvmlSystemGetCudaDriverVersion", None
            )
            if fn and fn(ctypes.byref(ver)) == 0:
                major = ver.value // 1000
                minor = (ver.value % 1000) // 10
                return f"{major}.{minor}"
        except (AttributeError, OSError):
            pass
        return None

    def throttle(self) -> str | None:
        bits = self._ull("nvmlDeviceGetCurrentClocksEventReasons")
        if bits is None:
            bits = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons")
        if bits is None:
            return None
        return ", ".join(name for bit, name in THROTTLE_REASONS if bits & bit)

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = int(u.gpu)
        except (AttributeError, OSError):
            pass

        # Memory v2 includes reserved memory; fall back cleanly to v1.
        got_mem = False
        try:
            mv2 = self.MemV2()
            mv2.version = ctypes.sizeof(self.MemV2) | (2 << 24)
            fn = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
            if fn and fn(self.dev, ctypes.byref(mv2)) == 0:
                out["mem_used"] = int(mv2.used)
                out["mem_total"] = int(mv2.total)
                got_mem = True
        except (AttributeError, OSError):
            pass
        if not got_mem:
            try:
                m = self.Mem()
                if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                    out["mem_used"] = int(m.used)
                    out["mem_total"] = int(m.total)
            except (AttributeError, OSError):
                pass

        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))
        pwr_mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = round(pwr_mw / 1000.0, 1) if pwr_mw is not None else None
        lim_mw = self._uint("nvmlDeviceGetPowerManagementLimit")
        out["power_limit"] = round(lim_mw / 1000.0, 1) if lim_mw is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx_kb = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))
        tx_kb = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = round(rx_kb / 1024.0, 1) if rx_kb is not None else None
        out["pcie_tx_mb"] = round(tx_kb / 1024.0, 1) if tx_kb is not None else None
        out["sm_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))
        out["mem_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))
        out["throttle"] = self.throttle()
        return out


class _TorchGpuReader:
    """Minimal fallback reader if NVML cannot be loaded."""

    def __init__(self, index: int = 0):
        self.index = index
        self._ok = False
        try:
            import torch

            if torch.cuda.is_available() and index < torch.cuda.device_count():
                self._torch = torch
                self._ok = True
        except Exception:
            pass

    def ok(self) -> bool:
        return self._ok

    def name(self) -> str:
        return self._torch.cuda.get_device_name(self.index) if self._ok else f"GPU {self.index}"

    def bus_id(self) -> str | None:
        return None

    def driver_version(self) -> str | None:
        return None

    def cuda_version(self) -> str | None:
        return getattr(self._torch.version, "cuda", None) if self._ok else None

    def read(self) -> dict[str, Any]:
        if not self._ok:
            return {}
        try:
            free, total = self._torch.cuda.mem_get_info(self.index)
            return {"mem_used": int(total - free), "mem_total": int(total)}
        except Exception:
            return {}


def _cpu_name() -> str | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


def _r2(v: Any) -> Any:
    return round(v, 2) if isinstance(v, float) else v


class AikoTelemetry:
    """1 Hz background hardware & speed sampler."""

    def __init__(
        self,
        extra: Callable[[], dict[str, Any]] | None = None,
        gpu_indices: list[int] | None = None,
    ):
        self.extra = extra
        self.lock = threading.Lock()
        self.mem_peak: dict[int, int] = {}
        self.now: dict[str, Any] = {
            "gpus": [],
            "cpu": None,
            "cpu_cores": None,
            "ram_used": None,
            "ram_total": None,
            "ram_cached": None,
            "disk_read_mb": None,
        }
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist: collections.deque = collections.deque(maxlen=HISTORY)

        if gpu_indices is None:
            cnt = nvml_device_count()
            if cnt > 0:
                gpu_indices = list(range(cnt))
            else:
                try:
                    import torch

                    gpu_indices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [0]
                except Exception:
                    gpu_indices = [0]

        self.gpus: list[tuple[int, Any]] = []
        for idx in dict.fromkeys(gpu_indices):
            reader: Any = _NvmlReader(idx)
            if not reader.ok():
                reader = _TorchGpuReader(idx)
            if reader.ok():
                self.gpus.append((idx, reader))

        self.gpu_hist = {
            idx: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES}
            for idx, _ in self.gpus
        }
        try:
            import psutil

            self.ps = psutil
            # Prime non-blocking CPU percent delta
            self.ps.cpu_percent(interval=None)
        except ImportError:
            self.ps = None

        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [
                {"index": idx, "name": g.name(), "bus": g.bus_id()}
                for idx, g in self.gpus
            ],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if first is not None else None,
            "cuda": first.cuda_version() if first is not None else None,
        }
        self._disk_prev: tuple[float, int] | None = None
        self._stopped = threading.Event()
        # Take one immediate sample so the very first /status call has real values.
        self.record(self.sample())
        self._thread = threading.Thread(
            target=self._loop, name="aiko-telemetry", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()

    def _disk(self) -> float | None:
        if self.ps is None:
            return None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        if c is None:
            return None
        now = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (now, int(c.read_bytes))
        if prev is None or now <= prev[0]:
            return None
        return max(0.0, (int(c.read_bytes) - prev[1]) / (now - prev[0]) / (1024 * 1024))

    def sample(self) -> dict[str, Any]:
        s: dict[str, Any] = {"gpus": []}
        for idx, g in self.gpus:
            try:
                r = g.read()
            except Exception:
                r = {}
            s["gpus"].append({"index": idx, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["cpu_cores"] = s["ram_used"] = s["ram_total"] = s["ram_cached"] = None
        if self.ps is not None:
            try:
                s["cpu"] = round(float(self.ps.cpu_percent(interval=None)), 1)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)
                vm = self.ps.virtual_memory()
                s["ram_used"] = int(vm.total - vm.available)
                s["ram_total"] = int(vm.total)
                s["ram_cached"] = getattr(vm, "cached", None)
            except (OSError, RuntimeError):
                pass
        s["disk_read_mb"] = _r2(self._disk())
        if self.extra is not None:
            try:
                s.update(self.extra())
            except Exception:
                pass
        return s

    def record(self, s: dict[str, Any]) -> None:
        with self.lock:
            for g in s["gpus"]:
                idx = g["index"]
                if isinstance(g.get("mem_used"), int):
                    self.mem_peak[idx] = max(self.mem_peak.get(idx, 0), g["mem_used"])
                if idx in self.mem_peak:
                    g["mem_used_peak"] = self.mem_peak[idx]
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h is not None:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))

    def _loop(self) -> None:
        while not self._stopped.wait(1.0):
            try:
                self.record(self.sample())
            except Exception:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = {
                k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"
            }
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [
                [x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)
            ]
            hist["gpus"] = [
                {"index": idx, **{k: list(v) for k, v in h.items()}}
                for idx, h in self.gpu_hist.items()
            ]
            return {"now": now, "history": hist, "static": dict(self.static)}
