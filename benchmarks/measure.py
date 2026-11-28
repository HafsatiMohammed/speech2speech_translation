"""Memory sampling, the swap guard, and the hardware/software record.

Memory is sampled by a background thread every `interval` seconds while a configuration
loads and runs, not only at the end:
  rss, uss            psutil (uss = memory unique to this process)
  footprint           macOS phys_footprint (what Activity Monitor calls "Memory"); unlike
                      RSS it includes Metal / unified-memory GPU allocations
  footprint_peak      kernel's lifetime maximum of phys_footprint (exact, not sampled)
  mps_driver          torch.mps.driver_allocated_memory(), if torch is loaded
  mlx_active, mlx_peak  mx.get_active_memory() / mx.get_peak_memory(), if mlx is loaded
The guard aborts the process (exit code 75) if available system memory drops under
`min_available_gb` or swap use grows by more than `max_swap_growth_gb`: the benchmark must
never push this machine into swap.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

import psutil

GB = 1024**3
EXIT_MEMORY = 75


class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in [
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
            "qos_default",
            "qos_maintenance",
            "qos_background",
            "qos_utility",
            "qos_legacy",
            "qos_user_initiated",
            "qos_user_interactive",
            "billed_system_time",
            "serviced_system_time",
            "logical_writes",
            "lifetime_max_phys_footprint",
            "instructions",
            "cycles",
            "billed_energy",
            "serviced_energy",
            "interval_max_phys_footprint",
            "runnable_time",
        ]
    ]


_libc = ctypes.CDLL("libc.dylib") if sys.platform == "darwin" else None


def footprint() -> tuple[int, int]:
    """(phys_footprint, lifetime max phys_footprint) of this process, in bytes. macOS only."""
    if _libc is None:
        return 0, 0
    info = _RusageV4()
    if _libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return 0, 0
    return int(info.phys_footprint), int(info.lifetime_max_phys_footprint)


def _gpu() -> dict[str, int]:
    out: dict[str, int] = {}
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.backends.mps.is_available():
                out["mps_driver"] = int(torch.mps.driver_allocated_memory())
        except Exception:  # noqa: BLE001 - a sampler must never crash the run
            pass
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            out["mlx_active"] = int(mx.get_active_memory())
            out["mlx_peak"] = int(mx.get_peak_memory())
        except Exception:  # noqa: BLE001
            pass
    return out


@dataclass
class MemorySampler:
    interval: float = 0.1
    min_available_gb: float = 1.5
    max_swap_growth_gb: float = 0.5
    peaks: dict[str, int] = field(default_factory=dict)
    min_available: int = 1 << 62
    swap_start: int = 0
    swap_max: int = 0
    samples: int = 0
    on_abort: Any = None
    """Called with the report just before the guard kills the process (to record it)."""

    def __post_init__(self) -> None:
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mem-sampler")
        self.swap_start = psutil.swap_memory().used

    def snapshot(self) -> dict[str, int]:
        info = self._proc.memory_full_info()
        fp, fp_peak = footprint()
        snap = {"rss": info.rss, "uss": info.uss, "footprint": fp, "footprint_peak": fp_peak}
        snap.update(_gpu())
        return snap

    def sample(self) -> dict[str, int]:
        snap = self.snapshot()
        for key, value in snap.items():
            self.peaks[key] = max(self.peaks.get(key, 0), value)
        vm, swap = psutil.virtual_memory(), psutil.swap_memory()
        self.min_available = min(self.min_available, vm.available)
        self.swap_max = max(self.swap_max, swap.used)
        self.samples += 1
        if vm.available < self.min_available_gb * GB or (
            swap.used - self.swap_start > self.max_swap_growth_gb * GB
        ):
            sys.stderr.write(
                f"memory guard: available {vm.available / GB:.2f} GB, swap grew "
                f"{(swap.used - self.swap_start) / GB:.2f} GB; aborting\n"
            )
            sys.stderr.flush()
            if self.on_abort is not None:
                try:
                    self.on_abort(
                        {
                            **self.report(),
                            "available_at_abort": vm.available,
                            "swap_growth_at_abort": swap.used - self.swap_start,
                        }
                    )
                except Exception:  # noqa: BLE001
                    pass
            os._exit(EXIT_MEMORY)
        return snap

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.sample()
            except psutil.Error:
                pass

    def start(self) -> MemorySampler:
        self.sample()
        self._thread.start()
        return self

    def reset_peaks(self) -> None:
        """Start a new peak window (for example after loading). footprint_peak is lifetime."""
        self.peaks = {}
        self.sample()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2)
        self.sample()
        return self.report()

    def report(self) -> dict[str, Any]:
        return {
            "peak": dict(self.peaks),
            "min_available": self.min_available,
            "swap_growth": self.swap_max - self.swap_start,
            "samples": self.samples,
        }


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def system_info() -> dict[str, Any]:
    """Hardware, OS, power state and other busy processes, recorded once per run."""
    pmset = _run(["pmset", "-g"])
    batt = _run(["pmset", "-g", "batt"])
    top = _run(["ps", "-Ao", "pcpu=,rss=,comm=", "-r"]).splitlines()[:8]
    return {
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cores": _run(["sysctl", "-n", "hw.ncpu"]),
        "ram_bytes": psutil.virtual_memory().total,
        "macos": _run(["sw_vers", "-productVersion"]),
        "macos_build": _run(["sw_vers", "-buildVersion"]),
        "power_source": "AC" if "AC Power" in batt else ("battery" if batt else "unknown"),
        # pmset: "powermode 0" (macOS 26; older: "lowpowermode 0"). 0 = automatic, 1 = Low
        # Power Mode, 2 = High Power.
        "power_mode": next(
            (
                line.split()[1]
                for line in pmset.splitlines()
                if line.split() and line.split()[0] in ("powermode", "lowpowermode")
            ),
            "unknown",
        ),
        "swap_used_bytes": psutil.swap_memory().used,
        "available_bytes": psutil.virtual_memory().available,
        "top_processes": top,
        "python": platform.python_version(),
        "executable": sys.executable,
    }


PACKAGES = [
    "s2st",
    "simul-s2st",
    "torch",
    "torchaudio",
    "transformers",
    "mlx",
    "mlx-audio",
    "mlx-lm",
    "numpy",
    "tokenizers",
    "faster-whisper",
    "ctranslate2",
    "kokoro",
    "misaki",
    "kittenml",
    "pocket-tts",
    "ptts",
    "ChatTTS",
    "omnivoice",
    "irodori-tts",
    "habibi-tts",
    "f5-tts",
    "sentencepiece",
    "sacremoses",
    "sacrebleu",
    "jiwer",
    "psutil",
    "unbabel-comet",
]


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def now() -> float:
    return time.perf_counter()
