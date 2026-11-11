"""CPU, memory and swap in the terminal's title bar while flowllm runs.

A background thread rewrites the title once a second with an OSC 0 escape
sequence. The old title is saved first and restored on exit, where the
terminal supports it (xterm's title stack); otherwise the title is cleared.
Nothing is written when stderr is not a terminal, or with FLOWLLM_NO_TITLE=1.
"""

from __future__ import annotations

import os
import sys
import threading

_LEVELS = {1: "normal", 2: "warn", 4: "critical"}


def status_title(cpu_percent: float, used: int, total: int, swap: int, pressure: int | None = None) -> str:
    """``flowllm · CPU 42% · RAM 9.1/16 GB · swap 0.3 GB · pressure normal``"""
    parts = [
        "flowllm",
        f"CPU {cpu_percent:.0f}%",
        f"RAM {used / 2**30:.1f}/{total / 2**30:.0f} GB",
        f"swap {swap / 2**30:.1f} GB",
    ]
    if pressure in _LEVELS:
        parts.append(f"pressure {_LEVELS[pressure]}")
    return " · ".join(parts)


def _pressure() -> int | None:
    if sys.platform != "darwin":
        return None
    import subprocess

    try:
        return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _sample() -> str:
    import psutil

    memory = psutil.virtual_memory()
    return status_title(
        psutil.cpu_percent(interval=None),
        int(memory.total - memory.available),
        int(memory.total),
        int(psutil.swap_memory().used),
        _pressure(),
    )


class TitleStatus:
    """``with TitleStatus(): ...`` keeps the title current while the block runs."""

    def __init__(self, stream=None, interval: float = 1.0, sample=_sample):
        self.stream = stream if stream is not None else sys.stderr
        self.interval = interval
        self.sample = sample
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = os.environ.get("FLOWLLM_NO_TITLE") != "1" and _is_tty(self.stream)

    def __enter__(self):
        if self.enabled:
            # Save the current title on xterm's stack; terminals without the
            # stack ignore this.
            self._write("\x1b[22;0t")
            self._thread = threading.Thread(target=self._loop, name="flowllm-title", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=self.interval + 1)
            self._write("\x1b]0;\x07\x1b[23;0t")
        return False

    def _loop(self) -> None:
        while True:
            try:
                self._write(f"\x1b]0;{self.sample()}\x07")
            except Exception:
                return
            if self._stop.wait(self.interval):
                return

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            pass


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False
