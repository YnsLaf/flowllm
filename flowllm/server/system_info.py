"""A snapshot of this machine for ``GET /v1/system``.

Numbers come from psutil, sysctl, or the kernel. A probe that is missing
is null, with a reason on the backend that could not be loaded. Nothing
here is a speed.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

_BACKENDS: list[dict] | None = None


def snapshot() -> dict:
    import psutil

    memory = psutil.virtual_memory()
    pressure = _pressure()
    disk = shutil.disk_usage(Path.home())
    return {
        "chip": _chip(),
        "memory_total_bytes": int(memory.total),
        "memory_free_bytes": int(memory.available),
        "swap_used_bytes": pressure.get("swap_used_bytes"),
        "memory_pressure": pressure.get("memory_pressure") or pressure.get("psi"),
        "thermal_state": _thermal(),
        "disk_free_bytes": int(disk.free),
        "disk_path": str(Path.home()),
        "backends": backends(),
    }


def backends() -> list[dict]:
    """Cached for the process. Installing a wheel mid-run is not a case we serve."""
    global _BACKENDS
    if _BACKENDS is None:
        _BACKENDS = [_native(), _mlx(), _llamacpp()]
    return _BACKENDS


def reset_backends() -> None:
    global _BACKENDS
    _BACKENDS = None


def _chip() -> str | None:
    if sys.platform == "darwin":
        text = _capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        if text:
            return text
    name = platform.processor() or platform.machine()
    return name or None


def _thermal() -> dict | None:
    """The raw sensor reading. The scale is whatever the source uses."""
    if sys.platform == "darwin":
        text = _capture(["sysctl", "-n", "machdep.xcpm.cpu_thermal_level"])
        if text and text.lstrip("-").isdigit():
            return {"source": "sysctl machdep.xcpm.cpu_thermal_level", "value": int(text)}
        return None
    root = Path("/sys/class/thermal")
    if not root.is_dir():
        return None
    zones = []
    for zone in sorted(root.glob("thermal_zone*")):
        try:
            temp = (zone / "temp").read_text(encoding="utf-8").strip()
            kind = (zone / "type").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if temp.lstrip("-").isdigit():
            zones.append({"type": kind, "millidegree_c": int(temp)})
    if not zones:
        return None
    return {"source": "sysfs", "zones": zones}


def _pressure() -> dict:
    try:
        from flowllm.selftest import read_pressure

        found = read_pressure()
        return found if isinstance(found, dict) else {}
    except Exception:
        return {}


def _native() -> dict:
    try:
        from flowllm.native import backend

        name = backend()
    except Exception as exc:
        return {"id": "native", "available": False, "reason": f"{type(exc).__name__}: {exc}"}
    # "python" means the compiled GEMV did not load. The torch engine still runs.
    if name == "python":
        return {
            "id": "native",
            "available": True,
            "reason": None,
            "detail": "packed GEMV fell back to PyTorch; the engine still runs",
        }
    return {"id": "native", "available": True, "reason": None, "detail": name}


def _mlx() -> dict:
    try:
        from flowllm.backends.mlx import available, status
    except Exception as exc:
        return {"id": "mlx", "available": False, "reason": f"{type(exc).__name__}: {exc}"}
    apple = sys.platform == "darwin" and platform.machine() in {"arm64", "aarch64"}
    if not available():
        return {"id": "mlx", "available": False, "reason": status()}
    if not apple:
        return {"id": "mlx", "available": False, "reason": "MLX is installed, and it only runs on Apple Silicon"}
    return {"id": "mlx", "available": True, "reason": None}


def _llamacpp() -> dict:
    try:
        from flowllm.backends.llamacpp import available, status
    except Exception as exc:
        return {"id": "llama.cpp", "available": False, "reason": f"{type(exc).__name__}: {exc}"}
    if available():
        return {"id": "llama.cpp", "available": True, "reason": None}
    return {"id": "llama.cpp", "available": False, "reason": status()}


def _capture(argv: list[str]) -> str | None:
    try:
        return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL, timeout=2).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
