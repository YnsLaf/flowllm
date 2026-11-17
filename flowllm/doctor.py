"""Small, failure-tolerant environment checks for bug reports."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


def checks() -> list[Check]:
    result = [_python(), _machine(), _memory(), _disk(), _torch(), _mlx(), _llamacpp(), _transformers(), _ollama(), _mflux()]
    return result


def as_json() -> dict[str, object]:
    return {"checks": [asdict(item) for item in checks()]}


def _python() -> Check:
    version = sys.version_info
    status = "ok" if version >= (3, 10) else "fail"
    return Check("Python", status, platform.python_version(), "Install Python 3.10 or newer." if status == "fail" else "")


def _machine() -> Check:
    return Check("System", "ok", f"{platform.system()} {platform.machine()} · {platform.processor() or 'unknown CPU'}")


def _memory() -> Check:
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return Check("Memory", "ok", f"{memory.available / 2**30:.1f} GB free of {memory.total / 2**30:.1f} GB; swap {swap.used / 2**30:.1f} GB")


def _disk() -> Check:
    cache = Path.home() / ".cache"
    usage = shutil.disk_usage(cache if cache.exists() else Path.home())
    return Check("Model cache disk", "ok", f"{usage.free / 2**30:.1f} GB free")


def _torch() -> Check:
    started = time.perf_counter()
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        return Check("torch", "ok", f"{torch.__version__}; {device}; import {time.perf_counter() - started:.1f}s")
    except Exception as exc:  # noqa: BLE001 - doctor checks must never crash
        return Check("torch", "fail", str(exc), "Install flowllm again in a fresh environment.")


def _mlx() -> Check:
    if importlib.util.find_spec("mlx") is None:
        return Check("MLX", "warn", "not installed", "On Apple Silicon: pip install 'flowllm[mlx]'.")
    version = importlib.metadata.version("mlx-lm") if importlib.util.find_spec("mlx_lm") else "not installed"
    status = "ok" if version == "0.29.1" else "warn"
    return Check("MLX", status, f"mlx-lm {version}", "Use mlx-lm==0.29.1 because newer releases require transformers 5." if status == "warn" else "")


def _llamacpp() -> Check:
    if importlib.util.find_spec("llama_cpp") is None:
        return Check("llama.cpp", "warn", "not installed", "Install with: pip install 'flowllm[llamacpp]'.")
    return Check("llama.cpp", "ok", "llama-cpp-python is importable")


def _transformers() -> Check:
    try:
        version = importlib.metadata.version("transformers")
        return Check("transformers", "ok" if version.split(".")[0] == "4" else "fail", version, "Use transformers<5.")
    except importlib.metadata.PackageNotFoundError:
        return Check("transformers", "fail", "not installed", "Install flowllm again in a fresh environment.")


def _ollama() -> Check:
    import urllib.request

    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=0.5):
            return Check("Ollama", "ok", "reachable at localhost:11434")
    except OSError:
        return Check("Ollama", "warn", "not reachable", "Start Ollama if you want to use local Ollama models.")


def _mflux() -> Check:
    return Check("mflux", "ok" if importlib.util.find_spec("mflux") else "warn", "available" if importlib.util.find_spec("mflux") else "not installed")
