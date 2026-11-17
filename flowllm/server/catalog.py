"""Local models plus the registry, for ``GET /v1/models``.

This does not contact the hub. ``needs_download`` is a look at the cache
and the folders ``find_models`` already scans. Sizes of registry entries
are the strings the terminal app prints, not a conversion into bytes.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .registry import entries
from .system_info import backends

_QUANT = re.compile(
    r"(Q\d+_K_[A-Z0-9]+|Q\d+_[0-9K]|IQ\d+_[A-Z0-9]+|int8|int4|4bit|8bit|fp16|f16)",
    re.IGNORECASE,
)


def model_directories() -> list[str]:
    from flowllm.models import MODEL_DIRS

    root = os.environ.get("FLOWLLM_MODELS", str(Path.home() / "FlowLLM" / "models"))
    found = list(MODEL_DIRS)
    if root not in found:
        found.append(root)
    return found


def list_models(directories: list[str] | None = None) -> dict:
    from flowllm.manifest import Manifest
    from flowllm.shell import find_models

    roots = model_directories() if directories is None else directories
    availability = {item["id"]: item for item in backends()}
    local = []
    for model in find_models(roots):
        quant = _quant_of(model, Manifest)
        fit = _fit(model.kind, availability)
        local.append(
            {
                "name": model.name,
                "path": model.ref if model.kind != "Ollama" else None,
                "ref": model.ref,
                "kind": model.kind,
                "size_bytes": int(model.size_bytes),
                "quant": quant,
                "backend": fit["backend"],
                "backend_available": fit["available"],
                "backend_reason": fit["reason"],
            }
        )
    present = {_ref_key(item) for item in local}
    registry = []
    for entry in entries():
        registry.append(
            {
                "id": entry["id"],
                "kind": entry["kind"],
                "download_size": entry["download_size"],
                "needs_download": not _registry_present(entry, present),
            }
        )
    return {"local": local, "registry": registry}


def _quant_of(model, manifest_cls) -> str | None:
    if model.kind == "flowllm":
        try:
            return manifest_cls.load(model.ref).quant
        except (OSError, ValueError, KeyError):
            return None
    return _quant_in_name(model.name)


def _quant_in_name(name: str) -> str | None:
    match = _QUANT.search(name or "")
    if not match:
        return None
    return match.group(1)


def _fit(kind: str, availability: dict) -> dict:
    if kind in {"GGUF", "Ollama"}:
        backend = availability.get("llama.cpp") or {"available": False, "reason": "llama.cpp was not probed"}
        return {"backend": "llama.cpp", "available": backend["available"], "reason": backend.get("reason")}
    if kind == "MLX":
        backend = availability.get("mlx") or {"available": False, "reason": "mlx was not probed"}
        return {"backend": "mlx", "available": backend["available"], "reason": backend.get("reason")}
    if kind == "image":
        from flowllm.images import mflux_python

        if mflux_python() is None:
            return {"backend": "image", "available": False, "reason": "mflux is not installed"}
        return {"backend": "image", "available": True, "reason": None}
    backend = availability.get("native") or {"available": True, "reason": None}
    return {"backend": "native", "available": bool(backend.get("available", True)), "reason": backend.get("reason")}


def _ref_key(item: dict) -> str:
    return item.get("ref") or item.get("name") or ""


def _registry_present(entry: dict, present: set[str]) -> bool:
    if entry["kind"] == "ollama":
        return entry["id"] in present or any(entry["id"].split(":", 1)[-1] in ref for ref in present)
    if entry.get("file"):
        from .hub import complete_bytes

        size = complete_bytes(entry["repo"], entry["file"])
        return isinstance(size, int) and size > 0
    if entry["id"] in present or f"mlx:{entry['id']}" in present:
        return True
    from .hub import snapshot_cached

    return snapshot_cached(entry["repo"]) if entry.get("repo") else False
