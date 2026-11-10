"""Find GGUF files: loose ``.gguf`` files, the Hugging Face cache, and Ollama.

Ollama stores each model as a content-addressed blob without an extension.
Its manifest names the blob whose media type is the model. The blob is a
plain GGUF, so llama.cpp can map it in place and nothing is copied.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

GGUF_MAGIC = b"GGUF"
_OLLAMA_MODEL = "application/vnd.ollama.image.model"
_OLLAMA_PREFIX = "ollama:"


@dataclass
class GgufFile:
    name: str
    path: str
    size_bytes: int
    origin: str  # "file", "huggingface", or "ollama"

    def to_json(self) -> dict:
        return asdict(self)


def is_gguf(path: str | Path) -> bool:
    try:
        with Path(path).open("rb") as handle:
            return handle.read(4) == GGUF_MAGIC
    except OSError:
        return False


def ollama_root() -> Path:
    if os.environ.get("OLLAMA_MODELS"):
        return Path(os.environ["OLLAMA_MODELS"])
    return Path.home() / ".ollama" / "models"


def ollama_models(root: Path | None = None) -> list[GgufFile]:
    """Every pulled Ollama model whose blob is a GGUF, as ``name:tag``."""
    root = root or ollama_root()
    manifests = root / "manifests"
    if not manifests.is_dir():
        return []
    found = []
    for manifest in sorted(path for path in manifests.rglob("*") if path.is_file()):
        blob = _ollama_blob(root, manifest)
        if blob is None:
            continue
        parts = manifest.relative_to(manifests).parts
        # registry/namespace/name/tag; the default library namespace is dropped.
        name, tag = parts[-2], parts[-1]
        if len(parts) >= 3 and parts[-3] not in {"library"}:
            name = f"{parts[-3]}/{name}"
        found.append(GgufFile(f"{name}:{tag}", str(blob), blob.stat().st_size, "ollama"))
    return found


def resolve(source: str, root: Path | None = None) -> Path | None:
    """A GGUF path for ``source``: a file, or ``ollama:name:tag``. None if neither."""
    if source.startswith(_OLLAMA_PREFIX):
        wanted = source[len(_OLLAMA_PREFIX):]
        if ":" not in wanted:
            wanted += ":latest"
        for entry in ollama_models(root):
            if entry.name == wanted:
                return Path(entry.path)
        return None
    path = Path(source).expanduser()
    if path.is_file() and is_gguf(path):
        return path
    return None


def scan(directories: list[str], hub: Path | None = None, ollama: Path | None = None) -> list[GgufFile]:
    """GGUF files under ``directories`` (two levels), in the hub cache, and in Ollama."""
    found: dict[str, GgufFile] = {}
    for directory in directories:
        base = Path(directory).expanduser()
        if not base.is_dir():
            continue
        for pattern in ("*.gguf", "*/*.gguf", "*/*/*.gguf"):
            for path in base.glob(pattern):
                _add(found, path, path.name, "file")
    hub_root = hub or _hub_cache()
    if hub_root.is_dir():
        for path in hub_root.glob("models--*/snapshots/*/*.gguf"):
            repo = path.parents[2].name[len("models--"):].replace("--", "/")
            _add(found, path, f"{repo}/{path.name}", "huggingface")
    for entry in ollama_models(ollama):
        found.setdefault(str(Path(entry.path).resolve()), entry)
    return sorted(found.values(), key=lambda entry: (entry.origin, entry.name.lower()))


def _add(found: dict, path: Path, name: str, origin: str) -> None:
    # Only the first of several split shards is loadable on its own.
    if "-of-" in path.name and "-00001-of-" not in path.name:
        return
    try:
        resolved = path.resolve()
        size = resolved.stat().st_size
    except OSError:
        return
    if not is_gguf(resolved):
        return
    found.setdefault(str(resolved), GgufFile(name, str(path), size, origin))


def _ollama_blob(root: Path, manifest: Path) -> Path | None:
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    for layer in payload.get("layers") or []:
        if layer.get("mediaType") != _OLLAMA_MODEL:
            continue
        digest = str(layer.get("digest") or "")
        if not digest.startswith("sha256:"):
            return None
        blob = root / "blobs" / digest.replace(":", "-")
        return blob if blob.is_file() and is_gguf(blob) else None
    return None


def _hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
