"""Prepared flowllm models on disk, for the home screen's model list."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .manifest import Manifest, is_prepared

# Where `flowllm prepare` and the self-test put models.
MODEL_DIRS = [str(Path.home() / ".cache" / "flowllm"), str(Path.home() / "flowllm" / "models")]


@dataclass(frozen=True)
class Prepared:
    name: str
    path: str
    size_bytes: int
    quant: str | None
    layers: int


def scan_prepared(roots: list[str] | None = None) -> list[Prepared]:
    """Prepared models in each root, and up to two levels below it."""
    seen: set[Path] = set()
    found: list[Prepared] = []
    for root in roots if roots is not None else MODEL_DIRS:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        candidates = [base, *_children(base)]
        for child in list(candidates[1:]):
            candidates.extend(_children(child))
        for directory in candidates:
            resolved = directory.resolve()
            if resolved in seen or not is_prepared(directory):
                continue
            seen.add(resolved)
            manifest = Manifest.load(directory)
            found.append(Prepared(directory.name, str(directory), dir_size(directory), manifest.quant, manifest.num_hidden_layers))
    return sorted(found, key=lambda entry: entry.name.lower())


def dir_size(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                continue
    return total


def _children(path: Path) -> list[Path]:
    try:
        return [child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")]
    except OSError:
        return []
