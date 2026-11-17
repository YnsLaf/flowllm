"""Measured reports, copied out of the JSON that was written.

``numbers`` is the parsed file. Keys are not renamed, totals are not
recomputed, and a missing date stays null instead of using the file's mtime.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def default_dirs() -> list[Path]:
    found = []
    override = os.environ.get("FLOWLLM_RESULTS")
    if override:
        found.append(Path(override))
    home = Path.home()
    for path in (home / "FlowLLM" / "results", home / "flowllm-results"):
        if path not in found:
            found.append(path)
    return found


def list_reports(roots: list[Path] | None = None) -> list[dict]:
    reports = []
    seen: set[Path] = set()
    for root in roots if roots is not None else default_dirs():
        root = Path(root)
        if not root.is_dir():
            continue
        for path in _candidates(root):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            item = _load(path, root)
            if item is not None:
                reports.append(item)
    reports.sort(key=lambda item: item.get("date") or "", reverse=True)
    return reports


def _candidates(root: Path):
    yield from root.rglob("results.json")
    yield from root.rglob("benchmark_*.json")


def _load(path: Path, root: Path) -> dict | None:
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(stored, dict):
        return None
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.name
    started = stored.get("started")
    model = stored.get("model")
    return {
        "id": f"{root.name}/{rel}",
        "date": started if isinstance(started, str) else None,
        "model": model if isinstance(model, str) else None,
        "path": str(path),
        "numbers": stored,
    }
