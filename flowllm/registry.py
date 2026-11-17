"""Curated, tested model choices shipped with flowllm."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class ModelEntry:
    name: str
    aliases: tuple[str, ...]
    title: str
    family: str
    params: str
    source: str
    backend: str
    quant: str
    download_gb: float
    min_memory_gb: int
    platforms: tuple[str, ...]
    status: str
    evidence: tuple[str, ...]
    notes: str


def load_registry() -> tuple[ModelEntry, ...]:
    raw = json.loads(files("flowllm").joinpath("registry.json").read_text(encoding="utf-8"))
    entries = tuple(ModelEntry(**{**row, "aliases": tuple(row["aliases"]), "platforms": tuple(row["platforms"]), "evidence": tuple(row["evidence"])}) for row in raw)
    _validate(entries)
    return entries


def lookup(name: str, entries: tuple[ModelEntry, ...] | None = None) -> ModelEntry | None:
    wanted = name.lower()
    for entry in entries or load_registry():
        if wanted == entry.name.lower() or wanted in {alias.lower() for alias in entry.aliases}:
            return entry
    return None


def _validate(entries: tuple[ModelEntry, ...]) -> None:
    names: set[str] = set()
    for entry in entries:
        if entry.backend not in {"mlx", "llamacpp", "flowllm"} or entry.status not in {"tested", "experimental"}:
            raise ValueError(f"Invalid registry entry: {entry.name}")
        for name in (entry.name, *entry.aliases):
            normalized = name.lower()
            if normalized in names:
                raise ValueError(f"Duplicate registry name: {name}")
            names.add(normalized)
        for evidence in entry.evidence:
            if evidence.startswith("mac-") and not re.fullmatch(r"mac-\d{8}-\d{6}", evidence):
                raise ValueError(f"Invalid report id: {evidence}")
