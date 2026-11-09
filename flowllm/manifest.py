"""On-disk description of a prepared model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST_NAME = "flowllm.json"
MANIFEST_VERSION = 1

_LAYER = re.compile(r"\.layers\.(\d+)\.")
_EXPERT = re.compile(r"\.experts\.(\d+)\.")


@dataclass
class Shard:
    name: str
    file: str
    kind: str
    keys: list[str]
    numel: int
    layer: int | None = None
    expert: int | None = None

    def to_json(self) -> dict:
        payload = {
            "name": self.name,
            "file": self.file,
            "kind": self.kind,
            "keys": self.keys,
            "numel": self.numel,
        }
        if self.layer is not None:
            payload["layer"] = self.layer
        if self.expert is not None:
            payload["expert"] = self.expert
        return payload

    @classmethod
    def from_json(cls, payload: dict) -> "Shard":
        return cls(
            name=payload["name"],
            file=payload["file"],
            kind=payload["kind"],
            keys=list(payload["keys"]),
            numel=int(payload["numel"]),
            layer=payload.get("layer"),
            expert=payload.get("expert"),
        )


@dataclass
class Manifest:
    source: str
    model_type: str
    num_hidden_layers: int
    tie_word_embeddings: bool
    storage_dtype: str
    quant: str | None
    shards: list[Shard] = field(default_factory=list)
    version: int = MANIFEST_VERSION

    def shard(self, name: str) -> Shard:
        for item in self.shards:
            if item.name == name:
                return item
        raise KeyError(name)

    def to_json(self) -> dict:
        return {
            "version": self.version,
            "source": self.source,
            "model_type": self.model_type,
            "num_hidden_layers": self.num_hidden_layers,
            "tie_word_embeddings": self.tie_word_embeddings,
            "storage_dtype": self.storage_dtype,
            "quant": self.quant,
            "shards": [shard.to_json() for shard in self.shards],
        }

    def save(self, directory: Path) -> None:
        path = Path(directory) / MANIFEST_NAME
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Manifest":
        path = Path(directory) / MANIFEST_NAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("version", 0)) != MANIFEST_VERSION:
            raise ValueError(f"{path} is not a flowllm v{MANIFEST_VERSION} manifest.")
        return cls(
            source=payload["source"],
            model_type=payload["model_type"],
            num_hidden_layers=int(payload["num_hidden_layers"]),
            tie_word_embeddings=bool(payload["tie_word_embeddings"]),
            storage_dtype=payload["storage_dtype"],
            quant=payload.get("quant"),
            shards=[Shard.from_json(item) for item in payload["shards"]],
            version=int(payload["version"]),
        )


def is_prepared(directory: Path) -> bool:
    return (Path(directory) / MANIFEST_NAME).is_file()


def classify_key(key: str) -> tuple[str, int | None, int | None]:
    """Return ``(kind, layer, expert)`` for one state-dict key."""
    layer_match = _LAYER.search(key)
    if layer_match:
        layer = int(layer_match.group(1))
        expert_match = _EXPERT.search(key)
        if expert_match:
            return "expert", layer, int(expert_match.group(1))
        return "layer", layer, None
    if ".embed_tokens." in key or key.endswith("embed_tokens.weight"):
        return "embed", None, None
    if key == "lm_head.weight" or key.startswith("lm_head."):
        return "head", None, None
    if key.endswith(".norm.weight") and ".layers." not in key:
        return "norm", None, None
    return "extra", None, None


def shard_name(kind: str, layer: int | None, expert: int | None) -> str:
    if kind == "layer":
        return f"layer_{layer:03d}"
    if kind == "expert":
        return f"layer_{layer:03d}_expert_{expert:03d}"
    if kind == "head":
        return "lm_head"
    return kind


def group_keys(keys: list[str], tie_word_embeddings: bool) -> dict[str, list[str]]:
    """Group parameter names into shard names.

    Tied ``lm_head.weight`` is not stored. ``tie_weights()`` points it at the
    embedding at load time, so a second copy would only waste the pin budget.
    """
    groups: dict[str, list[str]] = {}
    for key in keys:
        kind, layer, expert = classify_key(key)
        if tie_word_embeddings and kind == "head":
            continue
        name = shard_name(kind, layer, expert)
        groups.setdefault(name, []).append(key)
    return groups
