"""Page settings, stored as one JSON file next to the model cache."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CACHE = Path.home() / ".cache" / "flowllm"
SETTINGS_PATH = CACHE / "ui-settings.json"

_CHOICES = {
    "device": ("auto", "mps", "cuda", "cpu"),
    "dtype": ("auto", "bfloat16", "float16", "float32"),
    "kv_bits": (16, 8),
    "compare": ("auto", "on", "off"),
    "default_quant": ("none", "int8", "int4"),
    "draft": ("auto", "none"),
}
_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?b)?\s*$", re.IGNORECASE)


@dataclass
class Settings:
    # Engine. Empty strings mean "let flowllm decide".
    device: str = "auto"
    dtype: str = "auto"
    max_ram: str = ""
    max_vram: str = ""
    max_layers: str = ""
    low_memory: bool = False
    kv_bits: int = 16
    prefetch: bool = True
    predictor: bool = False
    predict_budget: float = 0.5
    # llama.cpp (GGUF files).
    gpu_layers: str = "auto"
    context_length: int = 4096
    draft: str = "auto"
    draft_k: int = 8
    # Generation.
    system_prompt: str = "You are a helpful assistant."
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    # Benchmarks.
    bench_repeats: int = 3
    bench_tokens: int = 16
    compare: str = "auto"
    airllm: bool = False
    llama_gguf: str = ""
    results_dir: str = str(Path.home() / "flowllm-results")
    # Models.
    default_quant: str = "int4"
    model_dirs: list[str] = field(
        default_factory=lambda: [str(CACHE), str(Path.home() / "flowllm" / "models")]
    )

    def to_json(self) -> dict:
        return asdict(self)

    def save(self, path: Path = SETTINGS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        try:
            return cls.from_json(payload)
        except ValueError:
            return cls()

    @classmethod
    def from_json(cls, payload: dict) -> "Settings":
        """Build validated settings. Unknown keys are ignored; bad values raise."""
        current = cls()
        for item in fields(cls):
            if item.name not in payload:
                continue
            setattr(current, item.name, _coerce(item.name, payload[item.name], getattr(current, item.name)))
        return current

    def updated(self, changes: dict) -> "Settings":
        merged = self.to_json()
        merged.update(changes or {})
        return Settings.from_json(merged)

    def engine_kwargs(self) -> dict:
        """Keyword arguments for ``FlowLLM`` built from these settings."""
        return {
            "device": None if self.device == "auto" else self.device,
            "dtype": None if self.dtype == "auto" else self.dtype,
            "max_ram_bytes": parse_size(self.max_ram),
            "max_vram_bytes": parse_size(self.max_vram),
            "max_resident_layers": int(self.max_layers) if self.max_layers else None,
            "kv_bits": 8 if self.low_memory and self.kv_bits == 16 else self.kv_bits,
            "low_memory": self.low_memory,
            "prefetch": self.prefetch,
            "predictor": self.predictor,
            "auto_predictor": self.predictor,
            "predict_budget": self.predict_budget,
        }


def parse_size(text: str) -> int | None:
    """``"4GB"`` -> bytes. Empty means no cap."""
    if not text or not str(text).strip():
        return None
    match = _SIZE.match(str(text))
    if not match:
        raise ValueError(f"not a size: {text!r} (try 512MB or 4GB)")
    unit = (match.group(2) or "b").lower()
    scale = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3, "tb": 1024**4}[unit]
    return int(float(match.group(1)) * scale)


def _coerce(name: str, value, default):
    if name in _CHOICES:
        allowed = _CHOICES[name]
        value = type(allowed[0])(value)
        if value not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(map(str, allowed))}")
        return value
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(default, int):
        number = int(value)
        if number < 1:
            raise ValueError(f"{name} must be at least 1")
        return number
    if isinstance(default, float):
        number = float(value)
        if name == "temperature" and not 0.0 <= number <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if name in {"top_p", "predict_budget"} and not 0.0 < number <= 1.0:
            raise ValueError(f"{name} must be in (0, 1]")
        return number
    if isinstance(default, list):
        items = value.splitlines() if isinstance(value, str) else list(value)
        return [str(item).strip() for item in items if str(item).strip()]
    text = str(value).strip() if name != "system_prompt" else str(value)
    if name in {"max_ram", "max_vram"}:
        parse_size(text)
    if name == "max_layers" and text:
        if not text.isdigit():
            raise ValueError("max_layers must be a whole number or empty")
    if name == "gpu_layers":
        text = text or "auto"
        if text != "auto" and not text.lstrip("-").isdigit():
            raise ValueError("gpu_layers must be auto or a whole number (-1 = all)")
    return text
