"""Image models: find them on this Mac, and draw with one.

The drawing itself runs in mflux's own environment (`uv tool install mflux`),
through backends/image_stream.py, because mflux needs transformers 5 and
flowllm needs transformers 4. This module only finds the model and that
interpreter, and builds the command.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "backends" / "image_stream.py"
OUT_DIR = Path.home() / "flowllm-results" / "images"
PREFIX = "image:"
# Parts image_stream.py streams, as mflux saves Qwen-Image.
PARTS = ("transformer", "text_encoder", "vae")


def is_qwen_image(directory: str | Path) -> bool:
    """An mflux Qwen-Image folder: transformer/, text_encoder/ and vae/ with safetensors."""
    directory = Path(directory)
    if not all((directory / part).is_dir() for part in PARTS):
        return False
    if not any((directory / "transformer").glob("*.safetensors")):
        return False
    # Only Qwen-Image is wired up; a FLUX folder has the same parts.
    return "qwen-image" in _repo_name(directory).lower()


def scan_images(directories: list[str] | None = None, hub: Path | None = None) -> list[Path]:
    """Qwen-Image folders: the newest complete snapshot of each hub repo, plus folders under ``directories``."""
    from .backends.gguf_files import _hub_cache

    found: dict[str, Path] = {}
    hub = hub or _hub_cache()
    for repo in sorted(hub.glob("models--*")) if hub.is_dir() else []:
        snapshots = sorted((repo / "snapshots").glob("*"), key=lambda path: path.stat().st_mtime)
        for snapshot in reversed(snapshots):
            if is_qwen_image(snapshot):
                found[str(snapshot.resolve())] = snapshot
                break
    for directory in directories or []:
        base = Path(directory).expanduser()
        for candidate in [base, *base.glob("*")] if base.is_dir() else []:
            if candidate.is_dir() and is_qwen_image(candidate):
                found.setdefault(str(candidate.resolve()), candidate)
    return sorted(found.values(), key=lambda path: str(path))


def image_bytes(directory: str | Path) -> int:
    return sum(path.stat().st_size for path in Path(directory).glob("*/*.safetensors"))


def display_name(directory: str | Path) -> str:
    return _repo_name(directory).split("/")[-1]


def _repo_name(directory: str | Path) -> str:
    directory = Path(directory)
    if directory.parent.name == "snapshots" and directory.parent.parent.name.startswith("models--"):
        return directory.parent.parent.name[len("models--"):].replace("--", "/")
    return directory.name


def resolve(model: str, directories: list[str] | None = None) -> Path:
    """``image:<folder>``, a folder, or a repo id or name from the scan."""
    if model.startswith(PREFIX):
        model = model[len(PREFIX):]
    path = Path(model).expanduser()
    if path.is_dir():
        if not is_qwen_image(path):
            raise FileNotFoundError(f"{model} is not a Qwen-Image folder (transformer/, text_encoder/, vae/)")
        return path
    for candidate in scan_images(directories):
        if model in (_repo_name(candidate), display_name(candidate)):
            return candidate
    raise FileNotFoundError(f"no image model {model}; pull mflux-community/qwen-image-2512-mflux-q4")


def mflux_python() -> Path | None:
    """The interpreter of mflux's uv tool environment, or FLOWLLM_MFLUX_PYTHON."""
    if os.environ.get("FLOWLLM_MFLUX_PYTHON"):
        candidates = [Path(os.environ["FLOWLLM_MFLUX_PYTHON"])]
    else:
        data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        tools = Path(os.environ["UV_TOOL_DIR"]) if os.environ.get("UV_TOOL_DIR") else data / "uv" / "tools"
        candidates = [tools / "mflux" / "bin" / "python"]
    return next((path for path in candidates if path.is_file()), None)


def default_out(prompt: str, now: float | None = None) -> Path:
    """``~/flowllm-results/images/20261112-180501-a-red-fox.png``."""
    words = re.findall(r"[a-z0-9]+", prompt.lower())[:5]
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    return OUT_DIR / ("-".join([stamp, *words]) + ".png")


def command(
    python: Path,
    model: Path,
    prompt: str,
    out: Path,
    *,
    width: int,
    height: int,
    steps: int,
    seed: int,
    reserve_gb: float,
) -> list[str]:
    return [
        str(python), str(SCRIPT),
        "--model", str(model), "--prompt", prompt, "--out", str(out),
        "--width", str(width), "--height", str(height), "--steps", str(steps),
        "--seed", str(seed), "--reserve-gb", str(reserve_gb),
    ]
