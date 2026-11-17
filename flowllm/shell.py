"""What the home screen shows: this Mac, its models (numbered, so `chat 1`
is enough) and the commands. The app itself is in tui.py."""

from __future__ import annotations

import difflib
import os
from dataclasses import dataclass

from rich.console import Group
from rich.table import Table
from rich.text import Text

from .ui import ACCENT, ACCENT_DIM, INK, MUTED, WARN, format_bytes

LEAVE = {"exit", "quit", "q"}
# Commands whose first argument is a model, so a number from the list works.
TAKES_MODEL = {"chat", "tune", "plan", "image"}

GROUPS = (
    ("talk", (("chat <n>", "chat with model n; /bye back here, /exit leaves"),)),
    ("draw", (("image <n> <words>", "a picture from image model n, saved and opened"),)),
    ("models", (("models", "list the models again"), ("pull <repo>", "download a model from Hugging Face"))),
    ("speed", (
        ("tune <n>", "find the fastest safe settings for model n"),
        ("selftest --big moe", "flowllm against llama.cpp"),
        ("info", "this Mac and its free memory"),
    )),
    ("engine", (("prepare", "split a model into layer shards"), ("plan", "what stays in memory"), ("bench", "the PyTorch engine against others"))),
    ("here", (("help", "this menu"), ("exit", "leave flowllm"))),
)
# What the input line suggests as you type.
GROUP_COMMANDS = ["chat ", "image ", "models", "pull ", "tune ", "selftest --big moe", "info", "prepare ", "plan ", "bench ", "help"]


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    ref: str
    size_bytes: int


def find_models(directories: list[str] | None = None) -> list[Model]:
    """MLX folders, GGUF files (Ollama's included), prepared flowllm models and image models.

    ``directories`` defaults to ``MODEL_DIRS``. The serve API passes that list
    plus ``~/FlowLLM/models``, where it writes prepared checkpoints.
    """
    from .backends.gguf_files import scan
    from .models import MODEL_DIRS, scan_prepared

    directories = MODEL_DIRS if directories is None else directories
    found: list[Model] = []
    try:
        from .backends.mlx_stream import model_bytes, repo_name, scan_mlx

        for path in scan_mlx(directories):
            name = repo_name(path)
            found.append(Model(name.split("/")[-1], "MLX", f"mlx:{name}", model_bytes(path)))
    except ImportError:
        pass
    for entry in scan(directories):
        ref = f"ollama:{entry.name}" if entry.origin == "ollama" else entry.path
        found.append(Model(entry.name, "Ollama" if entry.origin == "ollama" else "GGUF", ref, entry.size_bytes))
    for entry in scan_prepared(directories):
        found.append(Model(entry.name, "flowllm", entry.path, entry.size_bytes))
    from .images import PREFIX, display_name, image_bytes, scan_images

    for path in scan_images(directories):
        found.append(Model(display_name(path), "image", f"{PREFIX}{path}", image_bytes(path)))
    return found


def machine_line() -> Text:
    import platform

    import psutil

    from .backends.mlx_stream import available_memory

    chip = platform.processor() or platform.machine()
    try:
        import subprocess

        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip() or chip
    except (OSError, subprocess.SubprocessError):
        pass
    total = psutil.virtual_memory().total
    free = available_memory(True)
    line = Text(chip, style=f"bold {INK}")
    line.append(f"  ·  {total / 2**30:.0f} GB  ·  ", style=MUTED)
    line.append(f"{free / 2**30:.1f} GB free", style=f"bold {ACCENT}" if free >= 10 * 2**30 else f"bold {WARN}")
    if free < 10 * 2**30:
        line.append("  close big apps for the fastest runs", style=MUTED)
    return line


def models_table(models: list[Model]) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="right", style=f"bold {ACCENT}")
    table.add_column(style=f"bold {INK}")
    table.add_column(style=MUTED)
    table.add_column(justify="right", style=MUTED)
    if not models:
        table.add_row("", Text("no models yet", style=MUTED), Text("pull mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", style=ACCENT_DIM), "")
    for number, model in enumerate(models, start=1):
        table.add_row(str(number), model.name, model.kind, format_bytes(model.size_bytes) if model.size_bytes else "")
    return table


def commands_table() -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style=ACCENT_DIM, justify="right")
    table.add_column(style=f"bold {ACCENT}")
    table.add_column(style=MUTED)
    for group, rows in GROUPS:
        for index, (command, text) in enumerate(rows):
            table.add_row(group if index == 0 else "", command, text)
    return table


def menu(models: list[Model], machine: Text | None = None) -> Group:
    parts = []
    if machine is not None:
        parts += [machine, Text("")]
    parts += [Text("models", style=f"bold {ACCENT_DIM}"), models_table(models), Text("")]
    parts += [Text("commands", style=f"bold {ACCENT_DIM}"), commands_table(), Text("")]
    return Group(*parts)


def expand(tokens: list[str], models: list[Model]) -> list[str]:
    """``chat 2`` -> ``chat mlx:...``: a number after a model command is a model from the list."""
    if len(tokens) >= 2 and tokens[0] in TAKES_MODEL and tokens[1].isdigit():
        index = int(tokens[1]) - 1
        if 0 <= index < len(models):
            return [tokens[0], models[index].ref, *tokens[2:]]
    return tokens


def suggestion(word: str) -> str | None:
    from .cli import COMMANDS

    known = (*COMMANDS, "models", "help", "clear", "exit")
    match = difflib.get_close_matches(word, known, n=1, cutoff=0.6)
    return match[0] if match else None


def interactive(stdin=None, stdout=None) -> bool:
    import sys

    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    try:
        return stdin.isatty() and stdout.isatty() and os.environ.get("FLOWLLM_NO_SHELL") != "1"
    except (AttributeError, ValueError):
        return False
