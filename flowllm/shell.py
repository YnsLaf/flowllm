"""`flowllm` on its own: a home screen that stays open until you type exit.

The banner stays at the top, its lines streaming, and the menu below shows
this Mac, the models on it (numbered, so `chat 1` is enough) and the
commands. Every command runs as it would from the shell, without its own
banner, and comes back here when it ends, fails or is stopped with Ctrl+C.
Tab completes commands and model numbers; the arrow keys go through the
history, which is kept between sessions.
"""

from __future__ import annotations

import difflib
import os
import shlex
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from .ui import ACCENT, ACCENT_DIM, INK, MUTED, WARN, format_bytes

HISTORY = Path.home() / ".cache" / "flowllm" / "shell_history"
LEAVE = {"exit", "quit", "q"}
# Commands whose first argument is a model, so a number from the list works.
TAKES_MODEL = {"chat", "tune", "plan"}

GROUPS = (
    ("talk", (("chat <n>", "chat with model n from the list"), ("ui", "the chat page in your browser"))),
    ("models", (("models", "list the models again"), ("pull <repo>", "download a model from Hugging Face"))),
    ("speed", (
        ("tune <n>", "find the fastest safe settings for model n"),
        ("selftest --big moe", "flowllm against llama.cpp"),
        ("info", "this Mac and its free memory"),
    )),
    ("engine", (("prepare", "split a model into layer shards"), ("plan", "what stays in memory"), ("bench", "the PyTorch engine against others"))),
    ("here", (("help", "this menu"), ("clear", "a clean screen"), ("exit", "leave flowllm"))),
)


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    ref: str
    size_bytes: int


def find_models() -> list[Model]:
    """MLX folders, GGUF files (Ollama's included) and prepared flowllm models."""
    from .backends.gguf_files import scan
    from .webui import library
    from .webui.settings import Settings

    directories = Settings().model_dirs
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
    for entry in library.scan_prepared(directories):
        found.append(Model(entry.name, "flowllm", entry.path, entry.size_bytes))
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


def _prompt() -> str:
    # \001 and \002 tell readline the colour codes take no space.
    return "\001\033[1;38;2;46;196;182m\002flowllm\001\033[0m\002 \001\033[38;2;31;111;120m\002›\001\033[0m\002 "


def _readline(models: list[Model]) -> None:
    try:
        import readline
    except ImportError:
        return
    from .cli import COMMANDS

    words = sorted({*COMMANDS, "models", "help", "clear", "exit"})

    def complete(text: str, state: int):
        line = readline.get_line_buffer().split()
        first = not line or (len(line) == 1 and not readline.get_line_buffer().endswith(" "))
        pool = words if first else [str(n) for n in range(1, len(models) + 1)] + [m.ref for m in models]
        options = [word for word in pool if word.startswith(text)]
        return options[state] if state < len(options) else None

    readline.set_completer(complete)
    if "libedit" in (readline.__doc__ or ""):
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")
    try:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        readline.read_history_file(HISTORY)
    except OSError:
        pass


def _save_history() -> None:
    try:
        import readline

        readline.set_history_length(500)
        readline.write_history_file(HISTORY)
    except (ImportError, OSError):
        pass


def run_shell(out: Console, run_command, reader=input) -> int:
    """The loop. ``run_command(argv)`` runs one flowllm command; tests pass fakes."""
    models = find_models()
    out.print(menu(models, machine_line()))
    _readline(models)
    try:
        while True:
            try:
                line = reader(_prompt())
            except EOFError:
                out.print()
                break
            except KeyboardInterrupt:
                out.print(Text("  exit leaves flowllm", style=MUTED))
                continue
            try:
                tokens = shlex.split(line)
            except ValueError as exc:
                out.print(Text(f"  {exc}", style=WARN))
                continue
            if not tokens:
                continue
            word = tokens[0].lower()
            if word in LEAVE:
                break
            if word in {"help", "?", "menu"}:
                out.print(menu(models))
                continue
            if word == "clear":
                out.file.write("\033[J")
                out.print(menu(models, machine_line()))
                continue
            if word == "models":
                models = find_models()
                out.print(models_table(models))
                out.print()
                continue
            if word == "flowllm":
                tokens = tokens[1:]
                if not tokens:
                    continue
            from .cli import COMMANDS

            if tokens[0] not in COMMANDS:
                guess = suggestion(tokens[0])
                hint = f"  did you mean {guess}?" if guess else "  type help for the commands"
                out.print(Text(f"  {tokens[0]}: not a flowllm command.{hint}", style=WARN))
                continue
            try:
                run_command(expand(tokens, models))
            except KeyboardInterrupt:
                out.print(Text("\n  stopped", style=MUTED))
            except SystemExit:
                pass
            out.print()
    finally:
        _save_history()
    return 0


def interactive(stdin=None, stdout=None) -> bool:
    import sys

    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    try:
        return stdin.isatty() and stdout.isatty() and os.environ.get("FLOWLLM_NO_SHELL") != "1"
    except (AttributeError, ValueError):
        return False
