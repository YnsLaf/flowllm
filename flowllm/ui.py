"""Terminal presentation. One accent, no decoration that does not carry information."""

from __future__ import annotations

import shutil
import time

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ACCENT = "#2EC4B6"
ACCENT_DIM = "#1F6F78"
INK = "#E7EEF2"
MUTED = "#8AA0A6"
WARN = "#E0A45A"

BANNER = (
    "███████╗██╗      ██████╗ ██╗    ██╗██╗     ██╗     ███╗   ███╗",
    "██╔════╝██║     ██╔═══██╗██║    ██║██║     ██║     ████╗ ████║",
    "█████╗  ██║     ██║   ██║██║ █╗ ██║██║     ██║     ██╔████╔██║",
    "██╔══╝  ██║     ██║   ██║██║███╗██║██║     ██║     ██║╚██╔╝██║",
    "██║     ███████╗╚██████╔╝╚███╔███╔╝███████╗███████╗██║ ╚═╝ ██║",
    "╚═╝     ╚══════╝ ╚═════╝  ╚══╝╚══╝ ╚══════╝╚══════╝╚═╝     ╚═╝",
)
TAGLINE = "stream layers   ·   keep what fits   ·   fetch only what fires"


def console() -> Console:
    return Console(highlight=False)


def format_bytes(n: int | None) -> str:
    if n is None:
        return "—"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def banner(phase: float = 1.0) -> Group:
    """ASCII wordmark. ``phase`` in ``[0, 1]`` moves a highlight across it."""
    lines = []
    width = max(len(line) for line in BANNER)
    center = phase * (width + 10) - 5
    for row in BANNER:
        text = Text()
        for index, char in enumerate(row):
            dist = abs(index - center)
            if char == " ":
                text.append(char)
            elif dist < 2.2:
                text.append(char, style="bold white")
            elif dist < 8:
                text.append(char, style=f"bold {ACCENT}")
            else:
                text.append(char, style=ACCENT_DIM)
        lines.append(text)
    subtitle = Text(TAGLINE, style=MUTED)
    subtitle.justify = "left"
    meta = Text("flowllm", style=f"bold {ACCENT}")
    meta.append("  open models, ordinary hardware", style=MUTED)
    return Group(*lines, Text(""), subtitle, meta)


def clear_terminal(out: Console) -> None:
    """Erase the screen and the scrollback.

    Piped output and a console that is not a terminal are left alone.
    ``ESC[H`` homes the cursor, ``ESC[2J`` clears the screen, ``ESC[3J``
    clears the scrollback, and a final home leaves the next print at the top.
    """
    stream = getattr(out, "file", None)
    isatty = getattr(stream, "isatty", None)
    if stream is None or not callable(isatty) or not isatty():
        return
    stream.write("\033[H\033[2J\033[3J\033[H")
    stream.flush()


def show_banner(out: Console, animate: bool | None = None, *, clear: bool = True) -> None:
    if clear:
        clear_terminal(out)
    if animate is None:
        animate = bool(out.is_terminal)
    if not animate:
        out.print(banner(1.0))
        out.print()
        return
    frames = 18
    from rich.live import Live

    with Live(banner(0.0), console=out, refresh_per_second=24, transient=False) as live:
        for step in range(frames):
            live.update(banner(step / (frames - 1)))
            time.sleep(0.028)


def command_table() -> Table:
    table = Table(box=None, pad_edge=False, show_header=False)
    table.add_column(style=f"bold {ACCENT}", min_width=12)
    table.add_column(style=INK)
    rows = (
        ("info", "device, free RAM, free VRAM"),
        ("prepare", "split a model into layer shards"),
        ("plan", "show what will be pinned or streamed"),
        ("chat", "talk to a prepared model"),
        ("predictor", "fit the optional neuron predictor"),
        ("bench", "time flowllm against transformers and AirLLM"),
        ("selftest", "Mac prepare, benchmark, and a zipped report"),
    )
    for name, text in rows:
        table.add_row(name, text)
    return table


def welcome(out: Console, animate: bool | None = None, *, clear: bool = True) -> None:
    show_banner(out, animate=animate, clear=clear)
    width = min(76, shutil.get_terminal_size((80, 24)).columns)
    out.print(
        Panel(
            command_table(),
            title="commands",
            border_style=ACCENT_DIM,
            width=width,
            padding=(1, 2),
        )
    )
    out.print()
    out.print("  [dim]flowllm prepare Qwen/Qwen2.5-0.5B-Instruct --out models/qwen[/dim]")
    out.print("  [dim]flowllm chat models/qwen[/dim]")
    out.print()


def plan_table(manifest, plan, dtype_bytes: int) -> Table:
    table = Table(title="memory plan", header_style=f"bold {ACCENT}", border_style=ACCENT_DIM)
    table.add_column("shard", style=INK)
    table.add_column("kind", style=MUTED)
    table.add_column("where")
    table.add_column("size", justify="right")
    styles = {"vram": f"bold {ACCENT}", "ram": "bold #8FCB6B", "disk": WARN}
    for shard in manifest.shards:
        where = plan.placement(shard.name)
        table.add_row(
            shard.name,
            shard.kind,
            Text(where, style=styles.get(where, INK)),
            format_bytes(shard.numel * dtype_bytes),
        )
    return table
