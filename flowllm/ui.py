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

# -- banner -------------------------------------------------------------------
#
# The name in block letters. Every printed cell knows what it is (a block or
# an edge of its shadow), so the animations only change styles and the text
# never moves: the letters settle out of noise, then a light runs across.

TAGLINE = "stream layers   ·   keep what fits   ·   fetch only what fires"
SUBTITLE = "open models, ordinary hardware"

BIG = (
    "███████╗██╗      ██████╗ ██╗    ██╗██╗     ██╗     ███╗   ███╗",
    "██╔════╝██║     ██╔═══██╗██║    ██║██║     ██║     ████╗ ████║",
    "█████╗  ██║     ██║   ██║██║ █╗ ██║██║     ██║     ██╔████╔██║",
    "██╔══╝  ██║     ██║   ██║██║███╗██║██║     ██║     ██║╚██╔╝██║",
    "██║     ███████╗╚██████╔╝╚███╔███╔╝███████╗███████╗██║ ╚═╝ ██║",
    "╚═╝     ╚══════╝ ╚═════╝  ╚══╝╚══╝ ╚══════╝╚══════╝╚═╝     ╚═╝",
)
LOGO_ROWS = len(BIG)

# Seconds: the letters settle out of noise, then the light starts running.
INTRO_SECONDS = 1.4
STREAM_SECONDS = 1.6


def logo_cells() -> list[list[tuple[str, str, float]]]:
    """Rows of ``(char, kind, position)``: kind is block, edge or space; position runs 0 to 1 across."""
    width = max(len(row) for row in BIG)
    rows = []
    for row in BIG:
        cells = []
        for x, char in enumerate(row.ljust(width)):
            kind = "space" if char == " " else "block" if char == "█" else "edge"
            cells.append((char, kind, x / (width - 1)))
        rows.append(cells)
    return rows


def _mix(dark: str, light: str, level: float) -> str:
    level = min(1.0, max(0.0, level))
    a = [int(dark[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(light[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * level):02x}" for x, y in zip(a, b))


def _still_style(kind: str, position: float) -> str:
    # Teal letters with a darker shadow, as block letters are usually drawn.
    return f"bold {ACCENT}" if kind == "block" else ACCENT_DIM


def _footer() -> list[Text]:
    # The name once more as plain text, for logs and screen readers.
    meta = Text("flowllm", style=f"bold {ACCENT}")
    meta.append(f"  {SUBTITLE}", style=MUTED)
    return [Text(""), Text(TAGLINE, style=MUTED), meta]


def _render(style_of) -> Group:
    lines = []
    for y, row in enumerate(logo_cells()):
        text = Text()
        for x, (char, kind, position) in enumerate(row):
            if kind == "space":
                text.append(" ")
                continue
            shown, style = style_of(x, y, char, kind, position)
            text.append(shown, style=style)
        lines.append(text)
    return Group(*lines, *_footer())


def banner() -> Group:
    """The banner, still."""
    return _render(lambda x, y, char, kind, position: (char, _still_style(kind, position)))


_NOISE = "░▒▓▖▗▘▝▚▞"


def banner_settle(t: float) -> Group:
    """The logo settling out of noise from left to right; still from ``INTRO_SECONDS`` on."""
    import random

    def style_of(x, y, char, kind, position):
        jitter = random.Random(x * 31 + y).random()
        lands = (x / 70) * INTRO_SECONDS * 0.7 + jitter * INTRO_SECONDS * 0.25
        if t >= lands + 0.12:
            return char, _still_style(kind, position)
        if t >= lands:
            return char, "bold white"
        if t >= lands - 0.45:
            noise = random.Random(int(t * 30) * 977 + x * 31 + y).choice(_NOISE)
            return noise, _mix("#0B2E31", ACCENT_DIM, 1 - (lands - t) / 0.45)
        return " ", ""

    return _render(style_of)


def banner_stream(t: float) -> Group:
    """A light running across the letters, again and again."""
    width = len(BIG[0])

    def style_of(x, y, char, kind, position):
        # About four seconds per pass, with a short dark gap between passes.
        center = (t * 22) % (width + 30) - 15
        distance = abs(x - center + y * 0.6)
        if distance < 1.5:
            return char, "bold #E8FFFC"
        if distance < 7:
            glow = 1 - distance / 7
            base = ACCENT if kind == "block" else ACCENT_DIM
            return char, f"bold {_mix(base, '#E8FFFC', glow * 0.8)}"
        return char, _still_style(kind, position)

    return _render(style_of)


def banner_at(t: float) -> Group:
    """Intro first, then the stream, as one timeline."""
    return banner_settle(t) if t < INTRO_SECONDS else banner_stream(t - INTRO_SECONDS)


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


def show_banner(out: Console, animate: bool | None = None, *, clear: bool = True, stream: bool = True) -> None:
    """The intro and a short stream, ending still, for commands that print after it.

    ``stream=False`` plays the intro only.
    """
    if clear:
        clear_terminal(out)
    if animate is None:
        animate = bool(out.is_terminal)
    if not animate:
        out.print(banner())
        out.print()
        return
    from rich.live import Live

    started = time.monotonic()
    until = INTRO_SECONDS + (STREAM_SECONDS if stream else 0.0)
    with Live(banner_at(0.0), console=out, refresh_per_second=30, transient=False) as live:
        while (elapsed := time.monotonic() - started) < until:
            live.update(banner_at(elapsed))
            time.sleep(1 / 30)
        live.update(banner())
    out.print()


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
