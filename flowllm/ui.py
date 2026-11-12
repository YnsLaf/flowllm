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
# The logo's mark, an italic F fed by three speed lines, and the wordmark,
# both drawn on a pixel grid and printed two pixel rows per text row with
# half blocks. Every printed cell knows what it belongs to, so the
# animations only change styles and the text never moves.

TAGLINE = "stream layers   ·   keep what fits   ·   fetch only what fires"
SUBTITLE = "open models, ordinary hardware"

# The F: 10 pixel rows. Each pair of rows moves one pixel left (the slant).
_F_ROWS = 10
_F_WIDTH = 16
# Speed lines on the text rows of the top arm, the middle arm and the foot.
_LINES = {0: 8, 2: 6, 4: 4}
_GLYPHS = {
    "f": (".##", "#..", "###", "#..", "#..", "#.."),
    "l": ("#", "#", "#", "#", "#", "#"),
    "o": ("....", "....", ".##.", "#..#", "#..#", ".##."),
    "w": (".....", ".....", "#...#", "#...#", "#.#.#", ".#.#."),
    "m": (".....", ".....", "####.", "#.#.#", "#.#.#", "#.#.#"),
}
_WORD = "flowllm"
_HALF = {(True, True): "█", (True, False): "▀", (False, True): "▄", (False, False): " "}

# Seconds: the logo settles out of noise, then the lines stream.
INTRO_SECONDS = 1.4
STREAM_SECONDS = 1.6


def _f_pixels() -> list[list[bool]]:
    grid = [[False] * _F_WIDTH for _ in range(_F_ROWS)]
    for y in range(_F_ROWS):
        left = 4 - y // 2
        for x in range(left, left + 3):
            grid[y][x] = True
        if y < 2:
            for x in range(left, left + 12 - (1 - y)):
                grid[y][x] = True
        if 4 <= y < 6:
            for x in range(left, left + 9 - (5 - y)):
                grid[y][x] = True
    return grid


def _word_pixels() -> list[list[bool]]:
    rows = [[] for _ in range(6)]
    for index, letter in enumerate(_WORD):
        glyph = _GLYPHS[letter]
        for y in range(6):
            rows[y].extend(char == "#" for char in glyph[y])
            if index < len(_WORD) - 1:
                rows[y].append(False)
    return rows


def _halves(grid: list[list[bool]]) -> list[str]:
    return ["".join(_HALF[(grid[y][x], grid[y + 1][x])] for x in range(len(grid[0]))) for y in range(0, len(grid), 2)]


def logo_cells() -> list[list[tuple[str, str, float]]]:
    """Five rows of ``(char, kind, position)``: kind is line, mark, word or space.

    ``position`` runs from 0 at a line's left end to 1 at its right end, and
    over the whole width for the other kinds.
    """
    mark = _halves(_f_pixels())
    word = _halves(_word_pixels())
    lead = max(_LINES.values()) + 1
    width = lead + _F_WIDTH + 3 + len(word[0])
    rows = []
    for row in range(5):
        cells: list[tuple[str, str, float]] = [(" ", "space", 0.0)] * lead
        for char in mark[row]:
            cells.append((char, "mark" if char != " " else "space", len(cells) / width))
        length = _LINES.get(row, 0)
        if length:
            # The line ends one cell before the F's first cell in that row.
            end = lead + len(mark[row]) - len(mark[row].lstrip()) - 1
            for x in range(end - length, end):
                cells[x] = ("━", "line", (x - end + length) / max(1, length - 1))
        cells.extend((" ", "space", 0.0) for _ in range(3))
        text = word[row - 1] if 1 <= row <= 3 else " " * len(word[0])
        for char in text:
            cells.append((char, "word" if char != " " else "space", len(cells) / width))
        rows.append(cells)
    return _trim(rows)


def _trim(rows):
    """Drop columns that are empty in every row, on the left."""
    while rows and all(row and row[0][1] == "space" for row in rows):
        rows = [row[1:] for row in rows]
    return rows


def _mix(dark: str, light: str, level: float) -> str:
    level = min(1.0, max(0.0, level))
    a = [int(dark[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(light[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * level):02x}" for x, y in zip(a, b))


def _still_style(kind: str, position: float) -> str:
    if kind == "line":
        # Dim at the tail, full teal where it meets the F.
        return _mix(ACCENT_DIM, ACCENT, 0.25 + 0.75 * position)
    return f"bold {INK}"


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
    """The lines streaming into the F: bright pulses run along each line."""

    def style_of(x, y, char, kind, position):
        if kind != "line":
            return char, _still_style(kind, position)
        length = _LINES[y]
        # Each line has its own pace; a pulse runs from tail to F and repeats.
        speed = {0: 1.15, 2: 0.9, 4: 0.7}[y]
        head = ((t * speed + y * 0.21) % 1.0) * (length + 3) - 1.5
        distance = abs(position * (length - 1) - head)
        glow = max(0.0, 1 - distance / 1.6)
        base = 0.2 + 0.55 * position
        return "━", _mix(ACCENT_DIM, "#E8FFFC", min(1.0, base + glow * 0.9)) if glow > 0.05 else _mix(ACCENT_DIM, ACCENT, base)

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

    ``stream=False`` plays the intro only; ``PinnedBanner`` streams after it.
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


class PinnedBanner:
    """The banner fixed at the top of the terminal, its lines streaming, while the rest scrolls below.

    ``with PinnedBanner(out): ...`` plays the intro, then confines scrolling
    to the rows under the banner (a DEC scroll region) and redraws only the
    line cells from a background thread, each frame as one write that saves
    and restores the cursor, so typing and printing below are not disturbed.
    Leaving the block gives the whole screen back and leaves the banner still.
    """

    HEIGHT = 9  # five logo rows, a blank, the tagline, the name, a blank
    MIN_COLUMNS = 66
    MIN_ROWS = 20

    def __init__(self, out: Console, fps: float = 12.0):
        self.out = out
        self.fps = fps
        self._stop = None
        self._thread = None

    @classmethod
    def fits(cls, out: Console) -> bool:
        if not out.is_terminal:
            return False
        size = shutil.get_terminal_size((0, 0))
        return size.columns >= cls.MIN_COLUMNS and size.lines >= cls.MIN_ROWS

    def __enter__(self):
        import threading

        show_banner(self.out, animate=True, stream=False)
        rows = shutil.get_terminal_size((80, 24)).lines
        self._write(f"\0337\033[{self.HEIGHT + 1};{rows}r\0338\033[{self.HEIGHT + 1};1H")
        self._cells = [
            (y, x) for y, row in enumerate(logo_cells()) for x, (_char, kind, _position) in enumerate(row) if kind == "line"
        ]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="flowllm-banner", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            self._write(self._frame(None) + "\0337\033[r\0338")
        return False

    def _loop(self) -> None:
        started = time.monotonic()
        while not self._stop.wait(1 / self.fps):
            self._write(self._frame(time.monotonic() - started))

    def _frame(self, t: float | None) -> str:
        """The line cells of one frame, positioned absolutely, inside a cursor save and restore."""
        from io import StringIO

        rendered = banner() if t is None else banner_stream(t)
        rows = rendered.renderables[:5]
        buffer = StringIO()
        painter = Console(file=buffer, force_terminal=True, color_system=self.out.color_system, width=200)
        parts = ["\0337"]
        for y, x in self._cells:
            buffer.seek(0)
            buffer.truncate()
            painter.print(rows[y][x : x + 1], end="")
            parts.append(f"\033[{y + 1};{x + 1}H{buffer.getvalue()}")
        parts.append("\0338")
        return "".join(parts)

    def _write(self, text: str) -> None:
        stream = self.out.file
        try:
            stream.write(text)
            stream.flush()
        except (OSError, ValueError):
            pass


def live_banner(out: Console, below=()):
    """A Live display whose banner keeps streaming, for commands that only wait.

    ``below`` are renderables shown under it. Use as a context manager.
    """
    from rich.live import Live

    started = time.monotonic()
    return Live(
        get_renderable=lambda: Group(banner_at(time.monotonic() - started), Text(""), *below),
        console=out,
        refresh_per_second=20,
        transient=False,
    )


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
