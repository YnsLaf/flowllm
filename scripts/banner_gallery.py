"""Ten drafts of the flowllm terminal banner: each one still, and animated beside it.

usage: python scripts/banner_gallery.py            # all ten, animated, Ctrl+C to quit
       python scripts/banner_gallery.py --static   # all ten still, printed once

Every draft is the logo's mark (an italic F fed by three speed lines) and the
wordmark in a small block font, five rows high. The animations show what
flowllm does: lines streaming in, layers loading one by one, a few experts
lighting up out of many. When the window is too short for all ten, Enter
shows the next ones.
"""

from __future__ import annotations

import math
import random
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rich.console import Console, Group  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402

from flowllm.ui import ACCENT, ACCENT_DIM, INK, MUTED  # noqa: E402

# The mark: 'F' cells are the letter, 'L' cells the speed lines.
MARK = (
    "LLLLL ▄██████▀",
    "     ██▀      ",
    "LLL █████▀    ",
    "   ██▀        ",
    "L ▀▀          ",
)
# A five-glyph block font, three rows; the wordmark sits on rows 1 to 3.
GLYPHS = {
    "f": ("▄▀▀", "█▀ ", "▀  "),
    "l": ("█", "█", "▀"),
    "o": ("   ", "█▀█", "▀▀▀"),
    "w": ("     ", "█ ▄ █", "▀▀ ▀▀"),
    "m": ("     ", "█▀█▀█", "▀ ▀ ▀"),
}
WORD = "flowllm"
FRAME_SECONDS = 1 / 20


def word_rows(text: str = WORD, upto: int | None = None) -> list[str]:
    letters = text if upto is None else text[:upto]
    rows = ["", "", ""]
    for index, letter in enumerate(letters):
        for row in range(3):
            rows[row] += GLYPHS[letter][row] + (" " if index < len(letters) - 1 else "")
    width = sum(len(GLYPHS[c][0]) + 1 for c in text) - 1
    return [row.ljust(width) for row in rows]


def styled(row: str, letter: str, line: str) -> Text:
    """One mark row: speed-line cells as ━ in ``line``, letter cells in ``letter``."""
    text = Text()
    for char in row:
        if char == "L":
            text.append("━", style=line)
        elif char == " ":
            text.append(" ")
        else:
            text.append(char, style=letter)
    return text


def compose(mark: list[Text], word: list[Text], tagline: Text | None = None) -> Group:
    """Mark on the left, wordmark beside it on rows 1 to 3."""
    lines = []
    for row in range(5):
        line = Text()
        line.append_text(mark[row])
        line.append("   ")
        if 1 <= row <= 3:
            line.append_text(word[row - 1])
        lines.append(line)
    if tagline is not None:
        lines.append(tagline)
    return Group(*lines)


def plain_word(style: str = f"bold {INK}") -> list[Text]:
    return [Text(row, style=style) for row in word_rows()]


class Draft:
    name = ""

    def frame(self, t: float | None) -> Group:
        """``t`` in seconds since start; None is the still version."""
        raise NotImplementedError


class Sweep(Draft):
    name = "sweep: a highlight runs across, like today's banner"

    def frame(self, t):
        if t is None:
            return compose([styled(row, f"bold {INK}", ACCENT) for row in MARK], plain_word())
        width = len(MARK[0]) + 3 + len(word_rows()[0])
        center = (t * 26) % (width + 20) - 10

        def paint(row: str, offset: int) -> Text:
            text = Text()
            for index, char in enumerate(row):
                if char == " ":
                    text.append(" ")
                    continue
                distance = abs(offset + index - center)
                base = ACCENT if char == "L" else f"bold {INK}"
                style = "bold white" if distance < 2 else f"bold {ACCENT}" if distance < 6 else base
                text.append("━" if char == "L" else char, style=style)
            return text

        mark = [paint(row, 0) for row in MARK]
        word = [paint(row, len(MARK[0]) + 3) for row in word_rows()]
        return compose(mark, word)


class Stream(Draft):
    name = "stream: the lines flow into the F"

    def frame(self, t):
        mark = []
        for row in MARK:
            text = Text()
            for index, char in enumerate(row):
                if char == "L":
                    if t is None:
                        text.append("━", style=ACCENT)
                    else:
                        phase = (index - t * 14) % 4
                        text.append("━" if phase < 2.4 else "╸", style=f"bold {ACCENT}" if phase < 1.2 else ACCENT_DIM)
                elif char == " ":
                    text.append(" ")
                else:
                    text.append(char, style=f"bold {INK}")
            mark.append(text)
        return compose(mark, plain_word())


class Layers(Draft):
    name = "layers: rows load one after another, as layers stream"

    def frame(self, t):
        lit = 5 if t is None else int(t * 6) % 8
        mark = []
        for row_index, row in enumerate(MARK):
            done = row_index < lit
            mark.append(styled(row, f"bold {INK}" if done else ACCENT_DIM, ACCENT if done else ACCENT_DIM))
        return compose(mark, plain_word())


class Experts(Draft):
    name = "experts: 8 of 64 light up for each word, the rest stay dark"

    def frame(self, t):
        cells = 64
        rng = random.Random(0 if t is None else int(t * 8))
        lit = set(rng.sample(range(cells), 8)) if t is not None else set(range(0, cells, 8))
        mark = []
        for row in range(5):
            text = Text()
            if row in (0, 4):
                text.append(" " * 16)
            else:
                for col in range(16):
                    index = (row - 1) * 16 + col
                    if index >= cells:
                        text.append(" ")
                    else:
                        text.append("■" if index in lit else "·", style=f"bold {ACCENT}" if index in lit else ACCENT_DIM)
            mark.append(text)
        return compose(mark, plain_word())


class Typewriter(Draft):
    name = "typewriter: the name types itself next to the mark"

    def frame(self, t):
        mark = [styled(row, f"bold {INK}", ACCENT) for row in MARK]
        if t is None:
            return compose(mark, plain_word())
        cycle = t % 6
        upto = min(len(WORD), int(cycle * 3))
        rows = word_rows(WORD, upto) if upto else ["", "", ""]
        cursor = "▌" if int(t * 3) % 2 == 0 else " "
        word = [Text(row.rstrip() + (" " + cursor if index == 1 else ""), style=f"bold {INK}")
                for index, row in enumerate(rows)]
        return compose(mark, word)


class Pulse(Draft):
    name = "pulse: the whole logo breathes"

    def frame(self, t):
        level = 1.0 if t is None else 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 2.4))
        teal = _mix("#0B2E31", ACCENT, level)
        ink = _mix("#3A4448", INK, level)
        mark = [styled(row, f"bold {ink}", teal) for row in MARK]
        return compose(mark, plain_word(f"bold {ink}"))


class Scanline(Draft):
    name = "scanline: a bright line moves down, like a screen refresh"

    def frame(self, t):
        line = -1 if t is None else int(t * 7) % 7
        mark, word = [], []
        for row_index, row in enumerate(MARK):
            hot = row_index == line
            mark.append(styled(row, "bold white" if hot else f"bold {INK}", "bold white" if hot else ACCENT))
        for row_index, row in enumerate(word_rows(), start=1):
            word.append(Text(row, style="bold white" if row_index == line else f"bold {ACCENT}"))
        return compose(mark, word)


class Loading(Draft):
    name = "loading: the lines fill like a progress bar, then the F lights"

    def frame(self, t):
        cycle = 1.0 if t is None else (t % 4) / 3
        mark = []
        for row in MARK:
            text = Text()
            positions = [i for i, c in enumerate(row) if c == "L"]
            for index, char in enumerate(row):
                if char == "L":
                    filled = positions.index(index) < len(positions) * min(1.0, cycle)
                    text.append("━" if filled else "─", style=f"bold {ACCENT}" if filled else ACCENT_DIM)
                elif char == " ":
                    text.append(" ")
                else:
                    text.append(char, style=f"bold {INK}" if cycle >= 1 else ACCENT_DIM)
            mark.append(text)
        return compose(mark, plain_word(f"bold {INK}" if cycle >= 1 else ACCENT_DIM))


class Settle(Draft):
    name = "settle: noise resolves into the logo"

    def frame(self, t):
        progress = 1.0 if t is None else min(1.0, (t % 5) / 2.5)
        rng = random.Random(int((t or 0) * 20))
        noise = "░▒▓▖▗▘▝"

        def settle(row: str, style: str) -> Text:
            text = Text()
            for char in row:
                if char == " ":
                    text.append(" ")
                elif rng.random() < progress:
                    text.append("━" if char == "L" else char, style=ACCENT if char == "L" else style)
                else:
                    text.append(rng.choice(noise), style=ACCENT_DIM)
            return text

        mark = [settle(row, f"bold {INK}") for row in MARK]
        word = [settle(row, f"bold {INK}") for row in word_rows()]
        return compose(mark, word)


class Tagline(Draft):
    name = "tagline: the three ideas appear under the logo, one by one"

    def frame(self, t):
        mark = [styled(row, f"bold {INK}", ACCENT) for row in MARK]
        parts = ("stream layers", "keep what fits", "fetch only what fires")
        shown = 3 if t is None else min(3, int((t % 6) / 1.2))
        tagline = Text()
        for index, part in enumerate(parts[:shown]):
            if index:
                tagline.append("  ·  ", style=ACCENT_DIM)
            tagline.append(part, style=MUTED)
        return compose(mark, plain_word(), tagline)


DRAFTS = (Sweep(), Stream(), Layers(), Experts(), Typewriter(), Pulse(), Scanline(), Loading(), Settle(), Tagline())


def _mix(dark: str, light: str, level: float) -> str:
    a = [int(dark[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(light[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * level):02x}" for x, y in zip(a, b))


def gallery(drafts, t: float, first: int, total: int) -> Table:
    table = Table(box=None, pad_edge=False, show_header=True, header_style=f"bold {ACCENT}", padding=(0, 3, 1, 0))
    table.add_column("#", style=f"bold {ACCENT}", justify="right")
    table.add_column("still")
    table.add_column("animated")
    for number, draft in drafts:
        table.add_row(f"{number:02d}", draft.frame(None), draft.frame(t))
        table.add_row("", Text(draft.name, style=MUTED), "")
    table.caption = (
        f"{first}-{first + len(drafts) - 1} of {total}" + ("   Enter: next" if len(drafts) < total else "") + "   Ctrl+C: quit"
    )
    table.caption_style = MUTED
    return table


def main() -> int:
    out = Console(highlight=False)
    numbered = list(enumerate(DRAFTS, start=1))
    if "--static" in sys.argv or not out.is_terminal:
        for number, draft in numbered:
            out.print(Text(f"{number:02d}  {draft.name}", style=f"bold {ACCENT}"))
            out.print(draft.frame(None))
            out.print()
        return 0
    # Each draft takes eight lines: five for the logo, one for its name, two of space.
    per_page = max(1, (out.size.height - 3) // 9)
    page = 0
    pages = [numbered[i : i + per_page] for i in range(0, len(numbered), per_page)]
    started = time.monotonic()
    try:
        with Live(console=out, screen=True, refresh_per_second=20) as live:
            while True:
                shown = pages[page]
                live.update(gallery(shown, time.monotonic() - started, shown[0][0], len(DRAFTS)))
                ready, _, _ = select.select([sys.stdin], [], [], FRAME_SECONDS)
                if ready:
                    sys.stdin.readline()
                    page = (page + 1) % len(pages)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
