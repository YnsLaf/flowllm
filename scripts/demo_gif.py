"""Record the README's animations as SVG frames.

usage: python scripts/demo_gif.py app OUT_DIR       # the terminal app: home screen, then a chat
       python scripts/demo_gif.py banner OUT_DIR    # the banner: the logo settling, then streaming

Each run writes OUT_DIR/0000.svg, 0001.svg, ... and OUT_DIR/times.txt (seconds
since the start, one line per frame). The README's GIFs were made from them
with headless Chromium (one screenshot per SVG) and ffmpeg (palettegen and
paletteuse, frame durations from times.txt).

The app recording runs the real terminal app (flowllm.tui.FlowApp). Only the
model and the machine are stand-ins, because the recording machine has
neither: the model replays the scripted answer below at 20 tok/s with the
first token after 1.2 s, inside what Qwen3-30B-A3B measured on a 16 GB
MacBook Air M5 (16.1 to 25.7 tok/s, first token after 1.1 to 2.1 s; see the
README). The machine line and the model sizes are that Mac's, as in the docs.
"""

from __future__ import annotations

import asyncio
import io
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console  # noqa: E402
from rich.text import Text  # noqa: E402

from flowllm import shell, tui, ui  # noqa: E402

GIB = 2**30
FPS = 12

QUESTION = "Why does a 30B model run on 16 GB?"
ANSWER = (
    "Only a small part of it works on each word. Qwen3-30B-A3B has 128 experts per layer "
    "and uses 8 of them for each token. flowllm keeps the rest of the model in memory, "
    "caches the experts that get used on the GPU, and reads the missing ones from the SSD."
)
RATE = 20.0
FIRST_TOKEN = 1.2

# Sizes on disk as the docs give them (10^9 bytes); the app shows them in GiB, as on the Mac.
MODELS = [
    shell.Model("Qwen3-30B-A3B-Instruct-2507-4bit", "MLX", "mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", round(17.2e9)),
    shell.Model("Qwen2.5-32B-Instruct-4bit", "MLX", "mlx:mlx-community/Qwen2.5-32B-Instruct-4bit", round(18.4e9)),
    shell.Model("qwen-image-2512-mflux-q4", "image", "image:qwen-image-2512-mflux-q4", round(27.6e9)),
    shell.Model("qwen2.5:7b", "Ollama", "ollama:qwen2.5:7b", round(4.68e9)),
]
FREE = round(11.6 * GIB)


def machine_line() -> Text:
    """shell.machine_line() as it reads on the 16 GB MacBook Air M5."""
    line = Text("Apple M5", style=f"bold {ui.INK}")
    line.append("  ·  16 GB  ·  ", style=ui.MUTED)
    line.append(f"{FREE / GIB:.1f} GB free", style=f"bold {ui.ACCENT}")
    return line


class StandIn:
    """Replays ANSWER word by word at RATE tok/s."""

    def stream(self, messages, max_new_tokens, temperature, top_p):
        time.sleep(FIRST_TOKEN)
        for index, word in enumerate(ANSWER.split(" ")):
            if index:
                time.sleep(1 / RATE)
            yield (" " if index else "") + word

    def count_tokens(self, text):
        return len(text.split()) + 1

    def describe(self):
        return "MLX · expert cache"

    def context_length(self):
        return None

    def close(self):
        pass


# Block elements from DejaVu Sans Mono: its full and half blocks meet without
# the hairline seams JetBrains Mono leaves between cells. Text stays JetBrains Mono.
FONTS = """@font-face { font-family: "Blocks"; src: local("DejaVu Sans Mono"); unicode-range: U+2580-259F; }
    @font-face { font-family: "Blocks"; src: local("DejaVu Sans Mono Bold"); font-weight: 700; unicode-range: U+2580-259F; }
"""


def bare(svg: str) -> str:
    """No window: drop the title and the three dots, and crop to the window's inside."""
    svg = re.sub(r'<text class="[^"]*-title".*?</text>', "", svg, flags=re.S)
    svg = re.sub(r'<g transform="translate\(26,22\)">.*?</g>', "", svg, flags=re.S)
    svg = svg.replace('stroke="rgba(255,255,255,0.35)"', 'stroke="none"').replace('rx="8"', 'rx="0"')
    left, top, width, height = map(float, re.search(
        r'<rect fill="[^"]*" stroke="none" stroke-width="1" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', svg
    ).groups())
    text_x, text_y = map(float, re.search(r'<g transform="translate\(([\d.]+), ([\d.]+)\)" clip-path', svg).groups())
    first = text_y - (text_x - left)  # as much room above the text as to its left
    box = f'viewBox="{left} {first} {width} {top + height - first}"'
    return re.sub(r'viewBox="[^"]*"', box, svg, count=1)


class Frames:
    def __init__(self, out: Path):
        self.out = out
        self.started = time.monotonic()
        self.times: list[float] = []
        out.mkdir(parents=True, exist_ok=True)

    def add(self, svg: str) -> None:
        svg = re.sub(r"@font-face \{.*?\}\s*", "", svg, flags=re.S)
        svg = svg.replace("<style>", "<style>\n    " + FONTS, 1)
        svg = svg.replace("font-family: Fira Code, monospace", "font-family: Blocks, JetBrains Mono, monospace")
        (self.out / f"{len(self.times):04d}.svg").write_text(svg, encoding="utf-8")
        self.times.append(time.monotonic() - self.started)

    def close(self) -> None:
        (self.out / "times.txt").write_text("".join(f"{t:.3f}\n" for t in self.times), encoding="utf-8")


def record_app(out: Path) -> None:
    shell.find_models = lambda: MODELS
    shell.machine_line = machine_line
    tui.FlowApp.refresh_free = lambda self: setattr(self, "free_bytes", FREE)
    import flowllm.chat_engines as engines

    engines.open_engine = lambda ref, **kw: (time.sleep(0.8), StandIn())[1]

    app = tui.FlowApp(run_command=lambda line: None)
    frames = Frames(out)

    async def hold(pilot, seconds: float) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            await pilot.pause(1 / FPS)
            frames.add(app.export_screenshot(title="flowllm"))

    async def type_line(pilot, line: str) -> None:
        for char in line:
            await pilot.press(char if char != " " else "space")
            await hold(pilot, 0.07)
        await hold(pilot, 0.35)
        await pilot.press("enter")

    async def scenario() -> None:
        async with app.run_test(size=(104, 30)) as pilot:
            await hold(pilot, 3.2)
            await type_line(pilot, "chat 1")
            await hold(pilot, 1.6)
            await type_line(pilot, QUESTION)
            while app.answering or not app.messages or app.messages[-1]["role"] != "assistant":
                await hold(pilot, 0.2)
            await hold(pilot, 3.5)

    asyncio.run(scenario())
    frames.close()


def record_banner(out: Path) -> None:
    from rich.terminal_theme import MONOKAI, TerminalTheme

    # docs/banner.png's background.
    ansi = [tuple(MONOKAI.ansi_colors[i]) for i in range(16)]
    ansi[7] = ansi[15] = (232, 255, 252)  # "bold white" while a letter lands, as in the app
    theme = TerminalTheme((20, 26, 28), tuple(MONOKAI.foreground_color), ansi[:8], ansi[8:])
    frames = Frames(out)
    seconds = ui.INTRO_SECONDS + 2 * ui.STREAM_SECONDS + 1.2
    for index in range(int(seconds * FPS)):
        t = index / FPS
        console = Console(record=True, width=len(ui.BIG[0]) + 2, file=io.StringIO(), force_terminal=True, color_system="truecolor")
        console.print(ui.banner_at(t) if t < seconds - 1.0 else ui.banner())
        frames.add(bare(console.export_svg(title="", theme=theme)))
        frames.times[-1] = t
    frames.close()


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in {"app", "banner"}:
        print(__doc__.split("\n\n")[1])
        return 2
    (record_app if sys.argv[1] == "app" else record_banner)(Path(sys.argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
