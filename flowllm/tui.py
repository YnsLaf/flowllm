"""flowllm's terminal app: the home screen and the chat, in one window.

The banner streams at the top the whole time. Below it is one scrollable
area (mouse wheel, Page Up and Page Down): the menu at home, the
conversation in a chat. The input line is at the bottom, with its prompt
in front of it, out of reach of Backspace.

At home: `chat 1` opens model 1 (the screen is cleared first), `models`
refreshes the list, `exit` leaves. Any other command (`tune 1`, `info`,
`selftest --big moe`, `pull ...`) runs in the plain terminal, with its
normal output and scrollback, and Enter comes back.

In a chat: `/bye` goes back home, `/exit` leaves flowllm, `/clear`
forgets the conversation. Ctrl+C stops an answer.

The background is the terminal's own, so a frosted Terminal profile shows
through.
"""

from __future__ import annotations

import os
import shlex
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from rich.console import Group
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.suggester import SuggestFromList
from textual.widget import Widget
from textual.widgets import Input, Label, Static

from . import shell
from .ui import ACCENT, ACCENT_DIM, INK, LOGO_ROWS, MUTED, WARN, banner_at

# Message bubbles: yours dark, the answers lighter, as in Younes' sketch.
YOU_BAND = "#1B2324"
AI_BAND = "#2C3839"
GOOD = "#8FCB6B"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

CSS = f"""
Screen {{ background: ansi_default; layout: vertical; }}
#banner {{ height: 7; padding: 1 2 0 2; background: ansi_default; }}
#body {{ height: 1fr; padding: 0 2; background: ansi_default; scrollbar-size-vertical: 1;
         scrollbar-color: {ACCENT_DIM}; scrollbar-background: ansi_default; }}
#body > Static {{ background: ansi_default; }}
#body > .meta {{ padding: 0 3; color: {MUTED}; }}
#composer {{ height: 2; margin: 1 2 1 2; background: ansi_default; }}
#bar {{ height: 1; background: ansi_default; }}
#entry {{ height: 1; background: ansi_default; }}
#prompt {{ width: auto; height: 1; padding: 0 1 0 0; color: {ACCENT}; text-style: bold; background: ansi_default; }}
Input {{ width: 1fr; height: 1; padding: 0; border: none; background: ansi_default; color: {INK}; }}
Input:focus {{ border: none; }}
Input > .input--placeholder {{ color: {ACCENT_DIM}; }}
Input > .input--suggestion {{ color: {ACCENT_DIM}; }}
"""

HOME_PLACEHOLDER = "type a command  ·  chat 1  ·  models  ·  help  ·  exit"
CHAT_PLACEHOLDER = "write a message  ·  /bye menu  ·  /exit quit  ·  /clear  ·  Ctrl+C stops an answer"

TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9


class History(Input):
    """An input line whose Up and Down keys go through what was typed before."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.past: list[str] = []
        self.position = 0

    def remember(self, line: str) -> None:
        if line and (not self.past or self.past[-1] != line):
            self.past.append(line)
        self.position = len(self.past)

    def key_up(self) -> None:
        if self.past and self.position > 0:
            self.position -= 1
            self.value = self.past[self.position]
            self.cursor_position = len(self.value)

    def key_down(self) -> None:
        if self.position < len(self.past) - 1:
            self.position += 1
            self.value = self.past[self.position]
        else:
            self.position = len(self.past)
            self.value = ""
        self.cursor_position = len(self.value)


class Bubble(Widget):
    """A message on a filled band with rounded ends.

    A terminal cell cannot be round, so the band gets a cap row above and
    below drawn with quarter blocks (▗▄▄▖ and ▝▀▀▘), which reads as a
    rounded rectangle. The text wraps to whatever width the bubble has.
    """

    DEFAULT_CSS = "Bubble { height: auto; margin-top: 1; background: ansi_default; }"

    def __init__(self, text: Text, band: str, classes: str = ""):
        super().__init__(classes=classes)
        self.text = text
        self.band = band

    def set_text(self, text: Text) -> None:
        self.text = text
        self.refresh(layout=True)

    def _wrapped(self, width: int):
        return self.text.wrap(self.app.console, max(4, width - 6))

    def get_content_height(self, container, viewport, width: int) -> int:
        return len(self._wrapped(width)) + 2

    def render(self) -> Text:
        width = max(8, self.size.width)
        out = Text("▗" + "▄" * (width - 2) + "▖\n", style=self.band)
        for line in self._wrapped(width):
            row = Text("   ")
            row.append_text(line)
            row.pad_right(max(0, width - row.cell_len))
            row.stylize(f"on {self.band}")
            out.append_text(row)
            out.append("\n")
        out.append("▝" + "▀" * (width - 2) + "▘", style=self.band)
        return out


class _NoLog:
    def terminal(self):
        from contextlib import nullcontext

        return nullcontext()


class FlowApp(App):
    CSS = CSS
    TITLE = "flowllm"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+c", "stop", "stop", show=False, priority=True),
        Binding("pageup", "page(-1)", show=False),
        Binding("pagedown", "page(1)", show=False),
    ]

    def __init__(self, run_command, start_chat: list[str] | None = None):
        super().__init__()
        self.ansi_color = True
        self.run_command = run_command
        # run() swaps in a StderrLog; without one, outside commands keep stderr as it is.
        self.stderr = _NoLog()
        self.start_chat = start_chat
        self.models: list[shell.Model] = []
        self.mode = "home"
        self.engine = None
        self.model_name = ""
        self.messages: list[dict] = []
        self.chat_options = {"max_new_tokens": TOKENS, "temperature": TEMPERATURE, "top_p": TOP_P}
        self.answering = False
        self.started = time.monotonic()
        self.note: str | Text = ""
        self.engine_line = ""
        self.busy = False
        self.tokens_total = 0
        self.context = None
        self.free_bytes = None

    # -- layout -----------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield VerticalScroll(id="body")
        # A bracket around two rows, as in Younes' sketch: the status line
        # on ╭─, what you type on ╰─.
        with Vertical(id="composer"):
            yield Static(id="bar")
            with Horizontal(id="entry"):
                yield Label("╰─", id="prompt")
                yield History(placeholder=HOME_PLACEHOLDER, id="line")

    def on_mount(self) -> None:
        self._tick()
        self.set_interval(1 / 12, self._tick)
        commands = [*shell.GROUP_COMMANDS, "exit"]
        self.query_one(History).suggester = SuggestFromList(commands, case_sensitive=False)
        if self.start_chat:
            self.open_chat(self.start_chat)
        else:
            self.show_home()
        self.query_one(History).focus()

    def _tick(self) -> None:
        # The letters only; the tagline would crowd the top.
        logo = banner_at(time.monotonic() - self.started).renderables[:LOGO_ROWS]
        self.query_one("#banner", Static).update(Group(*logo))
        if self.busy:
            self.draw_bar()

    def body(self) -> VerticalScroll:
        return self.query_one("#body", VerticalScroll)

    def status(self, text: str | Text = "") -> None:
        """A short note at the end of the status bar: loading, stopped, the last speed."""
        self.note = text
        self.draw_bar()

    def draw_bar(self) -> None:
        """╭─ ⬚ • model • tokens • context ━━━━───── 3 %, or at home ╭─ ⬚ • flowllm • models • free memory."""
        dot = Text(" • ", style=ACCENT_DIM)
        icon = SPINNER[int(time.monotonic() * 10) % len(SPINNER)] if self.busy else "⬚"
        bar = Text("╭─ ", style=f"bold {ACCENT}")
        bar.append(icon, style=ACCENT if self.busy else MUTED)
        bar.append_text(dot)
        if self.mode == "chat":
            bar.append(self.model_name, style=f"bold {INK}")
            bar.append_text(dot)
            bar.append(f"{self.tokens_total:,} tokens", style=INK)
            bar.append_text(dot)
            bar.append_text(self.context_meter())
        else:
            bar.append("flowllm", style=f"bold {INK}")
            bar.append_text(dot)
            bar.append(f"{len(self.models)} models", style=INK)
            if self.free_bytes is not None:
                bar.append_text(dot)
                bar.append(f"{self.free_bytes / 2**30:.1f} GB free", style=GOOD if self.free_bytes >= 10 * 2**30 else WARN)
        if self.note:
            bar.append_text(dot)
            bar.append_text(self.note if isinstance(self.note, Text) else Text(str(self.note), style=MUTED))
        self.query_one("#bar", Static).update(bar)

    def context_meter(self, cells: int = 12) -> Text:
        """How full the context window is: a bar and a percentage."""
        meter = Text("context ", style=MUTED)
        if not self.context:
            meter.append("─" * cells, style=ACCENT_DIM)
            return meter
        share = min(1.0, self.tokens_total / self.context)
        filled = round(share * cells)
        meter.append("━" * filled, style=ACCENT if share < 0.8 else WARN)
        meter.append("─" * (cells - filled), style=ACCENT_DIM)
        meter.append(f" {share:.0%}", style=MUTED)
        return meter

    def refresh_free(self) -> None:
        from .backends.mlx_stream import available_memory

        try:
            self.free_bytes = available_memory(True)
        except Exception:
            self.free_bytes = None

    def say(self, renderable, classes: str = "") -> Static:
        widget = Static(renderable, classes=classes)
        self.body().mount(widget)
        self.body().scroll_end(animate=False)
        return widget

    def clear_body(self) -> None:
        self.body().remove_children()

    def set_prompt(self, placeholder: str) -> None:
        self.query_one(History).placeholder = placeholder

    # -- home -----------------------------------------------------------------
    def show_home(self) -> None:
        self.mode = "home"
        self.models = shell.find_models()
        self.clear_body()
        self.say(shell.menu(self.models, shell.machine_line()))
        self.body().scroll_home(animate=False)
        self.set_prompt(HOME_PLACEHOLDER)
        self.refresh_free()
        self.status("")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        field = self.query_one(History)
        field.remember(line)
        field.value = ""
        if not line:
            return
        if self.mode == "chat":
            self.chat_line(line)
        else:
            self.home_line(line)

    def home_line(self, line: str) -> None:
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            self.say(Text(f"  {exc}", style=WARN))
            return
        word = tokens[0].lower()
        if word == "flowllm":
            tokens = tokens[1:]
            if not tokens:
                return
            word = tokens[0].lower()
        if word in shell.LEAVE:
            self.exit()
            return
        if word in {"help", "?", "menu", "clear"}:
            self.show_home()
            return
        if word == "models":
            self.show_home()
            return
        typed = tokens[1] if len(tokens) > 1 else "<n>"
        tokens = shell.expand(tokens, self.models)
        from .cli import COMMANDS

        if tokens[0] not in COMMANDS:
            guess = shell.suggestion(tokens[0])
            hint = f"  did you mean {guess}?" if guess else "  type help for the commands"
            self.say(Text(f"  {tokens[0]}: not a flowllm command.{hint}", style=WARN))
            return
        if tokens[0] == "chat" and len(tokens) > 1 and tokens[1].startswith("image:"):
            self.say(Text(f'  that model draws pictures: image {typed} "a red fox in the snow"', style=WARN))
            return
        if tokens[0] == "image" and len(tokens) < 3:
            self.say(Text('  image needs a model and words: image 9 "a red fox in the snow"', style=WARN))
            return
        if tokens[0] == "chat":
            self.open_chat(tokens[1:])
            return
        self.outside(tokens)

    def outside(self, tokens: list[str]) -> None:
        """Run a command in the plain terminal, then come back."""
        with self.suspend(), self.stderr.terminal():
            try:
                self.run_command(tokens)
            except KeyboardInterrupt:
                print("\nstopped")
            except SystemExit:
                pass
            try:
                input("\n\033[2mEnter goes back to flowllm\033[0m ")
            except (EOFError, KeyboardInterrupt):
                pass
        self.show_home()

    # -- chat -----------------------------------------------------------------
    def open_chat(self, arguments: list[str]) -> None:
        if not arguments:
            self.say(Text("  chat needs a model: chat 1", style=WARN))
            return
        from .cli import build_parser

        try:
            args = build_parser().parse_args(["chat", *arguments])
        except SystemExit:
            self.say(Text(f"  chat {' '.join(arguments)}: those options are not right", style=WARN))
            return
        self.chat_options = {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature, "top_p": args.top_p}
        self.mode = "chat"
        self.messages = []
        self.clear_body()
        self.model_name = next((m.name for m in self.models if m.ref == args.model), args.model.split("/")[-1])
        self.set_prompt(CHAT_PLACEHOLDER)
        self.engine_line = ""
        self.tokens_total = 0
        self.context = None
        self.busy = True
        self.status(Text("loading", style=ACCENT))
        self.load(args.model, args.draft, args.n_ctx, args.gpu_layers)

    @work(thread=True, exclusive=True, group="engine")
    def load(self, ref: str, draft, n_ctx: int, gpu_layers) -> None:
        from .chat_engines import open_engine

        try:
            engine = open_engine(ref, draft=draft or "auto", n_ctx=n_ctx, n_gpu_layers=gpu_layers)
        except Exception as exc:  # shown in the chat, not raised
            self.busy = False
            self.call_from_thread(self.say, Text(f"  could not load {ref}: {exc}", style=WARN))
            self.call_from_thread(self.status, Text("/bye goes back to the menu", style=MUTED))
            return
        self.engine = engine
        self.engine_line = engine.describe()
        try:
            self.context = engine.context_length()
        except Exception:
            self.context = None
        self.busy = False
        self.call_from_thread(self.status, Text(self.engine_line, style=MUTED))

    def chat_line(self, line: str) -> None:
        command = line.lower()
        if command in {"/exit", "/quit"}:
            self.exit()
            return
        if command == "/bye":
            self.leave_chat()
            return
        if command == "/clear":
            self.messages = []
            self.tokens_total = 0
            self.clear_body()
            self.draw_bar()
            return
        if self.engine is None:
            self.say(Text("  the model is still loading", style=MUTED))
            return
        if self.answering:
            self.say(Text("  still answering; Ctrl+C stops it", style=MUTED))
            return
        self.messages.append({"role": "user", "content": line})
        self.bubble(Text(line, style=f"bold {INK}"), YOU_BAND, "you")
        answer = self.bubble(Text("…", style=MUTED), AI_BAND, "ai")
        self.answer(answer)

    def bubble(self, text: Text, band: str, who: str) -> Bubble:
        widget = Bubble(text, band, classes=who)
        self.body().mount(widget)
        self.body().scroll_end(animate=False)
        return widget

    @work(thread=True, group="answer")
    def answer(self, widget: Bubble) -> None:
        self.answering = True
        self.busy = True
        parts: list[str] = []
        started = time.perf_counter()
        first = None
        try:
            for piece in self.engine.stream(self.messages, **self.chat_options):
                if not self.answering:
                    break
                if first is None:
                    first = time.perf_counter()
                parts.append(piece)
                self.call_from_thread(self._show_answer, widget, Text("".join(parts).strip(), style=INK))
        except Exception as exc:
            self.call_from_thread(self.say, Text(f"  {exc}", style=WARN))
        if not parts:
            self.call_from_thread(self._show_answer, widget, Text("(no answer)", style=MUTED))
        finished = time.perf_counter()
        reply = "".join(parts).strip()
        self.messages.append({"role": "assistant", "content": reply})
        try:
            tokens = self.engine.count_tokens(reply)
            # Everything said so far, both sides: what fills the context window.
            self.tokens_total = sum(self.engine.count_tokens(m["content"]) for m in self.messages)
        except Exception:
            tokens = 0
        if first is not None and tokens > 1 and finished > first:
            rate = (tokens - 1) / (finished - first)
            note = f"{rate:.1f} tok/s · first word after {first - started:.2f} s"
            self.call_from_thread(self.say, Text(note, style=MUTED), "meta")
            self.call_from_thread(self.status, Text(f"{rate:.1f} tok/s", style=MUTED))
        self.answering = False
        self.busy = False
        self.call_from_thread(self.draw_bar)

    def _show_answer(self, widget: Bubble, text: Text) -> None:
        widget.set_text(text)
        self.body().scroll_end(animate=False)

    def leave_chat(self) -> None:
        self.answering = False
        engine, self.engine = self.engine, None
        if engine is not None:
            self.status(Text("closing the model …", style=MUTED))
            self.close_engine(engine)
        self.show_home()

    @work(thread=True, group="engine")
    def close_engine(self, engine) -> None:
        try:
            engine.close()
        except Exception:
            pass

    # -- keys -----------------------------------------------------------------
    def action_stop(self) -> None:
        if self.answering:
            self.answering = False
            self.busy = False
            cancel = getattr(self.engine, "cancel", None)
            if cancel:
                cancel()
            self.status(Text("stopped", style=MUTED))
        else:
            self.status(Text("exit (at home) or /exit (in a chat) leaves flowllm", style=MUTED))

    def action_page(self, direction: int) -> None:
        body = self.body()
        if direction < 0:
            body.scroll_page_up(animate=False)
        else:
            body.scroll_page_down(animate=False)

    def on_unmount(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:
                pass


LOG_PATH = Path.home() / ".cache" / "flowllm" / "app.log"


class StderrLog:
    """Keeps native warnings off the app's screen.

    MLX and other native libraries write warnings straight to file
    descriptor 2 (``mx.metal.device_info is deprecated ...`` on every
    answer), and Textual draws on that same descriptor, so the warning
    lands in the middle of the input line. While the app runs, descriptor 2
    goes to a log file and Textual draws on a copy of the terminal.
    ``terminal()`` gives descriptor 2 back for commands run outside the app.
    """

    def __init__(self, path: Path = LOG_PATH):
        self.path = path
        self._terminal = -1
        self._log = -1

    def __enter__(self) -> StderrLog:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr.flush()
        self._terminal = os.dup(2)
        self._log = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        self._saved = sys.__stderr__
        # Textual's driver writes to sys.__stderr__ when it starts.
        sys.__stderr__ = os.fdopen(os.dup(self._terminal), "w", buffering=1, encoding="utf-8", errors="replace")
        os.dup2(self._log, 2)
        return self

    @contextmanager
    def terminal(self):
        sys.stderr.flush()
        os.dup2(self._terminal, 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(self._log, 2)

    def __exit__(self, *exc) -> None:
        sys.stderr.flush()
        os.dup2(self._terminal, 2)
        sys.__stderr__.close()
        sys.__stderr__ = self._saved
        os.close(self._terminal)
        os.close(self._log)


def run(run_command, start_chat: list[str] | None = None) -> int:
    with StderrLog() as stderr:
        app = FlowApp(run_command, start_chat)
        app.stderr = stderr
        app.run()
    return 0
