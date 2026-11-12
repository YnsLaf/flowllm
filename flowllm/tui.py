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

import shlex
import time

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.suggester import SuggestFromList
from textual.widgets import Input, Label, Static

from . import shell
from .ui import ACCENT, ACCENT_DIM, INK, MUTED, WARN, banner_at

CSS = f"""
Screen {{ background: ansi_default; layout: vertical; }}
#banner {{ height: 9; padding: 1 2 0 2; background: ansi_default; }}
#body {{ height: 1fr; padding: 1 2 0 2; background: ansi_default; scrollbar-size-vertical: 1;
         scrollbar-color: {ACCENT_DIM}; scrollbar-background: ansi_default; }}
#body > Static {{ background: ansi_default; }}
#body > .turn {{ margin-top: 1; }}
#status {{ height: 1; padding: 0 2; color: {MUTED}; background: ansi_default; }}
#entry {{ height: 3; margin: 0 2; padding: 0 1; background: ansi_default; border: round {ACCENT_DIM}; }}
#entry:focus-within {{ border: round {ACCENT}; }}
#prompt {{ width: auto; height: 1; padding: 0 1 0 0; color: {ACCENT}; text-style: bold; background: ansi_default; }}
Input {{ width: 1fr; height: 1; padding: 0; border: none; background: ansi_default; color: {INK}; }}
Input:focus {{ border: none; }}
Input > .input--placeholder {{ color: {ACCENT_DIM}; }}
Input > .input--suggestion {{ color: {ACCENT_DIM}; }}
#hints {{ height: 1; padding: 0 3; color: {ACCENT_DIM}; background: ansi_default; }}
"""

HOME_HINTS = "chat 1  ·  tune 1  ·  models  ·  help  ·  exit"
CHAT_HINTS = "/bye menu  ·  /exit quit  ·  /clear  ·  Ctrl+C stops an answer  ·  Page Up / Down scroll"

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
        self.start_chat = start_chat
        self.models: list[shell.Model] = []
        self.mode = "home"
        self.engine = None
        self.model_name = ""
        self.messages: list[dict] = []
        self.chat_options = {"max_new_tokens": TOKENS, "temperature": TEMPERATURE, "top_p": TOP_P}
        self.answering = False
        self.started = time.monotonic()

    # -- layout -----------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static(id="banner")
        yield VerticalScroll(id="body")
        yield Static(id="status")
        with Horizontal(id="entry"):
            yield Label("flowllm ›", id="prompt")
            yield History(placeholder="type a command", id="line")
        yield Static(HOME_HINTS, id="hints")

    def on_mount(self) -> None:
        self.query_one("#banner", Static).update(banner_at(0.0))
        self.set_interval(1 / 12, self._tick)
        commands = [*shell.GROUP_COMMANDS, "exit"]
        self.query_one(History).suggester = SuggestFromList(commands, case_sensitive=False)
        if self.start_chat:
            self.open_chat(self.start_chat)
        else:
            self.show_home()
        self.query_one(History).focus()

    def _tick(self) -> None:
        self.query_one("#banner", Static).update(banner_at(time.monotonic() - self.started))

    def body(self) -> VerticalScroll:
        return self.query_one("#body", VerticalScroll)

    def status(self, text: str | Text = "") -> None:
        self.query_one("#status", Static).update(text)

    def say(self, renderable, classes: str = "") -> Static:
        widget = Static(renderable, classes=classes)
        self.body().mount(widget)
        self.body().scroll_end(animate=False)
        return widget

    def clear_body(self) -> None:
        self.body().remove_children()

    def set_prompt(self, text: str, placeholder: str, hints: str) -> None:
        self.query_one("#prompt", Label).update(text)
        self.query_one(History).placeholder = placeholder
        self.query_one("#hints", Static).update(hints)

    # -- home -----------------------------------------------------------------
    def show_home(self) -> None:
        self.mode = "home"
        self.models = shell.find_models()
        self.clear_body()
        self.say(shell.menu(self.models, shell.machine_line()))
        self.body().scroll_home(animate=False)
        self.set_prompt("flowllm ›", "type a command", HOME_HINTS)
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
        tokens = shell.expand(tokens, self.models)
        from .cli import COMMANDS

        if tokens[0] not in COMMANDS:
            guess = shell.suggestion(tokens[0])
            hint = f"  did you mean {guess}?" if guess else "  type help for the commands"
            self.say(Text(f"  {tokens[0]}: not a flowllm command.{hint}", style=WARN))
            return
        if tokens[0] == "chat":
            self.open_chat(tokens[1:])
            return
        self.outside(tokens)

    def outside(self, tokens: list[str]) -> None:
        """Run a command in the plain terminal, then come back."""
        with self.suspend():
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
        self.set_prompt("you ›", "write a message", CHAT_HINTS)
        self.status(Text(f"loading {self.model_name} …", style=ACCENT))
        self.load(args.model, args.draft, args.n_ctx, args.gpu_layers)

    @work(thread=True, exclusive=True, group="engine")
    def load(self, ref: str, draft, n_ctx: int, gpu_layers) -> None:
        from .chat_engines import open_engine

        try:
            engine = open_engine(ref, draft=draft or "auto", n_ctx=n_ctx, n_gpu_layers=gpu_layers)
        except Exception as exc:  # shown in the chat, not raised
            self.call_from_thread(self.say, Text(f"  could not load {ref}: {exc}", style=WARN))
            self.call_from_thread(self.status, Text("/bye goes back to the menu", style=MUTED))
            return
        self.engine = engine
        description = engine.describe()
        self.call_from_thread(self.status, Text(f"{self.model_name} · {description}", style=MUTED))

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
            self.clear_body()
            return
        if self.engine is None:
            self.say(Text("  the model is still loading", style=MUTED))
            return
        if self.answering:
            self.say(Text("  still answering; Ctrl+C stops it", style=MUTED))
            return
        self.messages.append({"role": "user", "content": line})
        you = Text("you  ", style=f"bold {ACCENT}")
        you.append(line, style=INK)
        # Each question starts a new block, a line below the last answer.
        self.say(you, classes="turn" if len(self.messages) > 1 else "")
        answer = self.say(Text("flowllm  ", style=f"bold {ACCENT}"))
        self.answer(answer)

    @work(thread=True, group="answer")
    def answer(self, widget: Static) -> None:
        self.answering = True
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
                text = Text("flowllm  ", style=f"bold {ACCENT}")
                text.append("".join(parts), style=INK)
                self.call_from_thread(self._show_answer, widget, text)
        except Exception as exc:
            self.call_from_thread(self.say, Text(f"  {exc}", style=WARN))
        finished = time.perf_counter()
        reply = "".join(parts).strip()
        self.messages.append({"role": "assistant", "content": reply})
        try:
            tokens = self.engine.count_tokens(reply)
        except Exception:
            tokens = 0
        if first is not None and tokens > 1 and finished > first:
            rate = (tokens - 1) / (finished - first)
            note = f"{rate:.1f} tok/s · first word after {first - started:.2f} s"
            self.call_from_thread(self.say, Text(note, style=MUTED))
        self.answering = False

    def _show_answer(self, widget: Static, text: Text) -> None:
        widget.update(text)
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


def run(run_command, start_chat: list[str] | None = None) -> int:
    FlowApp(run_command, start_chat).run()
    return 0
