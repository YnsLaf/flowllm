"""The terminal app, driven by Textual's pilot with a fake model."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("textual")

from flowllm import shell, tui  # noqa: E402


class FakeEngine:
    def __init__(self):
        self.closed = False

    def stream(self, messages, max_new_tokens, temperature, top_p):
        yield from ("Hallo", " ", "Younes", "!")

    def count_tokens(self, text):
        return len(text.split()) + 1

    def describe(self):
        return "fake engine"

    def close(self):
        self.closed = True


@pytest.fixture
def app(monkeypatch):
    models = [shell.Model("tiny", "flowllm", "/models/tiny", 1024)]
    monkeypatch.setattr(shell, "find_models", lambda: models)
    monkeypatch.setattr(shell, "machine_line", lambda: shell.Text("a Mac"))
    engine = FakeEngine()
    monkeypatch.setattr("flowllm.chat_engines.open_engine", lambda ref, **kw: engine)
    ran = []
    flow = tui.FlowApp(run_command=ran.append)
    flow.fake_engine = engine
    flow.ran = ran
    return flow


def _text(app) -> str:
    import io

    from rich.console import Console

    out = Console(record=True, width=110, file=io.StringIO())
    for widget in app.query("#body > *"):
        out.print(getattr(widget, "text", None) or widget.content)
    return out.export_text()


async def _type(pilot, line: str) -> None:
    await pilot.click("#line")
    for char in line:
        await pilot.press(char if char != " " else "space")
    await pilot.press("enter")
    await pilot.pause(0.2)


def test_home_lists_the_models_and_refuses_unknown_commands(app):
    async def scenario():
        async with app.run_test(size=(110, 40)) as pilot:
            assert "tiny" in _text(app)
            await _type(pilot, "chta 1")
            assert "did you mean chat" in _text(app)

    asyncio.run(scenario())


def test_chat_clears_the_screen_streams_and_bye_goes_home(app):
    async def scenario():
        async with app.run_test(size=(110, 40)) as pilot:
            await _type(pilot, "chat 1")
            await pilot.pause(0.3)
            assert app.mode == "chat" and "commands" not in _text(app)
            assert "write a message" in app.query_one("#line").placeholder
            await _type(pilot, "hi")
            await pilot.pause(0.5)
            assert "Hallo Younes!" in _text(app)
            assert app.messages[-1] == {"role": "assistant", "content": "Hallo Younes!"}
            # Both messages counted (the fake counts words plus one: 2 + 3), and the bar shows it.
            assert app.tokens_total == 5
            assert "5 tokens" in str(app.query_one("#bar").content)
            await _type(pilot, "/bye")
            await pilot.pause(0.3)
            assert app.mode == "home" and "tiny" in _text(app)
            assert app.fake_engine.closed

    asyncio.run(scenario())


def test_exit_in_a_chat_leaves_flowllm(app):
    async def scenario():
        async with app.run_test(size=(110, 40)) as pilot:
            await _type(pilot, "chat 1")
            await pilot.pause(0.3)
            await _type(pilot, "/exit")
            await pilot.pause(0.2)
            assert app.return_code is not None or not app.is_running

    asyncio.run(scenario())


def test_the_prompt_cannot_be_deleted(app):
    async def scenario():
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.click("#line")
            for _ in range(5):
                await pilot.press("backspace")
            assert str(app.query_one("#prompt").render()) == "╰─"

    asyncio.run(scenario())


@pytest.fixture
def image_app(monkeypatch):
    models = [shell.Model("tiny", "flowllm", "/models/tiny", 1024), shell.Model("qwen-image", "image", "image:/models/qi", 2**30)]
    monkeypatch.setattr(shell, "find_models", lambda: models)
    monkeypatch.setattr(shell, "machine_line", lambda: shell.Text("a Mac"))
    ran = []
    flow = tui.FlowApp(run_command=ran.append)
    flow.ran = ran
    flow.outside = lambda tokens: ran.append(tokens)
    return flow


def test_an_image_model_is_listed_and_draws_outside(image_app):
    async def scenario():
        async with image_app.run_test(size=(110, 40)) as pilot:
            assert "qwen-image" in _text(image_app)
            await _type(pilot, "chat 2")
            assert image_app.mode == "home"
            assert "that model draws pictures: image 2" in _text(image_app)
            await _type(pilot, "image 2")
            assert "image needs a model and words" in _text(image_app)
            await _type(pilot, "image 2 a red fox")
            assert image_app.ran == [["image", "image:/models/qi", "a", "red", "fox"]]

    asyncio.run(scenario())


def test_native_stderr_goes_to_the_log_while_the_app_runs(tmp_path):
    import os
    import sys

    log = tmp_path / "app.log"
    before = sys.__stderr__
    with tui.StderrLog(log) as stderr:
        os.write(2, b"mx.metal.device_info is deprecated\n")
        assert sys.__stderr__ is not before  # Textual draws on the copy of the terminal
        with stderr.terminal():
            assert os.path.samestat(os.fstat(2), os.fstat(sys.__stderr__.fileno()))
        os.write(2, b"second warning\n")
    assert log.read_text() == "mx.metal.device_info is deprecated\nsecond warning\n"
    assert sys.__stderr__ is before
    assert not os.path.samestat(os.fstat(2), os.stat(log))
