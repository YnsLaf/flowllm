"""flowllm's look in Apple's Terminal: when it applies, and what the profile contains."""

from __future__ import annotations

import io
import plistlib

from flowllm import terminal_theme


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_only_apples_terminal_on_a_tty_and_not_when_turned_off(monkeypatch):
    monkeypatch.setattr(terminal_theme.sys, "platform", "darwin")
    terminal = {"TERM_PROGRAM": "Apple_Terminal"}
    assert terminal_theme.wanted(terminal, _Tty())
    assert not terminal_theme.wanted({"TERM_PROGRAM": "iTerm.app"}, _Tty())
    assert not terminal_theme.wanted(terminal, io.StringIO())
    assert not terminal_theme.wanted({**terminal, "FLOWLLM_NO_THEME": "1"}, _Tty())
    monkeypatch.setattr(terminal_theme.sys, "platform", "linux")
    assert not terminal_theme.wanted(terminal, _Tty())


def test_the_profile_is_frosted_and_leaves_font_and_size_alone():
    profile = plistlib.loads(terminal_theme.profile_document())
    assert profile["name"] == "flowllm" and profile["type"] == "Window Settings"
    assert profile["BackgroundBlur"] == terminal_theme.BLUR
    background = plistlib.loads(profile["BackgroundColor"])["$objects"][1]["NSRGB"]
    # Four components: the last is the opacity.
    assert background.rstrip(b"\x00").split()[-1] == b"0.78"
    for key in ("Font", "columnCount", "rowCount"):
        assert key not in profile
    # Only flowllm's own title: no folder, process or window size from Terminal.
    assert profile["ShowDimensionsInTitle"] is False
    assert profile["ShowActiveProcessInTitle"] is False
    assert profile["ShowComponentsWhenTabHasCustomTitle"] is False


def test_nothing_happens_where_it_does_not_apply(monkeypatch):
    calls = []
    monkeypatch.setattr(terminal_theme, "_osascript", lambda script, timeout=5.0: calls.append(script))
    with terminal_theme.TerminalTheme(env={"TERM_PROGRAM": "vscode"}, stream=_Tty()):
        pass
    assert calls == []
