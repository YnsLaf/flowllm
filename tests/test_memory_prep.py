"""Making room before a test, and the terminal title with CPU and memory."""

from __future__ import annotations

import io
from types import SimpleNamespace

from rich.console import Console

from flowllm import memory_prep, title


def _console():
    return Console(file=io.StringIO(), width=120)


def test_helper_processes_count_under_their_app():
    assert memory_prep.app_name("/Applications/Google Chrome.app/Contents/Frameworks/x/Google Chrome Helper", "Helper") == "Google Chrome"
    assert memory_prep.app_name("/usr/local/bin/ollama", "ollama") == "ollama"
    processes = [
        {"pid": 10, "name": "Google Chrome", "exe": "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "memory_info": SimpleNamespace(rss=2 * 2**30)},
        {"pid": 11, "name": "Helper", "exe": "/Applications/Google Chrome.app/Contents/Frameworks/Helper", "memory_info": SimpleNamespace(rss=1 * 2**30)},
        {"pid": 12, "name": "ollama", "exe": "/usr/local/bin/ollama", "memory_info": SimpleNamespace(rss=2**29)},
    ]
    assert memory_prep.top_apps(2, processes) == [("Google Chrome", 3 * 2**30), ("ollama", 2**29)]


def test_ollama_models_are_unloaded_and_enough_memory_starts_at_once(monkeypatch):
    stopped = []
    monkeypatch.setattr(memory_prep, "ollama_loaded", lambda: ["qwen2.5:7b"])
    monkeypatch.setattr(memory_prep, "unload_ollama", lambda names: stopped.extend(names) or list(names))
    monkeypatch.setattr(memory_prep.time, "sleep", lambda _s: None)
    out = _console()
    free = memory_prep.prepare_memory(out, target_bytes=8 * 2**30, available=lambda: 11 * 2**30)
    assert stopped == ["qwen2.5:7b"] and free == 11 * 2**30
    assert "unloaded from Ollama: qwen2.5:7b" in out.file.getvalue()


def test_without_a_keyboard_it_lists_the_big_apps_and_does_not_wait(monkeypatch):
    monkeypatch.setattr(memory_prep, "ollama_loaded", lambda: [])
    monkeypatch.setattr(memory_prep, "top_apps", lambda limit=5: [("Google Chrome", 3 * 2**30)])
    out = _console()
    free = memory_prep.prepare_memory(out, target_bytes=10 * 2**30, available=lambda: 6 * 2**30, interactive=False)
    text = out.file.getvalue()
    assert free == 6 * 2**30
    assert "Google Chrome" in text and "not waiting" in text


def test_the_title_shows_cpu_memory_swap_and_pressure():
    line = title.status_title(42.4, int(9.1 * 2**30), 16 * 2**30, int(0.3 * 2**30), 1)
    assert line == "flowllm · CPU 42% · RAM 9.1/16 GB · swap 0.3 GB · pressure normal"
    assert "pressure" not in title.status_title(5, 2**30, 16 * 2**30, 0, None)


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def test_the_title_is_written_while_running_and_restored_after():
    stream = _Terminal()
    with title.TitleStatus(stream=stream, interval=0.01, sample=lambda: "flowllm · CPU 1%"):
        pass
    written = stream.getvalue()
    assert written.startswith("\x1b[22;0t")
    assert "\x1b]0;flowllm · CPU 1%\x07" in written
    assert written.endswith("\x1b]0;\x07\x1b[23;0t")


def test_no_title_outside_a_terminal(monkeypatch):
    stream = io.StringIO()
    with title.TitleStatus(stream=stream, interval=0.01, sample=lambda: "x"):
        pass
    assert stream.getvalue() == ""
    monkeypatch.setenv("FLOWLLM_NO_TITLE", "1")
    assert not title.TitleStatus(stream=_Terminal()).enabled
