"""Exit when the macOS app (the parent) goes away.

The app launches ``flowllm serve`` with a pipe on stdin and stays alive.
Two signals mean it is gone: stdin reaches EOF, or this process is reparented.
A terminal session is left alone, so a person running the command by hand
is not kicked off by their own keystrokes.
"""

from __future__ import annotations

import os
import select
import sys
import threading
import time


def should_exit(parent_pid: int, current_ppid: int, stdin_closed: bool) -> bool:
    return stdin_closed or current_ppid != parent_pid


def watch(parent_pid: int | None = None, interval: float = 0.5) -> threading.Thread:
    """Daemon thread. Calls ``os._exit(0)`` once the parent is gone."""
    parent_pid = os.getppid() if parent_pid is None else parent_pid
    read_stdin = _piped_stdin()

    def loop() -> None:
        while True:
            closed = _stdin_closed() if read_stdin else False
            if should_exit(parent_pid, os.getppid(), closed):
                os._exit(0)
            if not read_stdin:
                time.sleep(interval)

    thread = threading.Thread(target=loop, name="flowllm-parent", daemon=True)
    thread.start()
    return thread


def _piped_stdin() -> bool:
    try:
        return not sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _stdin_closed() -> bool:
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0.5)
    except (OSError, ValueError, TypeError):
        return False
    if not readable:
        return False
    try:
        chunk = os.read(sys.stdin.fileno(), 1)
    except OSError:
        return True
    return chunk == b""
