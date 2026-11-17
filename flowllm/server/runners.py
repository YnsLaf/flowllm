"""Run a long job in a child process so cancel can kill it.

The child is ``python -m flowllm.server.worker``. It prints one JSON
object per line. This process forwards those lines as job events and,
on cancel, kills the process group. Partial hub files stay in the cache.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

from .errors import Cancelled
from .jobs import _kill_group

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_EVENTS = {"progress", "log", "result", "error"}


def spawn(job, args: list[str]) -> dict:
    from flowllm.selftest import MemoryWatch

    proc = subprocess.Popen(
        [sys.executable, "-m", "flowllm.server.worker", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    job.proc = proc
    result = None
    error = None
    assert proc.stdout is not None
    with MemoryWatch(stop=lambda: _kill_group(proc)) as watch:
        for line in proc.stdout:
            if job.cancel_event.is_set():
                _kill_group(proc)
                raise Cancelled()
            event = _event_or_log(line)
            if event is None:
                continue
            if event.get("type") == "result":
                result = {key: value for key, value in event.items() if key != "type"}
                continue
            if event.get("type") == "error":
                error = event.get("message") or "worker failed"
                continue
            job.emit(event)
        proc.wait()
    if job.cancel_event.is_set():
        raise Cancelled()
    if watch.breach:
        raise RuntimeError(f"stopped to protect the Mac: {watch.breach}")
    if proc.returncode not in (0, None):
        raise RuntimeError(error or f"worker exited {proc.returncode}")
    return result or {}


def download_args(model_id: str, prepare: bool, quant: str | None) -> list[str]:
    args = ["download", "--id", model_id]
    if prepare:
        args.append("--prepare")
    if quant:
        args.extend(["--quant", quant])
    return args


def prepare_args(source: str, quant: str | None) -> list[str]:
    args = ["prepare", "--source", source]
    if quant:
        args.extend(["--quant", quant])
    return args


def selftest_args(mode: str, size: str | None) -> list[str]:
    args = ["selftest", "--mode", mode]
    if mode == "big" and size:
        args.extend(["--size", size])
    return args


def tune_args(model: str) -> list[str]:
    return ["tune", "--model", model]


def bench_args(model: str, tokens: int | None) -> list[str]:
    args = ["bench", "--model", model]
    if tokens is not None:
        args.extend(["--tokens", str(tokens)])
    return args


def image_args(prompt: str, steps: int, width: int, height: int, model: str | None) -> list[str]:
    args = ["image", "--prompt", prompt, "--steps", str(steps), "--width", str(width), "--height", str(height)]
    if model:
        args.extend(["--model", model])
    return args


def _event_or_log(line: str) -> dict | None:
    text = _ANSI.sub("", line).strip()
    if not text:
        return None
    if text.startswith("{") and text.endswith("}"):
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            event = None
        if isinstance(event, dict) and event.get("type") in _EVENTS:
            return event
    return {"type": "log", "line": text}
