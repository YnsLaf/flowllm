"""Run one ``flowllm`` command at a time and keep its output for the page."""

from __future__ import annotations

import itertools
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_LINES = 3000


class Busy(RuntimeError):
    """Another job is still running."""


@dataclass
class Job:
    id: int
    kind: str
    title: str
    command: list[str]
    started: float = field(default_factory=time.time)
    finished: float | None = None
    returncode: int | None = None
    lines: deque = field(default_factory=lambda: deque(maxlen=_LINES))
    process: subprocess.Popen | None = None

    @property
    def running(self) -> bool:
        return self.finished is None

    def to_json(self, tail: int = 400) -> dict:
        lines = list(self.lines)[-tail:]
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "running": self.running,
            "returncode": self.returncode,
            "started": self.started,
            "finished": self.finished,
            "log": lines,
        }


class JobRunner:
    """One job at a time: two benchmarks at once would measure each other."""

    def __init__(self, python: str | None = None):
        self.python = python or sys.executable
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self.jobs: dict[int, Job] = {}
        self.current: Job | None = None

    def busy(self) -> bool:
        job = self.current
        return job is not None and job.running

    def start(self, kind: str, title: str, args: list[str], env: dict | None = None) -> Job:
        with self._lock:
            if self.busy():
                raise Busy(f"{self.current.title} is still running")
            command = [self.python, "-m", "flowllm", *args]
            job = Job(next(self._ids), kind, title, command)
            job.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=_child_env(env),
            )
            self.jobs[job.id] = job
            self.current = job
        threading.Thread(target=_pump, args=(job,), daemon=True, name=f"flowllm-job-{job.id}").start()
        return job

    def stop(self) -> bool:
        job = self.current
        if job is None or not job.running or job.process is None:
            return False
        job.process.terminate()
        return True

    def get(self, job_id: int) -> Job | None:
        return self.jobs.get(job_id)


def _child_env(extra: dict | None) -> dict:
    env = os.environ.copy()
    # No animation and no colors: the page shows plain lines.
    env["FLOWLLM_NO_BANNER"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env.setdefault("COLUMNS", "110")
    env["PYTHONUNBUFFERED"] = "1"
    env.update({key: value for key, value in (extra or {}).items() if value})
    return env


def _pump(job: Job) -> None:
    """Split on newlines and carriage returns, so progress bars become lines."""
    process = job.process
    assert process is not None and process.stdout is not None
    pending = b""
    while True:
        chunk = process.stdout.read1(4096) if hasattr(process.stdout, "read1") else process.stdout.read(4096)
        if not chunk:
            break
        pending += chunk
        parts = re.split(rb"\r\n|\n|\r", pending)
        pending = parts.pop()
        for raw in parts:
            _add(job, raw)
    if pending:
        _add(job, pending)
    job.returncode = process.wait()
    job.finished = time.time()


def _add(job: Job, raw: bytes) -> None:
    line = _ANSI.sub("", raw.decode("utf-8", errors="replace")).rstrip()
    if not line.strip():
        return
    # A redrawn progress bar would otherwise fill the log with copies.
    if job.lines and _same_bar(job.lines[-1], line):
        job.lines[-1] = line
        return
    job.lines.append(line)


def _same_bar(previous: str, line: str) -> bool:
    """Two redraws of the same rich progress bar share a label and a bar."""
    if "━" not in previous or "━" not in line:
        return False
    return previous.split()[:1] == line.split()[:1]
