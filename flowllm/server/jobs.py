"""Background jobs: one thread each, cancellable, with a replayable event log.

Download, prepare, self-test, tune, bench and image generation all go
through here. Chat does not: it is its own stream. A job's events are the
SSE the app reads from ``GET /v1/jobs/{id}/events``.
"""

from __future__ import annotations

import os
import signal
import threading
import uuid
from typing import Callable

from .errors import Cancelled
from .sse import KEEPALIVE, frame


class Job:
    def __init__(self, kind: str):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.status = "queued"
        self.events: list[dict] = []
        self.cancel_event = threading.Event()
        self.proc = None
        self._cv = threading.Condition()

    def emit(self, event: dict) -> None:
        with self._cv:
            self.events.append(event)
            self._cv.notify_all()

    def cancel(self) -> None:
        """Ask the worker to stop, and kill its process group if it has one.

        A thread cannot be killed while it is blocked in a socket read.
        Jobs that download or run a model do that work in a child process
        so this signal actually stops it. The hub's ``.incomplete`` file
        is left in place, which is what the next download resumes.
        """
        self.cancel_event.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            _kill_group(proc)
        with self._cv:
            self._cv.notify_all()

    def iter_sse(self):
        """Replay, then follow. Ends on the terminal ``done`` or ``error`` event."""
        index = 0
        while True:
            with self._cv:
                if index >= len(self.events):
                    if self.status not in {"queued", "running"}:
                        return
                    self._cv.wait(timeout=15)
                    if index >= len(self.events):
                        yield KEEPALIVE
                        continue
                event = self.events[index]
                index += 1
            yield frame(event)
            if event.get("type") in {"done", "error"}:
                return


class Jobs:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, kind: str, fn: Callable[[Job], dict | None]) -> Job:
        job = Job(kind)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, fn), name=f"flowllm-job-{job.kind}", daemon=True).start()
        return job

    def _run(self, job: Job, fn: Callable[[Job], dict | None]) -> None:
        with job._cv:
            job.status = "running"
            job._cv.notify_all()
        try:
            if job.cancel_event.is_set():
                raise Cancelled()
            result = fn(job) or {}
            if job.cancel_event.is_set():
                raise Cancelled()
            payload = dict(result)
            payload.pop("type", None)
            job.emit({"type": "result", **payload})
            job.emit({"type": "done"})
            status = "done"
        except Cancelled:
            job.emit({"type": "error", "message": "cancelled"})
            status = "cancelled"
        except Exception as exc:
            job.emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            status = "error"
        with job._cv:
            job.status = status
            job._cv.notify_all()


def _kill_group(proc) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            proc.kill()
        except (OSError, ProcessLookupError):
            pass
