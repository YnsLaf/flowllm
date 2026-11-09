"""Accumulate read / copy / dequant / matmul time for one generate call."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("flowllm_profile", default=None)


def add_time(kind: str, seconds: float) -> None:
    box = _current.get()
    if box is None:
        return
    box[kind] = box.get(kind, 0.0) + float(seconds)


@contextmanager
def use_profile(box: dict):
    token = _current.set(box)
    try:
        yield box
    finally:
        _current.reset(token)
