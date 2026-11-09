"""Accumulate read / copy / dequant / matmul time for one generate call."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager

import torch

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("flowllm_profile", default=None)


def sync_device(device) -> None:
    """Wait until queued GPU work has finished. CPU is a no-op.

    Without this, a timer stops when the kernel is enqueued. The next
    ``.to(device)`` then pays for the kernel and the copy gets the blame.
    """
    if device is None:
        return
    kind = device.type if hasattr(device, "type") else ""
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif kind == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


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
