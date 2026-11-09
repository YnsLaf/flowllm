"""Load the next shard on a worker thread while the current one computes."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

import threading


class Prefetcher:
    """Single-slot lookahead.

    ``start`` returns immediately. ``take`` returns that result if the name
    matches, otherwise it loads synchronously. One slot is enough: a decoder
    step only needs the next layer, and a second slot would just fight it
    for the disk.
    """

    def __init__(self, loader: Callable[[str], dict], enabled: bool = True):
        self.loader = loader
        self.enabled = enabled
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="flowllm-prefetch")
            if enabled
            else None
        )
        self._lock = threading.Lock()
        self._future: Future | None = None
        self._name: str | None = None

    def start(self, name: str | None) -> None:
        if not self.enabled or not name or self._executor is None:
            return
        with self._lock:
            if self._name == name and self._future is not None:
                return
            abandoned = self._future
            self._name = name
            self._future = self._executor.submit(self.loader, name)
        if abandoned is not None:
            abandoned.add_done_callback(_swallow)

    def take(self, name: str) -> dict:
        future = None
        with self._lock:
            if self._future is not None and self._name == name:
                future = self._future
                self._future = None
                self._name = None
        if future is not None:
            return future.result()
        return self.loader(name)

    def discard(self) -> None:
        with self._lock:
            future = self._future
            self._future = None
            self._name = None
        if future is not None:
            future.add_done_callback(_swallow)

    def close(self) -> None:
        self.discard()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None


def _swallow(future: Future) -> None:
    try:
        future.result()
    except Exception:
        pass
