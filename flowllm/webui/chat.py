"""One loaded model for the chat tab."""

from __future__ import annotations

import gc
import threading
import time
from typing import Iterator


class ChatSession:
    """Holds at most one engine. Loading runs on a thread; replies stream."""

    def __init__(self, factory=None):
        # ``factory(path, **kwargs)`` builds the engine. Tests pass a fake.
        self._factory = factory
        self._lock = threading.Lock()
        self._generating = threading.Lock()
        self.engine = None
        self.model_path: str | None = None
        self.state = "empty"  # empty | loading | ready | error
        self.error = ""
        self.progress = ""
        self.last_stats: dict = {}

    def status(self) -> dict:
        info = {
            "state": self.state,
            "model": self.model_path,
            "error": self.error,
            "progress": self.progress,
            "last": self.last_stats,
        }
        engine = self.engine
        if engine is not None and self.state == "ready":
            counts = engine.plan.counts()
            info["placement"] = counts
            info["device"] = str(engine.device)
            info["dtype"] = str(engine.dtype).replace("torch.", "")
        return info

    def load(self, path: str, options: dict) -> None:
        with self._lock:
            if self.state == "loading":
                raise RuntimeError("a model is already loading")
            self._release()
            self.model_path = path
            self.state = "loading"
            self.error = ""
            self.progress = "starting"
        threading.Thread(target=self._load, args=(path, options), daemon=True, name="flowllm-chat-load").start()

    def _load(self, path: str, options: dict) -> None:
        def on_step(index, total, name):
            self.progress = f"{index}/{total} {name}"

        try:
            factory = self._factory or _default_factory
            engine = factory(path, on_step=on_step, **options)
        except Exception as exc:  # shown on the page, not raised into the server
            with self._lock:
                if self.model_path == path:
                    self.state = "error"
                    self.error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            if self.model_path != path:
                engine.close()
                return
            self.engine = engine
            self.state = "ready"
            self.progress = ""

    def unload(self) -> None:
        with self._lock:
            self._release()
            self.model_path = None
            self.state = "empty"
            self.error = ""

    def _release(self) -> None:
        engine = self.engine
        self.engine = None
        if engine is None:
            return
        engine.close()
        del engine
        gc.collect()
        _empty_device_cache()

    def reply(self, messages: list[dict], max_new_tokens: int, temperature: float, top_p: float) -> Iterator[str]:
        engine = self.engine
        if engine is None or self.state != "ready":
            raise RuntimeError("load a model first")
        if not self._generating.acquire(blocking=False):
            raise RuntimeError("still answering the previous message")
        try:
            ids = engine.encode("", messages=messages)
            started = time.perf_counter()
            first = None
            parts: list[str] = []
            for piece in engine.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
            ):
                if first is None:
                    first = time.perf_counter()
                parts.append(piece)
                yield piece
            finished = time.perf_counter()
            self.last_stats = _stats(engine, "".join(parts), started, first, finished)
        finally:
            self._generating.release()


def _stats(engine, text: str, started: float, first: float | None, finished: float) -> dict:
    tokens = 0
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is not None and text:
        tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
    decode = finished - (first or started)
    return {
        "tokens": tokens,
        "seconds": round(finished - started, 3),
        "ttft_seconds": round((first or finished) - started, 3),
        # Streamed text is re-tokenized, so this is close to, not exactly, the
        # engine's own count. The benchmark tab has the measured numbers.
        "tokens_per_second": round((tokens - 1) / decode, 2) if tokens > 1 and decode > 0 else None,
    }


def _default_factory(path: str, **kwargs):
    from ..engine import FlowLLM

    return FlowLLM(path, **kwargs)


def _empty_device_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "empty_cache") and torch.backends.mps.is_available():
        mps.empty_cache()
