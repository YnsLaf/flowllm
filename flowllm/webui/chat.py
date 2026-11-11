"""One loaded model for the chat tab, on either engine.

A prepared directory runs on the torch engine. A GGUF file (a ``.gguf``, a
Hugging Face GGUF, or an Ollama blob) runs on llama.cpp. Both are wrapped
in the same three calls, so the server does not care which one it has.
"""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Iterator, Protocol


class ChatEngine(Protocol):
    def stream(self, messages: list[dict], max_new_tokens: int, temperature: float, top_p: float) -> Iterator[str]: ...

    def info(self) -> dict: ...

    def count_tokens(self, text: str) -> int: ...

    def close(self) -> None: ...


class TorchChat:
    """A ``flowllm prepare`` directory on the safetensors engine."""

    def __init__(self, path: str, on_step=None, settings=None):
        from ..engine import FlowLLM

        kwargs = settings.engine_kwargs() if settings is not None else {}
        self.engine = FlowLLM(path, on_step=on_step, **kwargs)

    def stream(self, messages, max_new_tokens, temperature, top_p):
        ids = self.engine.encode("", messages=messages)
        yield from self.engine.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
        )

    def info(self) -> dict:
        counts = self.engine.plan.counts()
        return {
            "backend": "flowllm",
            "device": str(self.engine.device),
            "dtype": str(self.engine.dtype).replace("torch.", ""),
            "in_memory": counts.get("vram", 0) + counts.get("ram", 0),
            "on_disk": counts.get("disk", 0),
        }

    def count_tokens(self, text: str) -> int:
        tokenizer = self.engine.tokenizer
        return len(tokenizer(text, add_special_tokens=False).input_ids) if tokenizer is not None else 0

    def close(self) -> None:
        self.engine.close()


class GgufChat:
    """A GGUF file on llama.cpp's Metal or CUDA kernels."""

    def __init__(self, path: str, on_step=None, settings=None):
        from ..backends.llamacpp import LlamaCppSession
        from .settings import parse_size

        if on_step:
            on_step(0, 1, "mapping the GGUF")
        n_gpu = None
        if settings is not None and str(settings.gpu_layers).strip() not in ("", "auto"):
            n_gpu = int(settings.gpu_layers)
        self.session = LlamaCppSession(
            Path(path),
            n_ctx=settings.context_length if settings is not None else 4096,
            max_ram=parse_size(settings.max_ram) if settings is not None else None,
            n_gpu_layers=n_gpu,
            draft=settings.draft if settings is not None else "auto",
            draft_k=settings.draft_k if settings is not None else None,
        )

    def stream(self, messages, max_new_tokens, temperature, top_p):
        yield from self.session.chat(messages, max_new_tokens, temperature, top_p)

    def info(self) -> dict:
        plan = self.session.plan
        layers = plan.get("n_layers") or 0
        on_gpu = layers if plan["n_gpu_layers"] < 0 else min(layers, plan["n_gpu_layers"])
        tok_s, _ttft = self.session.perf()
        return {
            "backend": "llama.cpp",
            "device": "gpu" if plan.get("gpu") else "cpu",
            "dtype": "gguf",
            "in_memory": on_gpu,
            "on_disk": max(0, layers - on_gpu),
            "plan": plan.get("resident"),
            "draft": Path(plan["draft"]).name if plan.get("draft") else None,
            "engine_tokens_per_second": tok_s,
        }

    def count_tokens(self, text: str) -> int:
        return self.session.count_tokens(text)

    def close(self) -> None:
        self.session.close()


class MlxChat:
    """An MLX model folder on Apple's GPU, streamed from the SSD when it does not fit.

    MLX ties a model to the thread that loaded it, and the page loads on one
    thread and answers on others. One worker thread does all MLX work; the
    other threads only hand it requests and read its answers.
    """

    def __init__(self, path: str, on_step=None, settings=None):
        import queue

        self._jobs: "queue.Queue" = queue.Queue()
        self._cancelled = False
        self._thread = threading.Thread(target=self._work, name="flowllm-mlx", daemon=True)
        self._thread.start()
        if on_step:
            on_step(0, 1, "loading the resident layers")
        draft = settings.draft if settings is not None else "auto"
        self.session = self._call(lambda: _open_mlx(path, draft))

    def stream(self, messages, max_new_tokens, temperature, top_p):
        import queue

        pieces: "queue.Queue" = queue.Queue()
        done = object()

        self._cancelled = False

        def run():
            try:
                for piece in self.session.chat(messages, max_new_tokens, temperature, top_p):
                    # The worker would otherwise finish the whole answer
                    # after the page stopped listening.
                    if self._cancelled:
                        break
                    pieces.put(piece)
            except BaseException as exc:  # handed to the caller's thread
                pieces.put(exc)
            pieces.put(done)

        self._jobs.put(run)
        while True:
            item = pieces.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def cancel(self) -> None:
        self._cancelled = True

    def info(self) -> dict:
        return self.session.info()

    def count_tokens(self, text: str) -> int:
        return self.session.count_tokens(text)

    def close(self) -> None:
        self._call(self.session.close)
        self._jobs.put(None)

    def _call(self, fn):
        import queue

        result: "queue.Queue" = queue.Queue()

        def run():
            try:
                result.put((True, fn()))
            except BaseException as exc:
                result.put((False, exc))

        self._jobs.put(run)
        ok, value = result.get()
        if not ok:
            raise value
        return value

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            job()


def _open_mlx(path: str, draft):
    from ..backends.mlx_stream import MlxSession

    return MlxSession(path, draft=draft)


def open_engine(path: str, on_step=None, settings=None) -> ChatEngine:
    from ..backends.gguf_files import is_gguf
    from ..backends.mlx_stream import is_mlx_model

    if Path(path).is_dir() and is_mlx_model(path):
        return MlxChat(path, on_step=on_step, settings=settings)
    if Path(path).is_file() and is_gguf(path):
        return GgufChat(path, on_step=on_step, settings=settings)
    return TorchChat(path, on_step=on_step, settings=settings)


class ChatSession:
    """Holds at most one engine. Loading runs on a thread; replies stream."""

    def __init__(self, factory=None):
        # ``factory(path, on_step=..., settings=...)`` returns a ChatEngine. Tests pass a fake.
        self._factory = factory or open_engine
        self._lock = threading.Lock()
        self._generating = threading.Lock()
        self._cancel = threading.Event()
        self.engine: ChatEngine | None = None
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
            info.update(engine.info())
        return info

    def load(self, path: str, settings) -> None:
        with self._lock:
            if self.state == "loading":
                raise RuntimeError("a model is already loading")
            self._release()
            self.model_path = path
            self.state = "loading"
            self.error = ""
            self.progress = "starting"
            self.last_stats = {}
        threading.Thread(target=self._load, args=(path, settings), daemon=True, name="flowllm-chat-load").start()

    def _load(self, path: str, settings) -> None:
        def on_step(index, total, name):
            self.progress = f"{index}/{total} {name}"

        try:
            engine = self._factory(path, on_step=on_step, settings=settings)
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
        self._cancel.clear()
        try:
            started = time.perf_counter()
            first = None
            parts: list[str] = []
            for piece in engine.stream(messages, max_new_tokens, temperature, top_p):
                if self._cancel.is_set():
                    break
                if first is None:
                    first = time.perf_counter()
                parts.append(piece)
                yield piece
            finished = time.perf_counter()
            self.last_stats = _stats(engine, "".join(parts), started, first, finished)
        finally:
            self._generating.release()


    def stop(self) -> bool:
        """End the answer in progress after its current token."""
        if not self._generating.locked():
            return False
        self._cancel.set()
        cancel = getattr(self.engine, "cancel", None)
        if cancel is not None:
            cancel()
        return True


def _stats(engine: ChatEngine, text: str, started: float, first: float | None, finished: float) -> dict:
    tokens = engine.count_tokens(text) if text else 0
    decode = finished - (first or started)
    measured = engine.info().get("engine_tokens_per_second")
    return {
        "tokens": tokens,
        "seconds": round(finished - started, 3),
        "ttft_seconds": round((first or finished) - started, 3),
        # llama.cpp reports its own decode rate. The torch engine's streamed
        # text is re-tokenized, so that rate is close to, not exactly, its own.
        "tokens_per_second": round(measured, 2) if measured else (
            round((tokens - 1) / decode, 2) if tokens > 1 and decode > 0 else None
        ),
        "exact": bool(measured),
    }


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
