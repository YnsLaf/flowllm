"""One loaded model behind the same three calls, whatever runs it.

A prepared directory runs on the torch engine, a GGUF (a file, a Hugging
Face download or an Ollama model) on llama.cpp, an MLX folder on MLX. The
home screen loads and streams on worker threads; MLX ties a model to the
thread that loaded it, so all MLX work goes through one thread of its own.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Iterator, Protocol


class ChatEngine(Protocol):
    def stream(self, messages: list[dict], max_new_tokens: int, temperature: float, top_p: float) -> Iterator[str]: ...

    def count_tokens(self, text: str) -> int: ...

    def describe(self) -> str: ...

    def context_length(self) -> int | None: ...

    def close(self) -> None: ...


class TorchChat:
    """A ``flowllm prepare`` directory on the flowllm engine."""

    def __init__(self, path: str, **engine_kwargs):
        from .engine import FlowLLM

        self.engine = FlowLLM(path, **engine_kwargs)
        self.path = path

    def context_length(self) -> int | None:
        return config_context(self.path)

    def stream(self, messages, max_new_tokens, temperature, top_p):
        ids = self.engine.encode("", messages=messages)
        yield from self.engine.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stream=True
        )

    def count_tokens(self, text: str) -> int:
        tokenizer = self.engine.tokenizer
        return len(tokenizer(text, add_special_tokens=False).input_ids) if tokenizer is not None else 0

    def describe(self) -> str:
        counts = self.engine.plan.counts()
        return f"flowllm engine · {self.engine.device} · {counts.get('vram', 0) + counts.get('ram', 0)} layers in memory, {counts.get('disk', 0)} streamed"

    def close(self) -> None:
        self.engine.close()


class GgufChat:
    """A GGUF on llama.cpp."""

    def __init__(self, path: str, n_ctx: int = 4096, n_gpu_layers: int | None = None, draft="auto", draft_k=None):
        from .backends.llamacpp import LlamaCppSession

        self.session = LlamaCppSession(Path(path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, draft=draft, draft_k=draft_k)

    def context_length(self) -> int | None:
        # The window llama.cpp was opened with, which is what fills up.
        return int(self.session.plan.get("n_ctx") or 0) or None

    def stream(self, messages, max_new_tokens, temperature, top_p):
        yield from self.session.chat(messages, max_new_tokens, temperature, top_p)

    def count_tokens(self, text: str) -> int:
        return self.session.count_tokens(text)

    def describe(self) -> str:
        plan = self.session.plan
        return f"llama.cpp · {'gpu' if plan.get('gpu') else 'cpu'} · {plan.get('resident') or ''}".rstrip(" ·")

    def close(self) -> None:
        self.session.close()


class MlxChat:
    """An MLX folder; every MLX call runs on one worker thread."""

    def __init__(self, path: str, draft="auto"):
        self._jobs: queue.Queue = queue.Queue()
        self._cancelled = False
        self._thread = threading.Thread(target=self._work, name="flowllm-mlx", daemon=True)
        self._thread.start()

        def load():
            from .backends.mlx_stream import MlxSession

            return MlxSession(path, draft=draft)

        self.session = self._call(load)
        self.path = path

    def context_length(self) -> int | None:
        return config_context(self.path)

    def stream(self, messages, max_new_tokens, temperature, top_p):
        pieces: queue.Queue = queue.Queue()
        done = object()
        self._cancelled = False

        def run():
            try:
                for piece in self.session.chat(messages, max_new_tokens, temperature, top_p):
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

    def count_tokens(self, text: str) -> int:
        return self._call(lambda: self.session.count_tokens(text))

    def describe(self) -> str:
        info = self._call(self.session.info)
        # "66 of 128 per layer" -> "66/128": it has to fit in one status line.
        cached = str(info.get("experts_cached") or "").replace(" per layer", "").replace(" of ", "/")
        where = f"experts {cached}" if cached else (
            f"{info['in_memory']} layers in memory, {info['on_disk']} streamed" if info.get("on_disk") else "all in memory"
        )
        tuned = " · tuned" if info.get("tuned") else ""
        return f"MLX · {where}{tuned}"

    def close(self) -> None:
        self._call(self.session.close)
        self._jobs.put(None)

    def _call(self, fn):
        result: queue.Queue = queue.Queue()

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


def config_context(model_dir: str) -> int | None:
    """The context window a Hugging Face or MLX folder's config.json declares."""
    import json

    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for key in ("max_position_embeddings", "max_sequence_length", "n_positions"):
        value = config.get(key) or (config.get("text_config") or {}).get(key)
        if value:
            return int(value)
    return None


def open_engine(ref: str, draft="auto", n_ctx: int = 4096, n_gpu_layers: int | None = None) -> ChatEngine:
    """``mlx:owner/name``, ``ollama:name:tag``, a GGUF path or a prepared folder."""
    from .backends.gguf_files import is_gguf, resolve
    from .cli import _resolve_mlx

    mlx = _resolve_mlx(ref)
    if mlx is not None:
        return MlxChat(str(mlx), draft=draft)
    gguf = resolve(ref) if (ref.startswith("ollama:") or ref.endswith(".gguf")) else None
    if gguf is None and Path(ref).is_file() and is_gguf(ref):
        gguf = Path(ref)
    if gguf is not None:
        return GgufChat(str(gguf), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, draft=draft)
    if Path(ref).expanduser().is_dir():
        return TorchChat(str(Path(ref).expanduser()))
    raise FileNotFoundError(f"{ref}: not a model flowllm knows. `models` lists them; `pull` downloads one.")
