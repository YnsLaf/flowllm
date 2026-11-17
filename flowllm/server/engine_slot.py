"""One loaded model at a time.

A second chat gets a 409 while the first still holds the slot. The engine
objects are the ones ``chat_engines`` already builds for the terminal app.
Stats are read back from that object after it finishes. This module does
not time the tokens itself: a field the engine does not fill stays null.
"""

from __future__ import annotations

import threading


class EngineSlot:
    def __init__(self):
        self._mu = threading.Lock()
        self._holder: str | None = None
        self._engine = None
        self._ref: str | None = None
        self._backend: str | None = None
        self.cancels: dict[str, threading.Event] = {}

    def start(self, chat_id: str) -> bool:
        with self._mu:
            if self._holder is not None:
                return False
            self._holder = chat_id
            self.cancels[chat_id] = threading.Event()
            return True

    def event(self, chat_id: str) -> threading.Event | None:
        with self._mu:
            return self.cancels.get(chat_id)

    def cancel(self, chat_id: str) -> bool:
        with self._mu:
            event = self.cancels.get(chat_id)
            engine = self._engine
        if event is None:
            return False
        event.set()
        # MLX checks this between pieces. The torch and llama.cpp streams
        # stop at the next piece they yield; closing them from this thread
        # is not safe.
        cancel_fn = getattr(engine, "cancel", None)
        if cancel_fn is not None:
            try:
                cancel_fn()
            except Exception:
                pass
        return True

    def finish(self, chat_id: str) -> None:
        with self._mu:
            if self._holder == chat_id:
                self._holder = None
            self.cancels.pop(chat_id, None)

    def open(self, model: str, backend: str | None):
        choice = backend or "auto"
        if self._engine is not None and self._ref == model and self._backend == choice:
            return self._engine
        self._close()
        self._engine = open_for(model, choice)
        self._ref = model
        self._backend = choice
        return self._engine

    def _close(self) -> None:
        engine = self._engine
        self._engine = None
        self._ref = None
        self._backend = None
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass


def open_for(model: str, backend: str):
    from flowllm.chat_engines import GgufChat, MlxChat, TorchChat, open_engine

    if backend == "auto":
        return open_engine(model)
    if backend == "mlx":
        from flowllm.cli import _resolve_mlx

        path = _resolve_mlx(model)
        if path is None:
            raise FileNotFoundError(f"{model} is not an MLX model")
        return MlxChat(str(path))
    if backend in {"llama.cpp", "llamacpp"}:
        from pathlib import Path

        from flowllm.backends.gguf_files import is_gguf, resolve

        path = resolve(model)
        if path is None and Path(model).expanduser().is_file() and is_gguf(model):
            path = Path(model).expanduser()
        if path is None:
            raise FileNotFoundError(f"{model} is not a GGUF file or an ollama: tag")
        return GgufChat(str(path))
    if backend in {"native", "flowllm"}:
        from pathlib import Path

        directory = Path(model).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(f"{model} is not a prepared model directory")
        return TorchChat(str(directory))
    raise ValueError(f"unknown backend {backend!r}")


def stats_from_engine(engine) -> dict:
    """Whatever the engine recorded. Missing counters stay null."""
    stats = {
        "type": "stats",
        "tok_per_s": None,
        "backend": None,
        "layers_resident": None,
        "layers_streamed": None,
        "prefetch_hit_rate": None,
        "memory_free": _memory_free(),
        "fake": False,
    }
    if engine is None:
        return stats
    if hasattr(engine, "_call") and hasattr(engine, "session"):
        info = engine._call(engine.session.info)
        last = engine._call(lambda: dict(getattr(engine.session, "last", {}) or {}))
        stats["backend"] = info.get("backend") or "mlx"
        stats["tok_per_s"] = last.get("tokens_per_second")
        stats["layers_resident"] = info.get("in_memory")
        stats["layers_streamed"] = info.get("on_disk")
        stats["prefetch_hit_rate"] = info.get("expert_hit_rate")
        return stats
    session = getattr(engine, "session", None)
    if session is not None and hasattr(session, "perf"):
        tok_s, _ttft = session.perf()
        plan = getattr(session, "plan", None) or {}
        resident, streamed = _gguf_layers(plan)
        stats["backend"] = "llama.cpp"
        stats["tok_per_s"] = tok_s
        stats["layers_resident"] = resident
        stats["layers_streamed"] = streamed
        return stats
    inner = getattr(engine, "engine", None)
    if inner is not None and hasattr(inner, "plan"):
        resident, streamed = _torch_layers(inner)
        stats["backend"] = "native"
        stats["layers_resident"] = resident
        stats["layers_streamed"] = streamed
        # FlowLLM.generate(stream=True) does not return the Generation that
        # carries tokens_per_second. Leave the rate null.
        return stats
    return stats


def _torch_layers(engine) -> tuple[int, int]:
    resident = streamed = 0
    manifest = getattr(engine, "manifest", None)
    plan = engine.plan
    shards = getattr(manifest, "shards", None) or []
    for shard in shards:
        if getattr(shard, "kind", None) != "layer":
            continue
        if plan.placement(shard.name) == "disk":
            streamed += 1
        else:
            resident += 1
    return resident, streamed


def _gguf_layers(plan: dict) -> tuple[int | None, int | None]:
    layers = plan.get("n_layers")
    if not isinstance(layers, int) or layers <= 0:
        return None, None
    if plan.get("fits") and not plan.get("stream"):
        return layers, 0
    if plan.get("stream"):
        return 0, layers
    gpu = plan.get("n_gpu_layers")
    if gpu == -1:
        return layers, 0
    if isinstance(gpu, int) and gpu >= 0:
        resident = min(gpu, layers)
        return resident, layers - resident
    return None, None


def _memory_free() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None
