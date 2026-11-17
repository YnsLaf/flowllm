"""SSE for one chat turn.

The fake engine yields one character at a time of ``fake: `` plus the last
user message, capped by ``max_tokens``. Its stats carry ``fake: true`` and
a null ``tok_per_s``. A real turn uses ``EngineSlot`` and only reports
rates the engine recorded.
"""

from __future__ import annotations

import uuid
from typing import Iterator

from .engine_slot import stats_from_engine
from .errors import Cancelled


def fake_text(messages: list[dict]) -> str:
    content = ""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = str(message.get("content") or "")
    return "fake: " + content


def iter_fake(messages: list[dict], max_tokens: int, chat_id: str, cancel, gate) -> Iterator[dict]:
    pieces = list(fake_text(messages))[: max(0, max_tokens)]
    yield _phase(chat_id, "loading", 0.0, fake=True)
    yield _phase(chat_id, "loading", 1.0, fake=True)
    yield _phase(chat_id, "prefill", 1.0, fake=True)
    total = len(pieces)
    for index, piece in enumerate(pieces, start=1):
        gate.wait()
        if cancel.is_set():
            yield {"type": "error", "message": "cancelled", "chat_id": chat_id, "fake": True}
            return
        yield {"type": "token", "text": piece, "chat_id": chat_id, "fake": True}
        yield _phase(chat_id, "decode", (index / total) if total else 1.0, fake=True)
    yield {
        "type": "stats",
        "tok_per_s": None,
        "backend": "fake",
        "layers_resident": 0,
        "layers_streamed": 0,
        "prefetch_hit_rate": None,
        "memory_free": _memory_free(),
        "fake": True,
        "chat_id": chat_id,
    }
    yield {"type": "done", "chat_id": chat_id, "fake": True}


def iter_real(slot, model: str, messages, max_tokens: int, temperature: float, top_p: float, backend, chat_id: str, cancel, gate) -> Iterator[dict]:
    yield _phase(chat_id, "loading", 0.0)
    try:
        engine = slot.open(model, backend)
    except Exception as exc:
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}", "chat_id": chat_id}
        return
    yield _phase(chat_id, "loading", 1.0)
    # The chat iterators do not report a prefill fraction.
    yield _phase(chat_id, "prefill", None)
    started = False
    try:
        from flowllm.selftest import MemoryWatch

        with MemoryWatch(stop=cancel.set) as watch:
            for piece in engine.stream(messages, max_tokens, temperature, top_p):
                gate.wait()
                if cancel.is_set():
                    raise Cancelled()
                if not started:
                    yield _phase(chat_id, "decode", None)
                    started = True
                if piece:
                    yield {"type": "token", "text": piece, "chat_id": chat_id}
        if watch.breach:
            yield {"type": "error", "message": f"stopped to protect the Mac: {watch.breach}", "chat_id": chat_id}
            return
    except Cancelled:
        yield {"type": "error", "message": "cancelled", "chat_id": chat_id}
        return
    except Exception as exc:
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}", "chat_id": chat_id}
        return
    stats = stats_from_engine(engine)
    stats["chat_id"] = chat_id
    yield stats
    yield {"type": "done", "chat_id": chat_id}


def new_chat_id() -> str:
    return uuid.uuid4().hex


def parse_chat_body(body: dict) -> dict:
    model = body.get("model")
    messages = body.get("messages")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model is required")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
            raise ValueError("each message needs a string role and content")
    max_tokens = body.get("max_tokens", 256)
    temperature = body.get("temperature", 0.7)
    top_p = body.get("top_p", 0.9)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
        raise ValueError("max_tokens must be an integer >= 0")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise ValueError("temperature must be a number >= 0")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise ValueError("top_p must be a number")
    backend = body.get("backend")
    if backend is not None and not isinstance(backend, str):
        raise ValueError("backend must be a string")
    chat_id = body.get("chat_id")
    if chat_id is None:
        chat_id = new_chat_id()
    elif not isinstance(chat_id, str) or not chat_id.strip():
        raise ValueError("chat_id must be a string")
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "backend": backend,
        "chat_id": chat_id,
    }


def _phase(chat_id: str, name: str, progress, fake: bool = False) -> dict:
    event = {"type": "phase", "name": name, "progress": progress, "chat_id": chat_id}
    if fake:
        event["fake"] = True
    return event


def _memory_free():
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None
