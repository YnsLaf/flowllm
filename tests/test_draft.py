"""Draft model selection and wiring for the stream plan. No llama.cpp needed."""

from __future__ import annotations

import struct

from flowllm.backends.draft import SmallModelDraft, pick_draft, tokenizer_signature
from flowllm.backends.llamacpp import LlamaCppSession


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf(path, *, arch="qwen2", pre="qwen2", merges=3, blocks=4, size=4096) -> None:
    """A header with the keys the draft picker and the planner read, padded to ``size``."""
    kv = [
        (_string("general.architecture"), 8, _string(arch)),
        (_string(f"{arch}.block_count"), 4, struct.pack("<I", blocks)),
        (_string("tokenizer.ggml.model"), 8, _string("gpt2")),
        (_string("tokenizer.ggml.pre"), 8, _string(pre)),
        (
            _string("tokenizer.ggml.merges"),
            9,
            struct.pack("<I", 8) + struct.pack("<Q", merges) + b"".join(_string(f"m{i}") for i in range(merges)),
        ),
    ]
    blob = bytearray(b"GGUF") + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kv))
    for key, vtype, value in kv:
        blob += key + struct.pack("<I", vtype) + value
    blob += b"\0" * max(0, size - len(blob))
    path.write_bytes(bytes(blob))


def test_the_signature_ignores_the_padded_token_table_but_not_the_merges(tmp_path):
    big, small, other = tmp_path / "big.gguf", tmp_path / "small.gguf", tmp_path / "other.gguf"
    _gguf(big, size=80_000)
    _gguf(small, size=4_000)
    _gguf(other, merges=5, size=4_000)
    assert tokenizer_signature(big) == tokenizer_signature(small)
    assert tokenizer_signature(big) != tokenizer_signature(other)
    assert tokenizer_signature(tmp_path / "missing.gguf") is None


def test_pick_draft_takes_the_smallest_matching_file_and_skips_large_ones(tmp_path):
    big = tmp_path / "big.gguf"
    _gguf(big, size=80_000)
    tiny, mid, too_big, foreign = (tmp_path / f"{name}.gguf" for name in ("tiny", "mid", "too_big", "foreign"))
    _gguf(tiny, size=3_000)
    _gguf(mid, size=6_000)
    _gguf(too_big, size=20_000)  # more than 1/8 of the big file
    _gguf(foreign, arch="llama", size=1_000)
    assert pick_draft(big, [big, too_big, mid, tiny, foreign]) == tiny
    assert pick_draft(big, [too_big, foreign]) is None


class _FakeSmall:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.seen = None
        self.closed = False

    def generate(self, tokens, **kwargs):
        self.seen = (list(tokens), kwargs)
        yield from range(100, 120)

    def close(self):
        self.closed = True


def test_small_model_draft_returns_k_greedy_guesses():
    draft = SmallModelDraft("small.gguf", k=3, loader=_FakeSmall)
    guesses = draft([1, 2, 3])
    assert list(guesses) == [100, 101, 102]
    tokens, kwargs = draft.small.seen
    assert tokens == [1, 2, 3]
    assert kwargs["temp"] == 0.0 and kwargs["reset"] is False
    assert draft.small.kwargs["n_gpu_layers"] == -1


class _NoStreamer:
    """The header-only test files have no tensors to stream."""

    def __init__(self, path):
        self.path = path

    def start(self):
        return self

    def stop(self):
        pass


class _FakeBig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def close(self):
        pass


def _session(tmp_path, monkeypatch, size, **kwargs):
    big = tmp_path / "big.gguf"
    _gguf(big, blocks=64, size=size)
    small = tmp_path / "small.gguf"
    _gguf(small, size=1_000)
    monkeypatch.setattr("flowllm.backends.llamacpp.unified_limits", lambda: (True, 10_000))
    monkeypatch.setattr("flowllm.backends.draft.find_draft", lambda path, directories=None: small)
    monkeypatch.setattr("flowllm.backends.gguf_stream.GgufStreamer", _NoStreamer)
    return LlamaCppSession(
        big, loader=_FakeBig, budget=(5_000, True), draft_loader=_FakeSmall,
        perf_reader=lambda llm: (99.0, 0.5), **kwargs,
    )


def test_a_streamed_model_gets_the_draft_and_withholds_the_engine_rate(tmp_path, monkeypatch):
    session = _session(tmp_path, monkeypatch, size=40_000)
    try:
        assert session.plan["stream"] is True
        assert session.plan["draft"].endswith("small.gguf")
        assert session.plan["draft_k"] == 8
        assert isinstance(session.llm.kwargs["draft_model"], SmallModelDraft)
        assert session.perf() == (None, 0.5)
    finally:
        session.close()
    assert session.draft.small.closed


def test_draft_none_and_models_that_fit_get_no_draft(tmp_path, monkeypatch):
    off = _session(tmp_path, monkeypatch, size=40_000, draft="none")
    try:
        assert off.plan["draft"] is None
        assert "draft_model" not in off.llm.kwargs
    finally:
        off.close()
    fits = _session(tmp_path, monkeypatch, size=3_000)
    try:
        assert not fits.plan.get("stream")
        assert fits.plan["draft"] is None
        assert fits.perf() == (99.0, 0.5)
    finally:
        fits.close()


class _StreamingBig(_FakeBig):
    """Streams three pieces; llama.cpp's own counters would claim 22 tok/s."""

    def __call__(self, prompt, **kwargs):
        assert kwargs["stream"] is True
        for piece in (" A", " transformer", " layer"):
            yield {"choices": [{"text": piece}]}

    def tokenize(self, data, add_bos=False, special=False):
        return data.split()

    def reset(self):
        pass


def test_a_drafted_generate_is_timed_by_the_clock(tmp_path, monkeypatch):
    big = tmp_path / "big.gguf"
    _gguf(big, blocks=64, size=40_000)
    small = tmp_path / "small.gguf"
    _gguf(small, size=1_000)
    monkeypatch.setattr("flowllm.backends.llamacpp.unified_limits", lambda: (True, 10_000))
    monkeypatch.setattr("flowllm.backends.draft.find_draft", lambda path, directories=None: small)
    monkeypatch.setattr("flowllm.backends.gguf_stream.GgufStreamer", _NoStreamer)
    session = LlamaCppSession(
        big, loader=_StreamingBig, budget=(5_000, True), draft_loader=_FakeSmall,
        perf_reader=lambda llm: (22.0, 179.0),
    )
    try:
        result = session.generate("prompt", 3)
    finally:
        session.close()
    assert result["text"] == " A transformer layer"
    assert result["new_tokens"] == 3
    assert result["ttft_seconds"] < 1.0
    assert result["tokens_per_second"] is None or result["tokens_per_second"] > 0
