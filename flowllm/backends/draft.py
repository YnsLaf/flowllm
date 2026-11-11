"""Speculative decoding for a streamed GGUF: a small model guesses, the big one checks.

A model larger than memory pays for every forward pass in reading and
multiplying all of its weights, and a pass that checks nine tokens costs
about the same as a pass that checks one. A small model of the same family
guesses the next ``k`` tokens; one pass of the big model scores them all and
keeps the prefix it agrees with, plus its own next token. With greedy
decoding the text is the big model's own text, token for token.

Measured on a MacBook Air M5 (16 GB) with Qwen2.5-32B Q4_K_M on the stream
plan, 24 tokens, Qwen2.5-0.5B Q8_0 as the draft: k=6 0.506 tok/s, k=8 0.795
and 0.738, k=10 0.246, k=12 0.227 and 0.195, against 0.225 without a draft.
Above 8 guesses each pass got about four times slower; the cause is not
known. A 1.5B draft at k=8 was slower (0.274).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from .llamacpp import _read_string, _read_value

DRAFT_K = 8
# The draft the self-test downloads when none is on disk: 531 MB.
DRAFT_SOURCE = ("bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q8_0.gguf")
# A draft only pays off when it is much cheaper than the model it guesses for.
MAX_DRAFT_SHARE = 0.125


@dataclass(frozen=True)
class TokenizerSignature:
    """What two GGUFs must share for one's token ids to mean the same as the other's.

    The token table itself can differ in length: Qwen2.5-32B pads it to
    152064 entries and Qwen2.5-0.5B to 151936, over the same merges.
    """

    architecture: str
    model: str
    pre: str
    merges: int


def tokenizer_signature(path: str | Path) -> TokenizerSignature | None:
    wanted = {"general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre"}
    found: dict = {}
    merges = None
    try:
        with Path(path).open("rb") as handle:
            if handle.read(4) != b"GGUF":
                return None
            handle.read(4)
            _tensors, n_kv = struct.unpack("<QQ", handle.read(16))
            for _ in range(n_kv):
                key = _read_string(handle)
                vtype = struct.unpack("<I", handle.read(4))[0]
                if vtype == 9 and key == "tokenizer.ggml.merges":
                    start = handle.tell()
                    handle.read(4)
                    merges = struct.unpack("<Q", handle.read(8))[0]
                    handle.seek(start)
                value = _read_value(handle, vtype)
                if key in wanted:
                    found[key] = value
                if merges is not None and len(found) == len(wanted):
                    break
    except (OSError, ValueError, struct.error):
        return None
    if merges is None or len(found) < len(wanted):
        return None
    return TokenizerSignature(
        architecture=str(found["general.architecture"]),
        model=str(found["tokenizer.ggml.model"]),
        pre=str(found["tokenizer.ggml.pre"]),
        merges=int(merges),
    )


def pick_draft(model: str | Path, candidates: list[str | Path]) -> Path | None:
    """The smallest candidate that shares the tokenizer and is at most 1/8 the size."""
    target = tokenizer_signature(model)
    if target is None:
        return None
    size = Path(model).stat().st_size
    usable = []
    for candidate in candidates:
        path = Path(candidate)
        try:
            if path.resolve() == Path(model).resolve():
                continue
            other = path.stat().st_size
        except OSError:
            continue
        if other <= size * MAX_DRAFT_SHARE and tokenizer_signature(path) == target:
            usable.append((other, path))
    return min(usable)[1] if usable else None


def find_draft(model: str | Path, directories: list[str] | None = None) -> Path | None:
    from .gguf_files import scan

    return pick_draft(model, [entry.path for entry in scan(directories or [])])


class SmallModelDraft:
    """Greedy guesses from a small llama.cpp model, as llama-cpp-python's draft hook.

    The small model keeps its own KV cache; ``reset=False`` lets it reuse
    the common prefix with the previous call instead of re-reading it.
    """

    def __init__(self, path: str | Path, k: int = DRAFT_K, loader=None):
        self.path = Path(path)
        self.k = int(k)
        self.calls = 0
        if loader is None:
            from llama_cpp import Llama

            loader = Llama
        # Small enough to sit on the GPU next to a streamed model.
        self.small = loader(model_path=str(self.path), n_gpu_layers=-1, n_ctx=4096, verbose=False)

    def __call__(self, input_ids, **kwargs):
        import numpy as np

        self.calls += 1
        guesses: list[int] = []
        for token in self.small.generate([int(t) for t in input_ids], top_k=1, temp=0.0, reset=False):
            guesses.append(int(token))
            if len(guesses) >= self.k:
                break
        return np.array(guesses, dtype=np.intc)

    def close(self) -> None:
        closer = getattr(self.small, "close", None)
        if closer is not None:
            closer()
