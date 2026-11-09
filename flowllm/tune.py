"""Search a few real switches and keep the fastest one that stays accurate.

The reference is greedy float16 with every layer pinned and a 16-bit cache.
A candidate is kept only when its new tokens agree with that reference at
or above ``min_agreement``. Nothing here is a learned search: it is the
short list of switches this build can actually turn on.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Trial:
    name: str
    tokens_per_second: float
    agreement: float
    peak_note: str
    kept: bool


def tune(path, prompt: str, max_new_tokens: int = 8, min_agreement: float = 0.9, input_ids=None):
    from .engine import FlowLLM

    reference = FlowLLM(path, dtype="float16", attn_implementation="sdpa")
    try:
        ids = input_ids if input_ids is not None else reference.encode(prompt)
        base = reference.generate(input_ids=ids, max_new_tokens=max_new_tokens, temperature=0.0)
    finally:
        reference.close()

    candidates = [
        ("fp16", dict(dtype="float16")),
        ("int8-kv", dict(dtype="float16", kv_bits=8)),
        ("low-memory", dict(dtype="float16", low_memory=True)),
        ("cats-0.5", dict(dtype="float16", sparse="cats", sparse_keep=0.5)),
    ]
    # Quantized checkpoints already are int4/int8; don't pretend otherwise.
    trials = []
    best = None
    for name, kwargs in candidates:
        engine = FlowLLM(path, attn_implementation="sdpa", **kwargs)
        try:
            generated = engine.generate(input_ids=ids, max_new_tokens=max_new_tokens, temperature=0.0)
        finally:
            engine.close()
        agreement = _agreement(base.new_token_ids, generated.new_token_ids)
        kept = agreement + 1e-9 >= min_agreement
        trial = Trial(name, generated.tokens_per_second, agreement, engine.plan.counts().__str__(), kept)
        trials.append(trial)
        if kept and (best is None or trial.tokens_per_second > best.tokens_per_second):
            best = trial
    return best, trials


def _agreement(left, right) -> float:
    if not left or not right:
        return 0.0
    n = min(len(left), len(right))
    return sum(1 for a, b in zip(left[:n], right[:n]) if a == b) / n
