"""Verify several draft tokens in one target forward.

Streaming pays for a layer read once per forward. Decoding one token at a
time reads every layer every token. Speculative decoding lets a draft
propose k tokens and the target check them in a single pass. The emitted
tokens are still the target's greedy choices: a draft that disagrees is
rejected, not copied into the output.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def speculative_generate(target, draft, input_ids, max_new_tokens: int, k: int = 4) -> list[int]:
    if k < 1:
        raise ValueError("k must be at least 1")
    device = input_ids.device
    context = input_ids
    prefill = target.model(context, use_cache=True)
    cache = prefill.past_key_values
    next_logits = prefill.logits[:, -1, :]
    produced: list[int] = []

    while len(produced) < max_new_tokens:
        proposal = draft.generate(
            input_ids=context,
            max_new_tokens=min(k, max_new_tokens - len(produced)),
            temperature=0.0,
        ).new_token_ids
        guess = int(next_logits.argmax())
        if not proposal or proposal[0] != guess:
            produced.append(guess)
            context, cache, next_logits = _push(target, context, cache, [guess], device)
            continue

        prop = torch.tensor([proposal], dtype=torch.long, device=device)
        checked = target.model(prop, past_key_values=cache, use_cache=True)
        logits = checked.logits[0]
        accepted = [proposal[0]]
        mismatch = None
        for index in range(1, len(proposal)):
            predicted = int(logits[index - 1].argmax())
            if predicted != proposal[index]:
                mismatch = index
                break
            accepted.append(proposal[index])

        new_cache = checked.past_key_values
        if mismatch is None:
            keep = context.shape[-1] + len(accepted)
            if hasattr(new_cache, "crop"):
                new_cache.crop(keep)
            produced.extend(accepted)
            context = _cat(context, accepted, device)
            cache = new_cache
            if len(produced) >= max_new_tokens:
                break
            bonus = int(logits[len(proposal) - 1].argmax())
            produced.append(bonus)
            context, cache, next_logits = _push(target, context, cache, [bonus], device)
            continue

        if hasattr(new_cache, "crop"):
            new_cache.crop(context.shape[-1] + len(accepted))
        correction = int(logits[mismatch - 1].argmax())
        produced.extend(accepted)
        context = _cat(context, accepted, device)
        cache = new_cache
        if len(produced) >= max_new_tokens:
            break
        produced.append(correction)
        context, cache, next_logits = _push(target, context, cache, [correction], device)

    return produced[:max_new_tokens]


def _cat(context, tokens, device):
    step = torch.tensor([tokens], dtype=torch.long, device=device)
    return torch.cat([context, step], dim=-1)


def _push(model, context, cache, tokens, device):
    step = torch.tensor([tokens], dtype=torch.long, device=device)
    out = model.model(step, past_key_values=cache, use_cache=True)
    context = torch.cat([context, step], dim=-1)
    return context, out.past_key_values, out.logits[:, -1, :]
