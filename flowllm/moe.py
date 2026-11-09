"""Load a Mixture-of-Experts block one routed expert at a time.

The router's own forward is left alone, so token dispatch stays the one
transformers shipped. We only (1) peek at the router in a pre-hook so the
next expert can be read while the current one runs, and (2) wrap each expert
so its weights are fetched on the call and dropped afterwards when they are
not pinned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .engine import FlowLLM


def install_moe(model, runtime: "FlowLLM") -> int:
    """Wrap every expert. Returns how many experts were wrapped."""
    wrapped = 0
    layers = model.model.layers
    for layer_idx, layer in enumerate(layers):
        block = find_moe_block(layer)
        if block is None:
            continue
        layer._flow_moe = True
        block.register_forward_pre_hook(_make_route_hook(runtime, layer_idx, block))
        for expert_idx, expert in enumerate(block.experts):
            shard = f"layer_{layer_idx:03d}_expert_{expert_idx:03d}"
            expert.forward = _wrap_expert(
                expert.forward, expert, shard, layer_idx, expert_idx, runtime
            )
            wrapped += 1
    return wrapped


def find_moe_block(layer):
    for attr in ("block_sparse_moe", "mlp"):
        block = getattr(layer, attr, None)
        if block is not None and hasattr(block, "experts") and hasattr(block, "gate"):
            return block
    return None


def routed_experts(block, hidden_states: torch.Tensor) -> list[int]:
    """Expert ids the stock forward will actually call, in the same order."""
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = block.gate(flat)
    weights = F.softmax(logits, dim=1, dtype=torch.float32)
    _, selected = torch.topk(weights, block.top_k, dim=-1)
    hits = sorted({int(idx) for idx in selected.reshape(-1).tolist()})
    return hits


def _make_route_hook(runtime: "FlowLLM", layer_idx: int, block):
    def hook(module, args):
        hidden = args[0] if args else None
        if hidden is None:
            return
        hits = routed_experts(block, hidden)
        runtime.arm_experts(layer_idx, hits, int(block.num_experts))

    return hook


def _wrap_expert(original, module, shard: str, layer_idx: int, expert_idx: int, runtime: "FlowLLM"):
    def forward(*args, **kwargs):
        runtime.prefetch_after_expert(layer_idx, expert_idx)
        loaded = runtime.materialize(shard, module)
        runtime.stats.note_expert(layer_idx, expert_idx)
        try:
            return original(*args, **kwargs)
        finally:
            if loaded:
                for linear, previous in getattr(module, "_flow_packed", None) or ():
                    linear.forward = previous
                module._flow_packed = None
                from .weights import release_module

                release_module(module)

    return forward
