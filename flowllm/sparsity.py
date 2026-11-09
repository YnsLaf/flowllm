"""Predictor-free FFN sparsity.

CATS-style selection: run the gate, keep the neurons with the largest
activations, and apply only those rows of the up and down projections.
There is no learned predictor and no calibration pass. ``keep`` is the
fraction of intermediate neurons that survive. 1.0 is the dense MLP.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def install_cats(model, keep: float) -> int:
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1].")
    installed = 0
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or hasattr(mlp, "experts"):
            continue
        if not all(hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
            continue
        mlp.forward = _wrap(mlp, keep)
        installed += 1
    return installed


def _wrap(mlp, keep: float):
    dense = mlp.forward

    def forward(x):
        if keep >= 0.999:
            return dense(x)
        gate = mlp.act_fn(mlp.gate_proj(x))
        score = gate.detach().abs().reshape(-1, gate.shape[-1]).mean(dim=0)
        width = int(score.shape[0])
        chosen = max(1, int(round(width * keep)))
        index = torch.topk(score, chosen).indices
        index, _ = torch.sort(index)
        index = index.to(gate.device)
        gate = gate.index_select(-1, index)
        up = F.linear(x, mlp.up_proj.weight.index_select(0, index))
        down_w = mlp.down_proj.weight.index_select(1, index)
        return F.linear(gate * up, down_w)

    return forward
