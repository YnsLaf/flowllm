"""Move parameters between a real device and the meta device."""

from __future__ import annotations

import torch
from torch import nn


def revive_rope(model: nn.Module, device: torch.device) -> None:
    """Recompute RoPE frequencies.

    The model is built on the meta device, so ``inv_freq`` has no storage.
    The init function is pure arithmetic and does not need the weights.
    """
    for module in model.modules():
        init = getattr(module, "rope_init_fn", None)
        if init is None:
            continue
        inv_freq, scale = init(module.config, device)
        module.register_buffer("inv_freq", inv_freq, persistent=False)
        module.original_inv_freq = inv_freq.detach().clone()
        module.attention_scaling = scale


def assign_tensors(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> list[str]:
    """Replace parameters with ``tensors``. Returns the keys that were written."""
    written: list[str] = []
    for key, value in tensors.items():
        if key.endswith(".neuron_rows") or key.endswith("__scale"):
            continue
        module, name, kind = _lookup(model, key)
        tensor = _cast(value, device, dtype if kind == "parameter" else value.dtype)
        if kind == "parameter":
            module._parameters[name] = nn.Parameter(tensor, requires_grad=False)
        else:
            module._buffers[name] = tensor
        written.append(key)
    return written


def release_keys(model: nn.Module, keys: list[str]) -> None:
    """Drop storage for ``keys`` without changing their shapes."""
    for key in keys:
        module, name, kind = _lookup(model, key)
        if kind == "parameter":
            current = module._parameters[name]
            if current is None or current.device.type == "meta":
                continue
            module._parameters[name] = nn.Parameter(
                torch.empty(current.shape, dtype=current.dtype, device="meta"),
                requires_grad=False,
            )
        else:
            current = module._buffers[name]
            if current is None or current.device.type == "meta":
                continue
            module._buffers[name] = torch.empty(
                current.shape, dtype=current.dtype, device="meta"
            )


def release_module(module: nn.Module) -> None:
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or param.device.type == "meta":
                continue
            sub._parameters[name] = nn.Parameter(
                torch.empty(param.shape, dtype=param.dtype, device="meta"),
                requires_grad=False,
            )


def _lookup(model: nn.Module, key: str):
    module: nn.Module = model
    parts = key.split(".")
    try:
        for part in parts[:-1]:
            module = getattr(module, part)
    except AttributeError as exc:
        raise KeyError(key) from exc
    name = parts[-1]
    if name in module._parameters and module._parameters[name] is not None:
        return module, name, "parameter"
    if name in module._buffers:
        return module, name, "buffer"
    raise KeyError(key)


def _cast(value: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    value = value.detach()
    if value.device == device and value.dtype == dtype:
        return value
    return value.to(device=device, dtype=dtype)
