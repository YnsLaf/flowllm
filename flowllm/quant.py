"""Per-output-channel symmetric int8 and int4 storage.

Scales are one per row, so a bundle of neurons is a contiguous slice of the
packed tensor plus the same slice of the scale vector. That is what the
activation predictor reads from disk.
"""

from __future__ import annotations

import json
from typing import Any

import torch

QUANT_META_KEY = "flowllm_quant"
SCALE_SUFFIX = "__scale"


def quantize_tensor(weight: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Quantize a 2D weight. Returns packed tensor, scale, and a small meta dict."""
    if weight.ndim != 2:
        raise ValueError(f"Only matrices are quantized, got shape {tuple(weight.shape)}.")
    scheme = scheme.lower()
    if scheme in ("8bit", "int8"):
        return _quantize(weight, bits=8)
    if scheme in ("4bit", "int4"):
        return _quantize(weight, bits=4)
    raise ValueError(f"Unknown quant scheme {scheme!r}. Use int8 or int4.")


def dequantize_tensor(
    packed: torch.Tensor,
    scale: torch.Tensor,
    meta: dict,
    rows: slice | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Invert :func:`quantize_tensor`. ``rows`` dequantizes a row slice only."""
    logical = meta["shape"]
    cols = int(logical[1])
    if rows is not None:
        packed = packed[rows]
        scale = scale[rows]
    values = _unpack(packed, bits=int(meta["bits"]), dtype=dtype)
    values = values[..., :cols]
    return values * scale.to(dtype=dtype).unsqueeze(-1)


def split_quantized(
    tensors: dict[str, torch.Tensor],
    scheme: str | None,
    storage_dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Turn a logical state dict into safetensors-ready tensors plus quant meta."""
    out: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    for key, value in tensors.items():
        value = value.detach().cpu().contiguous()
        if scheme and value.ndim == 2 and value.is_floating_point():
            packed, scale, info = quantize_tensor(value, scheme)
            out[key] = packed
            out[key + SCALE_SUFFIX] = scale
            meta[key] = info
        elif value.is_floating_point():
            out[key] = value.to(dtype=storage_dtype).contiguous()
        else:
            out[key] = value.contiguous()
    return out, meta


def quant_metadata(meta: dict[str, Any]) -> dict[str, str]:
    if not meta:
        return {}
    return {QUANT_META_KEY: json.dumps(meta, separators=(",", ":"))}


def read_quant_metadata(raw: dict[str, str] | None) -> dict[str, Any]:
    if not raw:
        return {}
    blob = raw.get(QUANT_META_KEY)
    if not blob:
        return {}
    return json.loads(blob)


def logical_tensor(
    handle,
    key: str,
    meta: dict[str, Any],
    rows: slice | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Read one tensor from an open safetensors file, dequantizing if needed."""
    if key in meta:
        packed = _slice_or_tensor(handle, key, rows)
        scale = _slice_or_tensor(handle, key + SCALE_SUFFIX, rows)
        return dequantize_tensor(packed, scale, meta[key], rows=None, dtype=dtype or torch.float32)
    tensor = _slice_or_tensor(handle, key, rows)
    if dtype is not None and tensor.is_floating_point() and tensor.dtype != dtype:
        return tensor.to(dtype=dtype)
    return tensor


def _slice_or_tensor(handle, key: str, rows: slice | None) -> torch.Tensor:
    if rows is None:
        return handle.get_tensor(key)
    return handle.get_slice(key)[rows]


def _quantize(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    original = tuple(int(n) for n in weight.shape)
    values = weight.to(dtype=torch.float32)
    qmax = 127 if bits == 8 else 7
    max_abs = values.abs().amax(dim=-1).clamp(min=1e-8)
    scale = max_abs / qmax
    rounded = torch.round(values / scale.unsqueeze(-1)).clamp(-qmax, qmax)
    if bits == 8:
        packed = rounded.to(torch.int8)
    else:
        packed = _pack_int4(rounded.to(torch.int8))
    info = {"bits": bits, "shape": list(original)}
    return packed.contiguous(), scale.to(torch.float16).contiguous(), info


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed nibbles in [-8, 7] along the last dimension."""
    cols = q.shape[-1]
    if cols % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    shifted = (q + 8).to(torch.uint8)
    lo = shifted[..., 0::2]
    hi = shifted[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def _unpack(packed: torch.Tensor, bits: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if bits == 8:
        return packed.to(dtype)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    stacked = torch.stack((lo, hi), dim=-1)
    nibbles = stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return nibbles.to(dtype) - 8


def packed_bytes(numel: int, scheme: str) -> int:
    """Bytes of a quantized matrix (packed values plus a small scale term)."""
    if scheme == "int4":
        return numel // 2 + 4096
    if scheme == "int8":
        return numel + 4096
    return numel * 2
