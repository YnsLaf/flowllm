"""int8 per row, int4 per group.

int8 stores one symmetric scale per output row. int4 stores a group of 128
input channels as unsigned nibbles plus a scale and a minimum:

    restored = code * scale + minimum

A single scale for a whole row was enough to change the greedy text. Files
written before groups still load: they have one signed scale and no minimum.

Attention projections, the embedding, and ``lm_head`` stay int8 when the
model is prepared as int4. Those matrices are smaller than the MLP, and
int8 keeps the argmax. The MLP is quantized with a short GPTQ pass when
calibration activations are available, and with plain group rounding
otherwise.
"""

from __future__ import annotations

import json
from typing import Any

import torch

QUANT_META_KEY = "flowllm_quant"
SCALE_SUFFIX = "__scale"
INT4_GROUP = 128


def quantize_tensor(weight: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Quantize a 2D weight. Returns packed values, scale, and a small meta dict."""
    if weight.ndim != 2:
        raise ValueError(f"Only matrices are quantized, got shape {tuple(weight.shape)}.")
    scheme = scheme.lower()
    if scheme in ("8bit", "int8"):
        return _quantize_row(weight, bits=8)
    if scheme in ("4bit", "int4"):
        return _quantize_groups(weight, INT4_GROUP)
    raise ValueError(f"Unknown quant scheme {scheme!r}. Use int8 or int4.")


def quantize_gptq(
    weight: torch.Tensor,
    activations: torch.Tensor,
    group: int = INT4_GROUP,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Group-wise GPTQ. ``activations`` is ``[tokens, in_features]``."""
    values = weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
    rows, cols = values.shape
    hessian = _inverse_hessian(activations.detach().float().cpu(), cols)
    codes = torch.zeros(rows, cols, dtype=torch.float32)
    scales = []
    zeros = []
    for start in range(0, cols, group):
        end = min(cols, start + group)
        block = values[:, start:end].clone()
        wmin = block.amin(dim=-1)
        scale = (block.amax(dim=-1) - wmin) / 15.0
        safe = scale.clamp(min=1e-8)
        error = torch.empty_like(block)
        local = hessian[start:end, start:end]
        for offset in range(end - start):
            column = block[:, offset]
            code = torch.round((column - wmin) / safe).clamp(0, 15)
            code = torch.where(scale > 0, code, torch.zeros_like(code))
            codes[:, start + offset] = code
            restored = code * scale + wmin
            err = (column - restored) / local[offset, offset].clamp(min=1e-8)
            error[:, offset] = err
            block[:, offset:] -= err.unsqueeze(1) * local[offset, offset:]
        scales.append(scale)
        zeros.append(wmin)
        if end < cols:
            values[:, end:] -= error @ hessian[start:end, end:]
    packed = _pack_int4(codes.to(torch.int16), signed=False)
    pair = torch.stack((torch.stack(scales, dim=-1), torch.stack(zeros, dim=-1)), dim=-1)
    info = {"bits": 4, "shape": [rows, cols], "group": group, "zero": True, "gptq": True}
    return packed, pair.to(torch.float16).contiguous(), info


def dequantize_tensor(
    packed: torch.Tensor,
    scale: torch.Tensor,
    meta: dict,
    rows: slice | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Invert :func:`quantize_tensor`. ``rows`` dequantizes a row slice only."""
    cols = int(meta["shape"][1])
    if rows is not None:
        packed = packed[rows]
        scale = scale[rows]
    signed = not meta.get("zero")
    values = _unpack(packed, bits=int(meta["bits"]), dtype=dtype, signed=signed)
    values = values[..., :cols]
    if not meta.get("zero"):
        return values * scale.to(dtype=dtype).reshape(scale.shape[0], -1)[:, :1]
    group = int(meta.get("group") or INT4_GROUP)
    pair = scale.to(dtype=dtype)
    return _apply_groups(values, pair[..., 0], pair[..., 1], group)


def split_quantized(
    tensors: dict[str, torch.Tensor],
    scheme: str | None,
    storage_dtype: torch.dtype,
    activations: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Turn a logical state dict into safetensors tensors plus quant meta."""
    out: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    activations = activations or {}
    for key, value in tensors.items():
        value = value.detach().cpu().contiguous()
        if scheme and value.ndim == 2 and value.is_floating_point():
            packed, scale, info = _quantize_key(key, value, scheme, activations.get(key))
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


def reference_gemv(
    inputs: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    meta: dict,
) -> torch.Tensor:
    """Pure-Python GEMV. Same arithmetic as the native and Metal kernels."""
    weight = dequantize_tensor(packed, scale, meta, dtype=torch.float32)
    return inputs.float().reshape(-1, weight.shape[1]) @ weight.T


def packed_bytes(numel: int, scheme: str) -> int:
    """Bytes of a quantized matrix, including a small allowance for scales."""
    if scheme == "int4":
        return numel // 2 + 8192
    if scheme == "int8":
        return numel + 4096
    return numel * 2


def _quantize_key(key: str, value: torch.Tensor, scheme: str, activations: torch.Tensor | None):
    if scheme.lower() in ("4bit", "int4") and _keep_int8(key):
        return quantize_tensor(value, "int8")
    if scheme.lower() in ("4bit", "int4") and activations is not None and activations.numel():
        return quantize_gptq(value, activations)
    return quantize_tensor(value, scheme)


def _keep_int8(key: str) -> bool:
    """Attention, embeddings, and the output head stay at int8."""
    return any(part in key for part in ("embed_tokens", "lm_head", "self_attn", "self_attention"))


def _quantize_row(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    original = tuple(int(n) for n in weight.shape)
    values = weight.to(dtype=torch.float32)
    qmax = 127 if bits == 8 else 7
    scale = values.abs().amax(dim=-1).clamp(min=1e-8) / qmax
    rounded = torch.round(values / scale.unsqueeze(-1)).clamp(-qmax, qmax)
    if bits == 8:
        packed = rounded.to(torch.int8)
    else:
        packed = _pack_int4(rounded.to(torch.int16), signed=True)
    return packed.contiguous(), scale.to(torch.float16).contiguous(), {"bits": bits, "shape": list(original)}


def _quantize_groups(weight: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    values = weight.to(dtype=torch.float32)
    rows, cols = values.shape
    codes = []
    scales = []
    zeros = []
    for start in range(0, cols, group):
        block = values[:, start : start + group]
        wmin = block.amin(dim=-1)
        scale = (block.amax(dim=-1) - wmin) / 15.0
        safe = scale.clamp(min=1e-8)
        code = torch.round((block - wmin.unsqueeze(-1)) / safe.unsqueeze(-1)).clamp(0, 15)
        code = torch.where(scale.unsqueeze(-1) > 0, code, torch.zeros_like(code))
        codes.append(code)
        scales.append(scale)
        zeros.append(wmin)
    packed = _pack_int4(torch.cat(codes, dim=-1).to(torch.int16), signed=False)
    pair = torch.stack((torch.stack(scales, dim=-1), torch.stack(zeros, dim=-1)), dim=-1)
    info = {"bits": 4, "shape": [rows, cols], "group": group, "zero": True}
    return packed, pair.to(torch.float16).contiguous(), info


def _apply_groups(values: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group: int) -> torch.Tensor:
    cols = values.shape[-1]
    parts = []
    groups = int(scales.shape[-1])
    for index in range(groups):
        block = values[:, index * group : min(cols, (index + 1) * group)]
        parts.append(block * scales[:, index].unsqueeze(-1) + zeros[:, index].unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def _inverse_hessian(activations: torch.Tensor, cols: int) -> torch.Tensor:
    sample = activations.reshape(-1, activations.shape[-1])
    if sample.shape[-1] != cols:
        raise ValueError(f"Activation width {sample.shape[-1]} does not match weight width {cols}.")
    hessian = sample.T @ sample
    damp = 0.01 * torch.diagonal(hessian).mean().clamp(min=1e-6)
    return torch.linalg.inv(hessian + torch.eye(cols) * damp)


def _pack_int4(codes: torch.Tensor, signed: bool) -> torch.Tensor:
    """Pack nibbles along the last dimension. Signed codes are stored as q+8."""
    if codes.shape[-1] % 2:
        codes = torch.nn.functional.pad(codes, (0, 1))
    stored = (codes + 8).to(torch.uint8) if signed else codes.to(torch.uint8)
    lo = stored[..., 0::2]
    hi = stored[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def _unpack(packed: torch.Tensor, bits: int, dtype: torch.dtype, signed: bool) -> torch.Tensor:
    if bits == 8:
        return packed.to(dtype)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    values = nibbles.to(dtype)
    if signed:
        values = values - 8
    return values


def _slice_or_tensor(handle, key: str, rows: slice | None) -> torch.Tensor:
    if rows is None:
        return handle.get_tensor(key)
    return handle.get_slice(key)[rows]
