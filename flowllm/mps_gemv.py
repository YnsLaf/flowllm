"""Packed int4 / int8 GEMV as a Metal shader.

The arithmetic is the same one ``quant.reference_gemv`` checks on CPU:
a group restores as ``code * scale + minimum``. This module only compiles
the shader when the process can see MPS. Everywhere else it stays source.
"""

from __future__ import annotations

import torch

SHADER = r"""
#include <metal_stdlib>
using namespace metal;

kernel void int4_gemv(
    device float* y,
    device const float* x,
    device const uchar* packed,
    device const float* scale,
    device const float* zero,
    constant int& N,
    constant int& K,
    constant int& packed_cols,
    constant int& group,
    constant int& n_groups,
    uint row [[thread_position_in_grid]]) {
    if (row >= (uint)N) return;
    device const uchar* bytes = packed + row * (uint)packed_cols;
    float acc = 0.f;
    for (int g = 0; g < n_groups; ++g) {
        int begin = g * group;
        int end = begin + group;
        if (end > K) end = K;
        float dot = 0.f;
        float sum = 0.f;
        for (int col = begin; col < end; ++col) {
            uchar v = bytes[col >> 1];
            float code = (col & 1) ? float(v >> 4) : float(v & 15);
            float xv = x[col];
            dot += code * xv;
            sum += xv;
        }
        int slot = (int)row * n_groups + g;
        acc += scale[slot] * dot + zero[slot] * sum;
    }
    y[row] = acc;
}

kernel void int8_gemv(
    device float* y,
    device const float* x,
    device const signed char* packed,
    device const float* scale,
    constant int& N,
    constant int& K,
    uint row [[thread_position_in_grid]]) {
    // y is the first buffer so the launch grid covers every output row.
    // signed char: Apple's plain char is unsigned, which turned negative
    // int8 weights into large positive codes.
    if (row >= (uint)N) return;
    device const signed char* w = packed + row * (uint)K;
    float acc = 0.f;
    for (int col = 0; col < K; ++col) acc += float(w[col]) * x[col];
    y[row] = acc * scale[row];
}
"""

_LIB = None
_TRIED = False


def available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def shader_source() -> str:
    return SHADER


def _library():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if not available():
        return None
    try:
        _LIB = torch.mps.compile_shader(SHADER)
    except Exception:
        _LIB = None
    return _LIB


def check() -> dict:
    """Compare one Metal int4 GEMV with the CPU reference.

    Returns a small dict. ``skipped`` means this process has no MPS device.
    """
    if not available():
        return {"status": "skipped", "reason": "MPS is not available in this process."}
    from .quant import quantize_tensor, reference_gemv

    torch.manual_seed(0)
    weight = torch.randn(64, 128)
    packed, scale, meta = quantize_tensor(weight, "int4")
    inputs = torch.randn(2, 128)
    reference = reference_gemv(inputs, packed, scale, meta)
    got = gemv(inputs.to("mps"), packed.to("mps"), scale.to("mps"), meta)
    if got is None:
        return {"status": "failed", "reason": "The Metal shader did not compile."}
    err = float((got.cpu() - reference).abs().max())
    payload = {
        "status": "ok" if err <= 1e-3 else "failed",
        "max_abs_error": err,
        "rows": int(weight.shape[0]),
        "group": int(meta["group"]),
    }
    if err > 1e-3:
        payload["reason"] = "Metal result does not match the CPU reference."
    return payload


def gemv(inputs: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict) -> torch.Tensor | None:
    """Run one decode step on MPS. ``None`` means the shader is not usable."""
    lib = _library()
    if lib is None:
        return None
    flat = inputs.reshape(-1, inputs.shape[-1]).float().contiguous()
    rows = int(packed.shape[0])
    cols = int(meta["shape"][1])
    pieces = []
    if int(meta["bits"]) == 4 and meta.get("zero"):
        pair = scale.float().contiguous()
        scales = pair[..., 0].contiguous()
        zeros = pair[..., 1].contiguous()
        blob = packed.contiguous().view(torch.uint8)
        group = int(meta["group"])
        n_groups = scales.shape[-1]
        for batch in range(flat.shape[0]):
            y = torch.empty(rows, device=flat.device, dtype=torch.float32)
            lib.int4_gemv(
                y, flat[batch], blob, scales, zeros,
                rows, cols, int(blob.shape[-1]), group, int(n_groups),
            )
            pieces.append(y)
        return torch.stack(pieces, dim=0)
    if int(meta["bits"]) == 8:
        blob = packed.contiguous().view(torch.int8)
        scales = scale.float().contiguous().reshape(-1)
        for batch in range(flat.shape[0]):
            y = torch.empty(rows, device=flat.device, dtype=torch.float32)
            lib.int8_gemv(y, flat[batch], blob, scales, rows, cols)
            pieces.append(y)
        return torch.stack(pieces, dim=0)
    return None
