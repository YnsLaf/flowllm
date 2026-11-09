"""Packed int4 and int8 matmul.

Decode is a GEMV. The native kernel (AVX2, AVX-512, or NEON) walks the
packed bytes and never writes W. MPS uses the Metal shader when it
compiles. CUDA uses the packed kernel when nvcc built it, and otherwise
dequantizes once for that call. A long prefill dequantizes and uses a
GEMM, which is faster than a skinny kernel once the batch is wide.
"""

from __future__ import annotations

import os
import shutil

import torch
import torch.nn.functional as F

from .native import gemv as cpu_gemv
from .quant import dequantize_tensor

_CUDA = None
_CUDA_TRIED = False


def int_linear(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict, bias=None) -> torch.Tensor:
    """y = x @ W.T [+ bias] for a packed weight."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    out = _dispatch(flat, packed, scale, meta)
    if bias is not None:
        out = out + bias.to(device=out.device, dtype=out.dtype)
    return out.reshape(*shape[:-1], out.shape[-1]).to(dtype=x.dtype)


def _dispatch(flat: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict) -> torch.Tensor:
    # MPS inference does not use the scalar Metal GEMV. That shader's grid
    # follows the first buffer (the activation, length K) so rows past K stay
    # uninitialized, and Apple's char is unsigned so int8 codes come out
    # wrong. Dequantizing into the activation dtype matches a resident layer.
    if flat.shape[0] > 48 or flat.device.type == "mps":
        return _dequant_linear(flat, packed, scale, meta)
    if flat.device.type == "cuda":
        got = _cuda_gemv(flat, packed, scale, meta)
        if got is not None:
            return got
        return _dequant_linear(flat, packed, scale, meta)
    return cpu_gemv(flat, packed, scale, meta)


def _to(flat, packed, scale, device):
    return flat.to(device), packed.to(device), scale.to(device)


def _dequant_linear(flat, packed, scale, meta):
    dtype = flat.dtype if flat.is_floating_point() else torch.float32
    weight = dequantize_tensor(packed, scale, meta, dtype=dtype)
    weight = weight.to(device=flat.device, dtype=dtype).contiguous()
    return F.linear(flat.to(dtype=dtype).contiguous(), weight)


def _cuda_gemv(flat, packed, scale, meta):
    mod = _cuda_module()
    if mod is None:
        return None
    try:
        if int(meta["bits"]) == 4 and meta.get("zero"):
            pair = scale.detach().float().contiguous()
            return mod.int4(
                flat, packed, pair[..., 0].contiguous(), pair[..., 1].contiguous(), int(meta["group"])
            )
        if int(meta["bits"]) == 8:
            return mod.int8(flat, packed, scale.detach().float().contiguous().reshape(-1))
    except Exception:
        return None
    return None


def _cuda_module():
    global _CUDA, _CUDA_TRIED
    if _CUDA_TRIED:
        return _CUDA
    _CUDA_TRIED = True
    # Off unless asked. This VM has no nvcc, so the kernel is untested on a
    # device and the dequantize path stays the one CUDA actually runs.
    if os.environ.get("FLOWLLM_CUDA_GEMV") != "1":
        return None
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        return None
    try:
        from pathlib import Path

        from torch.utils.cpp_extension import load

        root = Path(__file__).resolve().parent / "csrc"
        _CUDA = load(
            name="flowllm_packed_cuda",
            sources=[str(root / "packed_gemv_cuda.cpp"), str(root / "packed_gemv.cu")],
            verbose=False,
            with_cuda=True,
        )
    except Exception:
        _CUDA = None
    return _CUDA


def bind_packed_weights(root: torch.nn.Module, tensors: dict, meta: dict) -> list:
    """Point quantized Linear modules at the packed matmul. Returns undo pairs."""
    restores = []
    for key, info in meta.items():
        if not key.endswith(".weight"):
            continue
        parent, name = _lookup(root, key)
        if name != "weight" or not isinstance(parent, torch.nn.Linear):
            continue
        packed = tensors[key]
        scale = tensors[key + "__scale"]
        previous = parent.forward

        def forward(x, packed=packed, scale=scale, info=info, parent=parent):
            return int_linear(x, packed, scale, info, parent.bias)

        parent.forward = forward
        restores.append((parent, previous))
    return restores


def _lookup(root, key: str):
    module = root
    parts = key.split(".")
    for part in parts[:-1]:
        module = getattr(module, part)
    return module, parts[-1]
