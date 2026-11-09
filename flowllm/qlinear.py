"""int4 and int8 matrix-vector products that never materialize W.

Decode is a GEMV: writing the dequantized matrix and reading it back is
slower than walking the packed bytes once. Prefill (many tokens) still
dequantizes, because a fat GEMM beats a skinny kernel.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from .quant import dequantize_tensor

_LIB = None
_LIB_TRIED = False


def _load_lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    src = Path(__file__).resolve().parent / "kernels" / "int_gemv.c"
    if not src.is_file():
        return None
    out = Path(tempfile.gettempdir()) / "flowllm_int_gemv.so"
    attempts = [
        ["gcc", "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out)],
        ["clang", "-O3", "-shared", "-fPIC", str(src), "-o", str(out)],
        ["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(out)],
    ]
    for cmd in attempts:
        try:
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            continue
        try:
            lib = ctypes.CDLL(str(out))
        except OSError:
            continue
        lib.int4_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.int8_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _LIB = lib
        return lib
    return None


def int_linear(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict, bias=None) -> torch.Tensor:
    """y = x @ W.T [+ bias], W stored packed with a per-row scale."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    cols = int(meta["shape"][1])
    # The C kernel reads host pointers. GPU / MPS falls back to one dequant
    # of this call's matrix; resident layers never get here because they
    # were expanded once at pin time.
    # Past this, a real GEMM beats walking the packed bytes. The kernel
    # itself stacks 64 accumulators, so don't hand it a bigger batch.
    if flat.shape[0] > 48 or flat.device.type != "cpu":
        weight = dequantize_tensor(packed, scale, meta, dtype=torch.float16)
        out = F.linear(flat.to(dtype=torch.float16), weight)
        if bias is not None:
            out = out + bias.to(dtype=out.dtype)
        return out.reshape(*shape[:-1], weight.shape[0]).to(dtype=x.dtype)
    out = _gemv(flat, packed, scale, meta, cols)
    if bias is not None:
        out = out + bias.to(device=out.device, dtype=out.dtype)
    return out.reshape(*shape[:-1], packed.shape[0]).to(dtype=x.dtype)


def _gemv(flat: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict, cols: int) -> torch.Tensor:
    lib = _load_lib()
    bits = int(meta["bits"])
    x = flat.detach().float().contiguous()
    scale_f = scale.detach().float().contiguous()
    batch, _ = x.shape
    rows = packed.shape[0]
    y = torch.empty(batch, rows, dtype=torch.float32)
    if lib is None:
        weight = dequantize_tensor(packed, scale, meta, dtype=torch.float32)
        return x @ weight.T
    if bits == 4:
        blob = packed.detach().contiguous().view(torch.uint8)
        lib.int4_gemv(
            _ptr(x, ctypes.c_float),
            _ptr(blob, ctypes.c_uint8),
            _ptr(scale_f, ctypes.c_float),
            _ptr(y, ctypes.c_float),
            batch, rows, cols, blob.shape[-1],
        )
    else:
        blob = packed.detach().contiguous().view(torch.int8)
        lib.int8_gemv(
            _ptr(x, ctypes.c_float),
            _ptr(blob, ctypes.c_int8),
            _ptr(scale_f, ctypes.c_float),
            _ptr(y, ctypes.c_float),
            batch, rows, cols,
        )
    return y


def _ptr(tensor: torch.Tensor, ctype):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctype))


def bind_packed_weights(root: torch.nn.Module, tensors: dict, meta: dict) -> list:
    """Point quantized Linear modules at packed GEMV. Returns undo pairs."""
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
