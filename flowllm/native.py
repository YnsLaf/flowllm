"""Load the packed GEMV. Compile it when a compiler exists, else stay in Python.

``pip install`` does not need a compiler. The first quantized matmul tries
``torch.utils.cpp_extension`` and then a plain ``g++``/``clang++`` build.
Either failure falls back to a PyTorch dequantize-and-multiply.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import torch

from .quant import reference_gemv

_LIB = None
_MOD = None
_TRIED = False
_BACKEND = "python"


def backend() -> str:
    _load()
    return _BACKEND


def isa() -> str:
    _load()
    if _MOD is not None:
        return str(_MOD.isa())
    if _LIB is not None and hasattr(_LIB, "packed_isa_name"):
        _LIB.packed_isa_name.restype = ctypes.c_char_p
        raw = _LIB.packed_isa_name()
        return raw.decode() if raw else "native"
    return "python"


def gemv(inputs: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict) -> torch.Tensor:
    """``inputs @ W.T`` for a packed int4 or int8 matrix on CPU."""
    flat = inputs.detach().reshape(-1, inputs.shape[-1]).contiguous()
    _load()
    if flat.device.type != "cpu" or (_MOD is None and _LIB is None):
        return reference_gemv(flat, packed, scale, meta)
    if _MOD is not None:
        return _call_module(flat, packed, scale, meta)
    return _call_ctypes(flat, packed, scale, meta)


def _call_module(flat, packed, scale, meta):
    if int(meta["bits"]) == 4:
        group, scales, zeros = _split_scale(scale, meta)
        return _MOD.int4(flat, packed, scales, zeros, group)
    scales = scale.detach().float().contiguous().reshape(-1)
    return _MOD.int8(flat, packed, scales)


def _call_ctypes(flat, packed, scale, meta):
    x = flat.float().contiguous()
    batch = int(x.shape[0])
    cols = int(meta["shape"][1])
    rows = int(packed.shape[0])
    y = torch.empty(batch, rows, dtype=torch.float32)
    if int(meta["bits"]) == 4:
        blob = packed.detach().contiguous().view(torch.uint8)
        group, scales, zeros = _split_scale(scale, meta)
        _LIB.packed_int4_gemv(
            _ptr(x, ctypes.c_float),
            _ptr(blob, ctypes.c_uint8),
            _ptr(scales, ctypes.c_float),
            _ptr(zeros, ctypes.c_float) if group else None,
            _ptr(y, ctypes.c_float),
            batch, rows, cols, int(blob.shape[-1]), group,
        )
    else:
        blob = packed.detach().contiguous().view(torch.int8)
        scales = scale.detach().float().contiguous().reshape(-1)
        _LIB.packed_int8_gemv(
            _ptr(x, ctypes.c_float),
            _ptr(blob, ctypes.c_int8),
            _ptr(scales, ctypes.c_float),
            _ptr(y, ctypes.c_float),
            batch, rows, cols,
        )
    return y


def _split_scale(scale, meta):
    if meta.get("zero"):
        pair = scale.detach().float().contiguous()
        return int(meta["group"]), pair[..., 0].contiguous(), pair[..., 1].contiguous()
    return 0, scale.detach().float().contiguous().reshape(-1), torch.empty(0)


def _ptr(tensor: torch.Tensor, ctype):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctype))


def _load():
    global _LIB, _MOD, _TRIED, _BACKEND
    if _TRIED:
        return
    _TRIED = True
    if os.environ.get("FLOWLLM_NO_NATIVE"):
        return
    if _load_extension():
        return
    _load_ctypes()


def _source() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "packed_gemv.cpp"


def _load_extension() -> bool:
    global _MOD, _BACKEND
    source = _source()
    if not source.is_file():
        return False
    try:
        from torch.utils.cpp_extension import load
    except Exception:
        return False
    local_bin = str(Path.home() / ".local" / "bin")
    os.environ["PATH"] = local_bin + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("g++") and not os.environ.get("CXX"):
        os.environ["CXX"] = "g++"
    # Torch's extension build already selects C++20. Forcing 17 makes
    # current PyTorch headers refuse to compile.
    flags = ["-O3", "-DFLOWLLM_PYBIND"]
    for extra in (["-fopenmp"], []):
        try:
            _MOD = load(
                name="flowllm_packed_gemv",
                sources=[str(source)],
                extra_cflags=flags + extra,
                extra_ldflags=extra,
                verbose=False,
            )
            _BACKEND = "cpp_extension"
            return True
        except Exception:
            _MOD = None
    return False


def _load_ctypes() -> bool:
    global _LIB, _BACKEND
    source = _source()
    if not source.is_file():
        return False
    cache = Path(os.environ.get("FLOWLLM_CACHE", Path.home() / ".cache" / "flowllm"))
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / "packed_gemv.so"
    plain = ["-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(so)]
    attempts = [
        ["g++", "-fopenmp", *plain],
        ["g++", *plain],
        ["clang++", *plain],
    ]
    for attempt in attempts:
        try:
            subprocess.check_call(attempt, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            continue
        try:
            lib = ctypes.CDLL(str(so))
        except OSError:
            continue
        lib.packed_int4_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.packed_int8_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _LIB = lib
        _BACKEND = "ctypes"
        return True
    return False
