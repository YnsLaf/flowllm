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
import time

import torch
import torch.nn.functional as F

from .mps_gemv import gemv as mps_gemv
from .native import gemv as cpu_gemv
from .profile_clock import add_time, sync_device
from .quant import SCALE_SUFFIX, dequantize_tensor

_CUDA = None
_CUDA_TRIED = False


def int_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    meta: dict,
    bias=None,
    mode: str | None = None,
) -> torch.Tensor:
    """y = x @ W.T [+ bias] for a packed weight.

    ``mode`` is chosen once per shape at load. ``shader`` is used only after
    it matched dequantize + matmul on this device. ``dequant`` is the fallback.
    """
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    out = _dispatch(flat, packed, scale, meta, mode)
    if bias is not None:
        out = out + bias.to(device=out.device, dtype=out.dtype)
    return out.reshape(*shape[:-1], out.shape[-1]).to(dtype=x.dtype)


def _dispatch(
    flat: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    meta: dict,
    mode: str | None = None,
) -> torch.Tensor:
    # Prefill is wide enough that a GEMM wins. Decode stays packed only
    # when this shape's shader matched the MPS reference at load.
    if flat.shape[0] > 48 or mode == "dequant":
        return _dequant_linear(flat, packed, scale, meta)
    if flat.device.type == "mps":
        # The shader is opt-in. Load time sets mode to "shader" only after
        # the same gemv matched dequantize + matmul for this shape.
        if mode != "shader":
            return _dequant_linear(flat, packed, scale, meta)
        started = time.perf_counter()
        flat_d, packed_d, scale_d = _resident(flat, packed, scale)
        if packed_d.data_ptr() != packed.data_ptr():
            sync_device(flat_d.device)
        add_time("copy", time.perf_counter() - started)
        started = time.perf_counter()
        got = mps_gemv(flat_d, packed_d, scale_d, meta)
        sync_device(flat_d.device)
        add_time("matmul", time.perf_counter() - started)
        if got is not None:
            return got
        return _dequant_linear(flat_d, packed_d, scale_d, meta)
    if flat.device.type == "cuda":
        got = _cuda_gemv(flat, packed, scale, meta)
        if got is not None:
            return got
        return _dequant_linear(flat, packed, scale, meta)
    started = time.perf_counter()
    out = cpu_gemv(flat, packed, scale, meta)
    add_time("matmul", time.perf_counter() - started)
    return out


def _resident(flat, packed, scale):
    """Skip the copy when the packed matrix is already on the compute device."""
    device = flat.device
    if packed.device == device and scale.device == device and flat.is_contiguous():
        return flat, packed, scale
    return (
        flat if flat.device == device else flat.to(device),
        packed if packed.device == device else packed.to(device).contiguous(),
        scale if scale.device == device else scale.to(device),
    )


def _to(flat, packed, scale, device):
    return flat.to(device), packed.to(device), scale.to(device)


def _dequant_linear(flat, packed, scale, meta):
    dtype = flat.dtype if flat.is_floating_point() else torch.float32
    started = time.perf_counter()
    weight = dequantize_tensor(packed, scale, meta, dtype=dtype)
    weight = weight.to(device=flat.device, dtype=dtype).contiguous()
    sync_device(flat.device)
    add_time("dequant", time.perf_counter() - started)
    started = time.perf_counter()
    out = F.linear(flat.to(dtype=dtype).contiguous(), weight)
    sync_device(flat.device)
    add_time("matmul", time.perf_counter() - started)
    return out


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


def bind_packed_weights(root: torch.nn.Module, tensors: dict, meta: dict, mode: str = "shader") -> list:
    """Point quantized Linear modules at the packed matmul. Returns undo pairs."""
    restores = []
    for key, info in meta.items():
        if not key.endswith(".weight"):
            continue
        parent, name = _lookup(root, key)
        if name != "weight" or not isinstance(parent, torch.nn.Linear):
            continue
        restores.extend(_bind_one(parent, tensors[key], tensors[key + SCALE_SUFFIX], info, mode))
    return restores


def apply_quantized_shard(model, tensors: dict, meta: dict, device, dtype, resident: bool, gate=None):
    """Install one quantized shard.

    Each matrix is checked once. A shader that does not match dequantize +
    matmul on this device is not installed. A small resident matrix whose
    matmul is faster is expanded once. Everything else stays packed.
    """
    from .weights import assign_tensors

    plain = {
        key: value
        for key, value in tensors.items()
        if key not in meta and not key.endswith("__scale") and not key.endswith(".neuron_rows")
    }
    written = assign_tensors(model, plain, device, dtype)
    expanded = {}
    restores = []
    for key, info in meta.items():
        if not key.endswith(".weight"):
            continue
        parent, name = _lookup(model, key)
        if name != "weight" or not isinstance(parent, torch.nn.Linear):
            continue
        packed = tensors[key]
        scale = tensors[key + SCALE_SUFFIX]
        if device.type == "mps" and gate is not None:
            mode = gate.choose(packed, scale, info, dtype, device, resident)
        elif device.type == "cpu":
            mode = "shader"
        else:
            mode = "dequant"
        if mode == "expand":
            expanded[key] = dequantize_tensor(packed, scale, info, dtype=dtype)
            continue
        restores.extend(_bind_one(parent, packed, scale, info, mode))
    if expanded:
        written.extend(assign_tensors(model, expanded, device, dtype))
    return restores, written


def _bind_one(parent, packed, scale, info, mode: str) -> list:
    previous = parent.forward

    def forward(x, packed=packed, scale=scale, info=info, parent=parent, mode=mode):
        return int_linear(x, packed, scale, info, parent.bias, mode=mode)

    parent.forward = forward
    return [(parent, previous)]


def _lookup(root, key: str):
    module = root
    parts = key.split(".")
    for part in parts[:-1]:
        module = getattr(module, part)
    return module, parts[-1]
