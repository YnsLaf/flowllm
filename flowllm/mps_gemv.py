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


# One launch per tile. A single grid over a 152064-row head left the tail
# uninitialized on device (those rows are NaNs). The tile is the first
# buffer, so the grid only has to cover the tile.
_TILE = 4096

# Dequant-once is faster than the shader for the small resident shapes, and
# it is the only correct path when the shader fails. Expanding a 7B MLP
# would turn a 4.6 GB model back into bf16, so only small matrices and the
# 0.5B tied head are allowed to expand. The total cap keeps a second model
# in the same process from pinning both.
EXPAND_SMALL = 16 * 1024 * 1024
EXPAND_MATRIX = 280 * 1024 * 1024
EXPAND_TOTAL = 1200 * 1024 * 1024


def generation_cases() -> list[dict]:
    """Shapes and dtypes decode actually multiplies. mps-check runs these."""
    bf16 = "bfloat16"
    return [
        {"name": "int8 signed", "bits": 8, "rows": 64, "cols": 128, "dtype": bf16},
        {"name": "int4 grouped", "bits": 4, "rows": 64, "cols": 256, "dtype": bf16},
        {"name": "tall int8", "bits": 8, "rows": 192, "cols": 64, "dtype": bf16},
        {"name": "tall int4", "bits": 4, "rows": 320, "cols": 128, "dtype": bf16},
        {"name": "7b square", "bits": 8, "rows": 3584, "cols": 3584, "dtype": bf16},
        {"name": "7b mlp up", "bits": 8, "rows": 18944, "cols": 3584, "dtype": bf16},
        {"name": "7b mlp down", "bits": 8, "rows": 3584, "cols": 18944, "dtype": bf16},
        {"name": "7b lm head", "bits": 8, "rows": 152064, "cols": 3584, "dtype": bf16},
        {"name": "7b mlp up int4", "bits": 4, "rows": 18944, "cols": 3584, "dtype": bf16},
        {"name": "7b square int4", "bits": 4, "rows": 3584, "cols": 3584, "dtype": bf16},
    ]


def matches(reference: torch.Tensor, candidate: torch.Tensor | None, atol: float = 2e-2, rtol: float = 2e-2) -> tuple[bool, float]:
    """True when every row agrees with dequantize + matmul."""
    if candidate is None:
        return False, float("inf")
    ref = reference.detach().float().cpu()
    got = candidate.detach().float().cpu()
    if ref.shape != got.shape:
        return False, float("inf")
    if not torch.isfinite(ref).all() or not torch.isfinite(got).all():
        return False, float("inf")
    err = (got - ref).abs()
    worst = float(err.max())
    ok = bool((err <= (atol + rtol * ref.abs())).all())
    return ok, worst


def can_expand(rows: int, cols: int, itemsize: int, used: int) -> bool:
    need = int(rows) * int(cols) * int(itemsize)
    if need > EXPAND_MATRIX or used + need > EXPAND_TOTAL:
        return False
    # The tied head is one matrix. A 0.5B head fits; a 7B head does not.
    if rows > 100_000:
        return True
    return need <= EXPAND_SMALL


def decide(
    ok: bool,
    shader_s: float,
    gemm_s: float,
    rows: int,
    cols: int,
    itemsize: int,
    used: int,
    resident: bool,
) -> tuple[str, int]:
    """Pick shader, expand-once, or dequant-every-call.

    A shader that fails the numerical check is never used. A correct shader
    that is slower than matmul is replaced only when the bf16 matrix is
    small enough to keep. A big correct shader stays, because expanding it
    would blow the pin budget.
    """
    if ok and shader_s <= gemm_s * 1.05:
        return "shader", used
    if resident and can_expand(rows, cols, itemsize, used):
        return "expand", used + rows * cols * itemsize
    if ok:
        return "shader", used
    return "dequant", used


class Gate:
    """One numerical check and one timing per shape, for one loaded model."""

    def __init__(self):
        self.used = 0
        self.cache: dict[tuple, str] = {}

    def choose(self, packed, scale, meta: dict, dtype, device, resident: bool) -> str:
        rows = int(packed.shape[0])
        cols = int(meta["shape"][1])
        key = (int(meta["bits"]), rows, cols, str(dtype), bool(resident))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        mode, self.used = measure_path(packed, scale, meta, dtype, device, resident, self.used)
        self.cache[key] = mode
        return mode


def measure_path(packed, scale, meta, dtype, device, resident: bool, used: int) -> tuple[str, int]:
    """Compare the shader to dequantize + matmul on ``device`` for this shape."""
    rows = int(packed.shape[0])
    cols = int(meta["shape"][1])
    itemsize = torch.empty((), dtype=dtype).element_size()
    try:
        activation = _activation(cols, dtype, device)
        reference = _reference(activation, packed, scale, meta, device)
        got = gemv(activation, packed, scale, meta)
        ok, _err = matches(reference, got)
        shader_s, gemm_s = 1.0, 0.0
        if ok:
            shader_s = _elapsed(lambda: gemv(activation, packed, scale, meta), device)
            weight = _weight(packed, scale, meta, dtype, device)
            sample = activation.to(dtype=dtype)
            if resident:
                gemm_s = _elapsed(lambda: torch.nn.functional.linear(sample, weight), device)
            else:
                gemm_s = _elapsed(
                    lambda: torch.nn.functional.linear(sample, _weight(packed, scale, meta, dtype, device)),
                    device,
                )
    except Exception:
        ok, shader_s, gemm_s = False, 1.0, 0.0
    return decide(ok, shader_s, gemm_s, rows, cols, itemsize, used, resident)


def _activation(cols: int, dtype, device) -> torch.Tensor:
    # Residual streams sit around magnitude 1, not 1e-6 and not 1e4.
    cpu = torch.Generator(device="cpu")
    cpu.manual_seed(0)
    values = torch.randn(1, cols, generator=cpu) * 2.5
    return values.to(device=device, dtype=dtype)


def _weight(packed, scale, meta, dtype, device) -> torch.Tensor:
    from .quant import dequantize_tensor

    return dequantize_tensor(packed, scale, meta, dtype=dtype).to(device=device, dtype=dtype)


def _reference(activation, packed, scale, meta, device) -> torch.Tensor:
    """dequantize + matmul on the same device the shader just used."""
    weight = _weight(packed, scale, meta, torch.float32, device)
    return torch.nn.functional.linear(activation.float(), weight)


def _elapsed(fn, device, repeats: int = 2) -> float:
    from .profile_clock import sync_device

    fn()
    sync_device(device)
    import time

    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync_device(device)
    return (time.perf_counter() - started) / repeats


def check() -> dict:
    """Run the shader on the shapes generation uses, against MPS matmul.

    ``skipped`` means this process has no MPS device. A pass on a 64x128
    int4 matrix is not a pass: that is the case that stayed green while
    7B generation was garbage.
    """
    if not available():
        return {"status": "skipped", "reason": "MPS is not available in this process."}
    from .quant import quantize_tensor

    device = torch.device("mps")
    rows_out = []
    worst = 0.0
    failed = []
    for case in generation_cases():
        dtype = getattr(torch, case["dtype"])
        generator = torch.Generator(device="cpu")
        generator.manual_seed(case["rows"] + case["cols"] + case["bits"])
        weight = torch.randn(case["rows"], case["cols"], generator=generator)
        weight[0, 0] = -2.5
        weight[0, 1] = 2.5
        scheme = "int8" if case["bits"] == 8 else "int4"
        packed, scale, meta = quantize_tensor(weight, scheme)
        meta = dict(meta)
        meta["scale"] = "scale"
        activation = _activation(case["cols"], dtype, device)
        try:
            reference = _reference(activation, packed.to(device), scale.to(device), meta, device)
            got = gemv(activation, packed.to(device), scale.to(device), meta)
            ok, err = matches(reference, got)
        except Exception as exc:
            ok, err = False, float("inf")
            rows_out.append({
                "name": case["name"],
                "bits": case["bits"],
                "rows": case["rows"],
                "cols": case["cols"],
                "dtype": case["dtype"],
                "status": "failed",
                "max_abs_error": None,
                "reason": f"{type(exc).__name__}: {exc}",
            })
            failed.append(case["name"])
            continue
        if err != float("inf"):
            worst = max(worst, err)
        entry = {
            "name": case["name"],
            "bits": case["bits"],
            "rows": case["rows"],
            "cols": case["cols"],
            "dtype": case["dtype"],
            "status": "ok" if ok else "failed",
            "max_abs_error": None if err == float("inf") else err,
            "min_code": int(packed.min()),
        }
        if not ok:
            entry["reason"] = "Metal result does not match dequantize + matmul on MPS."
            failed.append(case["name"])
        rows_out.append(entry)
        del weight, packed, scale, activation, reference, got
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    payload = {
        "status": "failed" if failed else "ok",
        "cases": rows_out,
        "max_abs_error": worst,
        "rows": rows_out[0]["rows"] if rows_out else 0,
        "group": 128,
    }
    if failed:
        payload["reason"] = "shader failed: " + ", ".join(failed)
    return payload


def gemv(inputs: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict) -> torch.Tensor | None:
    """Run one decode step on MPS. ``None`` means the shader is not usable."""
    lib = _library()
    if lib is None:
        return None
    flat = inputs.reshape(-1, inputs.shape[-1]).float().contiguous()
    rows = int(packed.shape[0])
    cols = int(meta["shape"][1])
    outs = []
    if int(meta["bits"]) == 4 and meta.get("zero"):
        pair = scale.float().contiguous()
        scales = pair[..., 0].contiguous()
        zeros = pair[..., 1].contiguous()
        blob = packed.contiguous().view(torch.uint8)
        group = int(meta["group"])
        n_groups = int(scales.shape[-1])
        packed_cols = int(blob.shape[-1])
        for batch in range(flat.shape[0]):
            pieces = []
            for start in range(0, rows, _TILE):
                stop = min(rows, start + _TILE)
                y = torch.zeros(stop - start, device=flat.device, dtype=torch.float32)
                lib.int4_gemv(
                    y,
                    flat[batch],
                    blob[start:stop].contiguous(),
                    scales[start:stop].contiguous(),
                    zeros[start:stop].contiguous(),
                    int(stop - start),
                    cols,
                    packed_cols,
                    group,
                    n_groups,
                )
                pieces.append(y)
            outs.append(torch.cat(pieces, dim=0))
        return torch.stack(outs, dim=0)
    if int(meta["bits"]) == 8:
        blob = packed.contiguous().view(torch.int8)
        scales = scale.float().contiguous().reshape(-1)
        for batch in range(flat.shape[0]):
            pieces = []
            for start in range(0, rows, _TILE):
                stop = min(rows, start + _TILE)
                y = torch.zeros(stop - start, device=flat.device, dtype=torch.float32)
                lib.int8_gemv(
                    y,
                    flat[batch],
                    blob[start:stop].contiguous(),
                    scales[start:stop].contiguous(),
                    int(stop - start),
                    cols,
                )
                pieces.append(y)
            outs.append(torch.cat(pieces, dim=0))
        return torch.stack(outs, dim=0)
    return None
