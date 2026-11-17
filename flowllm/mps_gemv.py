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

// One simdgroup (32 lanes) owns one output row. Neighbouring lanes read
// neighbouring weights, so the loads merge. A scalar loop with one thread
// per row strides by K and spends the decode waiting on that stride.
// The grid is threads = rows * 32, rounded up to a whole threadgroup,
// so every simdgroup is complete and simd_sum is uniform inside it.
// signed char: Apple's plain char is unsigned.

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
    uint gid [[thread_position_in_grid]]) {
    uint lane = gid & 31u;
    uint row = gid >> 5;
    float acc = 0.f;
    if (row < (uint)N) {
        device const uchar* bytes = packed + row * (uint)packed_cols;
        for (int g = 0; g < n_groups; ++g) {
            int begin = g * group;
            int end = begin + group;
            if (end > K) end = K;
            float dot = 0.f;
            float sum = 0.f;
            for (int col = begin + (int)lane; col < end; col += 32) {
                uchar v = bytes[col >> 1];
                float code = (col & 1) ? float(v >> 4) : float(v & 15);
                float xv = x[col];
                dot += code * xv;
                sum += xv;
            }
            dot = simd_sum(dot);
            sum = simd_sum(sum);
            if (lane == 0u) {
                int slot = (int)row * n_groups + g;
                acc += scale[slot] * dot + zero[slot] * sum;
            }
        }
    }
    if (lane == 0u && row < (uint)N) y[row] = acc;
}

kernel void int8_gemv(
    device float* y,
    device const float* x,
    device const signed char* packed,
    device const float* scale,
    constant int& N,
    constant int& K,
    uint gid [[thread_position_in_grid]]) {
    uint lane = gid & 31u;
    uint row = gid >> 5;
    float acc = 0.f;
    if (row < (uint)N) {
        device const signed char* w = packed + row * (uint)K;
        for (int col = (int)lane; col < K; col += 32) acc += float(w[col]) * x[col];
    }
    acc = simd_sum(acc);
    if (lane == 0u && row < (uint)N) y[row] = acc * scale[row];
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


# 32 lanes share one row. The threadgroup stays a multiple of that so a
# simd_sum never crosses two rows. The head used to be launched in tiles of
# 4096 because the grid followed whichever tensor was passed first; the
# launch below passes the grid explicitly.
_LANES = 32
_GROUP = 256

# A fresh process times each self-test repeat. MPS moves by a few percent
# between processes, and a shader that merely tied matmul was selected on
# one repeat and dropped on the next. That flip is the int8/int4 spread.
# Keep the shader only when it is clearly ahead of the expanded matmul.
_SHADER_MARGIN = 1.08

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
    is kept when it is clearly faster than matmul. A tie goes to expand for
    a matrix that fits, because a tie was flipping between repeats. A big
    correct shader stays even when it is slower: expanding it would blow
    the pin budget.
    """
    if ok and shader_s * _SHADER_MARGIN < gemm_s:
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
            # Time the call decode actually makes, including the cast back to
            # the activation dtype. gemv() alone hides that launch. Warm both
            # paths first so the shader is not charged for waking the GPU.
            from .qlinear import int_linear

            weight = _weight(packed, scale, meta, dtype, device)
            sample = activation.to(dtype=dtype)

            def shader_fn():
                return int_linear(activation, packed, scale, meta, mode="shader")

            def gemm_fn():
                if resident:
                    return torch.nn.functional.linear(sample, weight)
                fresh = _weight(packed, scale, meta, dtype, device)
                return torch.nn.functional.linear(sample, fresh)

            from .profile_clock import sync_device

            for _ in range(2):
                shader_fn()
                gemm_fn()
            sync_device(device)
            shader_s = _elapsed(shader_fn, device)
            gemm_s = _elapsed(gemm_fn, device)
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


def _elapsed(fn, device, repeats: int = 8) -> float:
    """Mean of a warmed batch. One sync at the end, the way a token runs."""
    from .profile_clock import sync_device

    for _ in range(3):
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


def launch_threads(rows: int, group: int = _GROUP) -> int:
    """Threads for one simdgroup per row, rounded up to a whole threadgroup."""
    group = max(int(group), _LANES)
    need = max(int(rows), 1) * _LANES
    extra = need % group
    if extra:
        need += group - extra
    return need


def _group_for(fn) -> int:
    limit = getattr(fn, "max_threads_per_threadgroup", None)
    if isinstance(limit, int) and 0 < limit < _GROUP:
        return max(_LANES, limit - (limit % _LANES))
    return _GROUP


def _launch(fn, args, rows: int) -> bool:
    """One grid. False means this torch build cannot size the grid itself.

    Falling back to "grid = first tensor" would under-launch: the kernel
    reads the row from ``gid >> 5``, so a grid of N threads only covers
    N/32 rows and the tail stays uninitialized.
    """
    group = _group_for(fn)
    try:
        fn(*args, threads=launch_threads(rows, group), group_size=group)
    except TypeError:
        return False
    return True


def _float_row(flat: torch.Tensor, batch: int) -> torch.Tensor:
    row = flat[batch]
    return row if row.is_contiguous() else row.contiguous()


def gemv(inputs: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, meta: dict) -> torch.Tensor | None:
    """Run one decode step on MPS. ``None`` means the shader is not usable."""
    lib = _library()
    if lib is None:
        return None
    flat = inputs.reshape(-1, inputs.shape[-1])
    if flat.dtype != torch.float32:
        flat = flat.float()
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows = int(packed.shape[0])
    cols = int(meta["shape"][1])
    if int(flat.shape[0]) == 0 or rows <= 0 or cols <= 0:
        return flat.new_zeros(int(flat.shape[0]), max(rows, 0))
    bits = int(meta["bits"])
    if bits == 4 and meta.get("zero"):
        return _int4(lib, flat, packed, scale, meta, rows, cols)
    if bits == 8:
        return _int8(lib, flat, packed, scale, rows, cols)
    return None


def _stack(outs: list[torch.Tensor]) -> torch.Tensor:
    if len(outs) == 1:
        return outs[0].unsqueeze(0)
    return torch.stack(outs, dim=0)


def _int8(lib, flat, packed, scale, rows: int, cols: int) -> torch.Tensor | None:
    blob = packed if packed.dtype == torch.int8 and packed.is_contiguous() else packed.contiguous().view(torch.int8)
    scales = scale.detach()
    if scales.dtype != torch.float32:
        scales = scales.float()
    scales = scales.reshape(-1)
    if not scales.is_contiguous():
        scales = scales.contiguous()
    outs = []
    for batch in range(int(flat.shape[0])):
        y = torch.empty(rows, device=flat.device, dtype=torch.float32)
        if not _launch(lib.int8_gemv, (y, _float_row(flat, batch), blob, scales, rows, cols), rows):
            return None
        outs.append(y)
    return _stack(outs)


def _int4(lib, flat, packed, scale, meta, rows: int, cols: int) -> torch.Tensor | None:
    pair = scale.detach()
    if pair.dtype != torch.float32:
        pair = pair.float()
    if not pair.is_contiguous():
        pair = pair.contiguous()
    scales = pair[..., 0]
    zeros = pair[..., 1]
    if not scales.is_contiguous():
        scales = scales.contiguous()
    if not zeros.is_contiguous():
        zeros = zeros.contiguous()
    blob = packed if packed.dtype == torch.uint8 and packed.is_contiguous() else packed.contiguous().view(torch.uint8)
    group = int(meta["group"])
    n_groups = int(scales.shape[-1])
    packed_cols = int(blob.shape[-1])
    outs = []
    for batch in range(int(flat.shape[0])):
        y = torch.empty(rows, device=flat.device, dtype=torch.float32)
        if not _launch(
            lib.int4_gemv,
            (y, _float_row(flat, batch), blob, scales, zeros, rows, cols, packed_cols, group, n_groups),
            rows,
        ):
            return None
        outs.append(y)
    return _stack(outs)
