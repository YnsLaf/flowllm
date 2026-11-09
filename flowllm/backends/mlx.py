"""Apple Silicon backend slot.

MLX is not imported here. This module only reports whether it can be used,
so a later backend can plug in without pretending a Linux run measured it.
"""

from __future__ import annotations


def available() -> bool:
    try:
        import mlx.core  # noqa: F401
    except Exception:
        return False
    return True


def status() -> str:
    if available():
        return "MLX is installed. FlowLLM does not dispatch to it yet."
    return (
        "MLX is not installed. On Apple Silicon it is the natural matmul "
        "backend; this build keeps the torch MPS path and leaves the hook empty."
    )
