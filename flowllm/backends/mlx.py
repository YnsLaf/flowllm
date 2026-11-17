"""Availability check for the Apple Silicon MLX dispatch modules.

The actual MLX sessions live in :mod:`flowllm.backends.mlx_stream` and
:mod:`flowllm.backends.mlx_experts` to keep this probe lightweight.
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
        return "MLX is installed. FlowLLM can dispatch MLX model folders through mlx_stream."
    return (
        "MLX is not installed. On Apple Silicon, install flowllm[mlx] to run MLX model folders."
    )
