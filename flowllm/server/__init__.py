"""Local HTTP API for the macOS app.

Importing ``flowllm`` does not import this package, and importing this
package does not import Starlette. ``flowllm serve`` loads the ASGI app.
"""

__all__ = ["run"]


def __getattr__(name):
    if name == "run":
        from .serve import run

        return run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
