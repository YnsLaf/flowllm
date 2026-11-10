"""A small local web page for chat, models, benchmarks, and settings.

Standard library only. The page is served on 127.0.0.1 and talks to the
same engine and commands as the CLI, so nothing here changes how a model
runs. Benchmarks run as a separate ``flowllm`` process, and the chat model
is unloaded first, so the page does not hold memory a measurement needs.
"""

from .server import serve

__all__ = ["serve"]
