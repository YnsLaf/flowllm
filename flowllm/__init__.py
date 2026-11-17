"""FlowLLM – stream Hugging Face models from disk, and keep what fits."""

__version__ = "0.1.0"

__all__ = ["FlowLLM", "Generation", "prepare", "__version__"]


def __getattr__(name: str):
    if name in {"FlowLLM", "Generation"}:
        from .engine import FlowLLM, Generation

        return {"FlowLLM": FlowLLM, "Generation": Generation}[name]
    if name == "prepare":
        from .prepare import prepare

        return prepare
    raise AttributeError(name)
