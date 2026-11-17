"""User-facing failures with short, actionable hints."""

from __future__ import annotations


class FlowLLMError(Exception):
    def __init__(self, message: str, hint: str = "", exit_code: int = 2) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.exit_code = exit_code


class BackendMissing(FlowLLMError):
    pass


class ModelNotFound(FlowLLMError):
    pass


class NotEnoughMemory(FlowLLMError):
    pass


class NotEnoughDisk(FlowLLMError):
    pass


class UnsupportedArchitecture(FlowLLMError):
    pass


class DownloadFailed(FlowLLMError):
    pass


def translate(exc: Exception) -> FlowLLMError | None:
    if isinstance(exc, FlowLLMError):
        return exc
    if isinstance(exc, FileNotFoundError):
        return ModelNotFound(str(exc), "Check the model path or run flowllm models.")
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return DownloadFailed("could not reach the model server", "Check your connection and try again.")
    if isinstance(exc, ImportError):
        return BackendMissing(str(exc), "Install the matching extra, for example: pip install 'flowllm[mlx]'.")
    return None
