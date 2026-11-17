"""Errors the local API turns into JSON, not tracebacks."""


class Cancelled(Exception):
    """The client cancelled the work, or the process was killed for that reason."""


class HubError(Exception):
    """The Hugging Face hub could not answer a metadata or download call.

    ``status`` is the HTTP status the API should return. The message is
    safe to show: it does not include credentials.
    """

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status
