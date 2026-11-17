"""Server-Sent Events: one JSON object per ``data:`` line.

A comment line (``: keep-alive``) is not an event. Clients that split on
blank lines and read ``data:`` ignore it. It only keeps a quiet stream open.
"""

from __future__ import annotations

import json

KEEPALIVE = b": keep-alive\n\n"


def frame(payload: dict) -> bytes:
    # default= is deliberately absent: a value that is not JSON is a bug,
    # and stringifying it would hide that by inventing a number's stand-in.
    line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return f"data: {line}\n\n".encode("utf-8")


def parse(text: str) -> list[dict]:
    """Events in ``text``. Used by tests and by anything replaying a stream."""
    found = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data: "):
                continue
            found.append(json.loads(line[len("data: ") :]))
    return found
