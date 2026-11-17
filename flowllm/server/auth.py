"""Bearer check for the local API.

The token is compared as a sha256 digest. ``hmac.compare_digest`` on the
raw strings leaks their length; hashing both sides first makes the
comparison a fixed 32 bytes.
"""

from __future__ import annotations

import hashlib
import hmac


def tokens_match(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    left = hashlib.sha256(provided.encode("utf-8")).digest()
    right = hashlib.sha256(expected.encode("utf-8")).digest()
    return hmac.compare_digest(left, right)


def bearer_token(header: str | None) -> str | None:
    """The credential from ``Authorization``, or None when the scheme is wrong."""
    if not header:
        return None
    scheme, _, rest = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = rest.strip()
    if not token or " " in token:
        return None
    return token


def authorized(header: str | None, expected: str) -> bool:
    token = bearer_token(header)
    if token is None:
        return False
    return tokens_match(token, expected)
