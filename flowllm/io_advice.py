"""Advise the kernel that shard reads are sequential.

safetensors already mmaps the file. On Linux, posix_fadvise(SEQUENTIAL)
tells the readahead policy what we are about to do. O_DIRECT is not used:
it rejects unaligned hub files and bypasses the page cache that makes a
warm streaming run fast. The function returns False where the call does
not exist, so callers can record that nothing changed.
"""

from __future__ import annotations

import os
from pathlib import Path


def advise_sequential(path: Path) -> bool:
    advice = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
    fadvise = getattr(os, "posix_fadvise", None)
    if advice is None or fadvise is None:
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fadvise(fd, 0, 0, advice)
    except OSError:
        return False
    finally:
        os.close(fd)
    return True
