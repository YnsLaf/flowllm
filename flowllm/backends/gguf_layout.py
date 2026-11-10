"""Where each tensor of a GGUF file sits on disk.

The streamer needs byte ranges, not values: which part of the file holds
block 12, and in which order the blocks follow each other. The header is
parsed directly; no tensor data is read and llama.cpp is not needed.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

from .llamacpp import _read_string, _read_value

_BLOCK = re.compile(r"^blk\.(\d+)\.")
DEFAULT_ALIGNMENT = 32


@dataclass(frozen=True)
class Span:
    """A contiguous byte range of the file."""

    name: str
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


@dataclass
class Layout:
    file_size: int
    data_start: int
    tensors: list[Span]

    def blocks(self) -> list[Span]:
        """One span per transformer block, in block order, from its first to its last byte."""
        ranges: dict[int, list[int]] = {}
        for span in self.tensors:
            match = _BLOCK.match(span.name)
            if not match:
                continue
            index = int(match.group(1))
            low, high = ranges.get(index, [span.start, span.end])
            ranges[index] = [min(low, span.start), max(high, span.end)]
        return [Span(f"blk.{index}", low, high) for index, (low, high) in sorted(ranges.items())]

    def tensor(self, name: str) -> Span | None:
        return next((span for span in self.tensors if span.name == name), None)


def read_layout(path: str | Path) -> Layout:
    """Parse the GGUF header into tensor byte ranges. Raises ValueError on a bad file."""
    path = Path(path)
    with path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = struct.unpack("<I", handle.read(4))[0]
        if version < 2:
            raise ValueError(f"GGUF version {version} is too old")
        n_tensors, n_kv = struct.unpack("<QQ", handle.read(16))
        if n_tensors > 1_000_000 or n_kv > 100_000:
            raise ValueError("GGUF header counts are implausible")
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = _read_string(handle)
            vtype = struct.unpack("<I", handle.read(4))[0]
            value = _read_value(handle, vtype)
            if key == "general.alignment" and isinstance(value, int) and value > 0:
                alignment = value
        entries = []
        for _ in range(n_tensors):
            name = _read_string(handle)
            n_dims = struct.unpack("<I", handle.read(4))[0]
            if n_dims > 8:
                raise ValueError(f"tensor {name} has {n_dims} dimensions")
            handle.read(8 * n_dims)
            handle.read(4)  # ggml type; sizes come from the offsets instead
            offset = struct.unpack("<Q", handle.read(8))[0]
            entries.append((name, offset))
        header_end = handle.tell()
    data_start = -(-header_end // alignment) * alignment
    file_size = path.stat().st_size
    ordered = sorted(entries, key=lambda item: item[1])
    spans = []
    for index, (name, offset) in enumerate(ordered):
        end = ordered[index + 1][1] if index + 1 < len(ordered) else file_size - data_start
        spans.append(Span(name, data_start + offset, data_start + end))
    return Layout(file_size=file_size, data_start=data_start, tensors=spans)
