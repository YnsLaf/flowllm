"""Read prepared shards. Files are mmap-friendly safetensors."""

from __future__ import annotations

import threading
from pathlib import Path

import torch
from safetensors import safe_open

from .io_advice import advise_sequential
from .manifest import Manifest, Shard
from .quant import SCALE_SUFFIX, logical_tensor, read_quant_metadata


class ShardStore:
    """Load a shard's logical (dequantized) tensors, and count the reads."""

    def __init__(self, directory: Path, manifest: Manifest):
        self.directory = Path(directory)
        self.manifest = manifest
        self._lock = threading.Lock()
        self.loads = 0
        self.bytes_read = 0

    def reset_counters(self) -> None:
        with self._lock:
            self.loads = 0
            self.bytes_read = 0

    def load(
        self,
        name: str,
        skip_neuron_rows: bool = True,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        shard = self.manifest.shard(name)
        path = self.directory / shard.file
        advise_sequential(path)
        tensors = read_shard(path, skip_neuron_rows=skip_neuron_rows, dtype=dtype)
        with self._lock:
            self.loads += 1
            self.bytes_read += shard.numel * _element_size(self.manifest.storage_dtype)
        return tensors

    def open_rows(self, name: str) -> "RowReader":
        shard = self.manifest.shard(name)
        return RowReader(self.directory / shard.file, self)


def read_shard(
    path: Path,
    skip_neuron_rows: bool = False,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = read_quant_metadata(handle.metadata())
        out: dict[str, torch.Tensor] = {}
        for key in handle.keys():
            if key.endswith(SCALE_SUFFIX):
                continue
            if skip_neuron_rows and key.endswith(".neuron_rows"):
                continue
            out[key] = logical_tensor(handle, key, meta, dtype=dtype)
        return out


def read_raw(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Packed tensors plus the quant metadata. No dequantization."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = read_quant_metadata(handle.metadata())
        tensors = {
            key: handle.get_tensor(key)
            for key in handle.keys()
            if not key.endswith(".neuron_rows")
        }
    return tensors, meta


class RowReader:
    """Keep one shard open and read row ranges out of its matrices.

    Gate, up, and the transposed down-projection are stored neuron-major, so
    a bundle is one contiguous read rather than a gather across the file.
    """

    def __init__(self, path: Path, store: ShardStore | None = None):
        self.path = Path(path)
        self.store = store
        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        self.quant = read_quant_metadata(self._handle.metadata())
        self.reads = 0

    def rows(self, key: str, start: int, end: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        tensor = logical_tensor(self._handle, key, self.quant, rows=slice(start, end), dtype=dtype)
        self.reads += 1
        if self.store is not None:
            with self.store._lock:
                self.store.loads += 1
                self.store.bytes_read += tensor.numel() * tensor.element_size()
        return tensor

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            handle.__exit__(None, None, None)

    def __enter__(self) -> "RowReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _element_size(dtype_name: str) -> int:
    return {"float32": 4, "float16": 2, "bfloat16": 2}.get(dtype_name, 2)


def layer_shard_for_index(manifest: Manifest, layer: int) -> Shard:
    name = f"layer_{layer:03d}"
    return manifest.shard(name)
