"""Run a mixture-of-experts MLX model larger than memory by caching its experts.

A dense 32B reads every weight for every token, so streaming it is bound by
the SSD: 18.4 GB per pass. A mixture-of-experts model such as
Qwen3-30B-A3B has the same size on disk, but each token only runs 8 of the
128 experts in each layer, about 3B of the 30B parameters. Most of what a
token needs is a small part of the file, and the same experts come back
token after token.

So this module keeps everything except the experts resident (attention,
norms, router, embeddings: under 1 GB), and gives each MoE layer a fixed
cache of expert slots on the GPU. Before a layer runs, its router has
already picked the experts; the ones not in the cache are read from the SSD
straight into free slots, past the page cache, and the layer runs on the
slots with its expert ids remapped. The least recently used expert gives up
its slot.

TinyGiant (github.com/jerryjokesalot/tinygiant) showed the idea on the CPU
with GGUF files and a calibrated, pinned hot set. Here it runs on the GPU
inside mlx-lm, and the cache fills from use instead of from a calibration
pass.
"""

from __future__ import annotations

import fcntl
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .mlx_stream import _DTYPES, F_NOCACHE, TensorSpan, read_index

SWITCH = ".switch_mlp."
# Parallel SSD reads for missing experts. One expert is nine slices of up to
# 0.8 MB; one read at a time leaves the SSD mostly idle.
READ_WORKERS = 8


@dataclass(frozen=True)
class ExpertTensor:
    """One stacked expert tensor: ``num_experts`` equal slices, back to back in the file."""

    name: str
    span: TensorSpan

    @property
    def num_experts(self) -> int:
        return self.span.shape[0]

    @property
    def expert_bytes(self) -> int:
        return (self.span.end - self.span.start) // self.num_experts

    def offset(self, expert: int) -> int:
        return self.span.start + expert * self.expert_bytes


def expert_groups(index: dict[str, TensorSpan]) -> dict[str, list[ExpertTensor]]:
    """The stacked expert tensors of each MoE layer, keyed by the switch module's prefix.

    ``model.layers.3.mlp.switch_mlp.up_proj.weight`` belongs to
    ``model.layers.3.mlp.switch_mlp.``. Every tensor under that prefix is
    stacked along the first axis, one slice per expert.
    """
    groups: dict[str, list[ExpertTensor]] = {}
    for name in sorted(index):
        if SWITCH in name:
            prefix = name[: name.index(SWITCH) + len(SWITCH)]
            groups.setdefault(prefix, []).append(ExpertTensor(name, index[name]))
    return groups


def expert_bytes(group: list[ExpertTensor]) -> int:
    """Bytes one expert takes across all of a layer's stacked tensors."""
    return sum(tensor.expert_bytes for tensor in group)


def slots_per_layer(budget_bytes: int, groups: dict[str, list[ExpertTensor]], minimum: int) -> int:
    """How many experts each MoE layer can keep, sharing ``budget_bytes`` equally."""
    if not groups:
        return 0
    largest = max(expert_bytes(group) for group in groups.values())
    experts = min(group[0].num_experts for group in groups.values())
    slots = budget_bytes // (largest * len(groups))
    return int(max(minimum, min(experts, slots)))


class ExpertReader:
    """Reads expert slices past the page cache, many at once.

    One expert is several small slices (a weight and its scales and biases
    for each projection), well under a megabyte each. One request at a time
    leaves most of the SSD idle, so the reads go out in parallel.
    """

    def __init__(self, workers: int = READ_WORKERS):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flowllm-expert-read")
        self._fds: dict[str, int] = {}

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            self._fds[path] = fd
        return fd

    def read(self, requests: list[tuple[str, int, memoryview]]) -> int:
        """Fill each ``(file, offset, view)``; returns the bytes read."""
        jobs = [self._pool.submit(_pread_all, self._fd(path), offset, view) for path, offset, view in requests]
        for job in jobs:
            job.result()
        return sum(len(view) for _path, _offset, view in requests)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def _pread_all(fd: int, offset: int, view: memoryview) -> None:
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise OSError(f"short read at {offset + done}")
        done += got


class ExpertCache:
    """A fixed set of expert slots for one MoE layer, filled on demand.

    Each stacked tensor gets a GPU array with ``slots`` experts instead of
    all of them. The arrays are allocated once and written in place through
    numpy, so caching never allocates. ``ensure`` brings a set of experts in
    and returns the slot of every expert id.
    """

    def __init__(self, group: list[ExpertTensor], slots: int, reader: ExpertReader):
        import mlx.core as mx
        import numpy as np

        self.group = group
        self.slots = slots
        self.reader = reader
        self.num_experts = group[0].num_experts
        self.slot_of = np.full(self.num_experts, -1, dtype=np.int64)
        self.expert_in = [-1] * slots
        self._lru: OrderedDict[int, None] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0
        backing = {tensor.name: mx.zeros((slots * tensor.expert_bytes,), dtype=mx.uint8) for tensor in group}
        mx.eval(list(backing.values()))
        self._views = {name: memoryview(np.array(array, copy=False)) for name, array in backing.items()}
        # The arrays mlx-lm computes with: the same memory, typed and shaped
        # like the original tensors but with ``slots`` experts.
        self.arrays = {
            tensor.name: backing[tensor.name]
            .view(getattr(mx, _DTYPES[tensor.span.dtype]))
            .reshape((slots, *tensor.span.shape[1:]))
            for tensor in group
        }
        mx.eval(list(self.arrays.values()))
        self._backing = backing

    def ensure(self, experts) -> "object":
        """Load ``experts`` (at most ``slots`` distinct ids) and return the slot table.

        Experts already cached are not read again. Only experts outside
        ``experts`` are evicted, least recently used first.
        """
        wanted = [int(expert) for expert in experts]
        if len(set(wanted)) > self.slots:
            raise ValueError(f"{len(set(wanted))} experts do not fit in {self.slots} slots")
        keep = set(wanted)
        missing = []
        for expert in wanted:
            if self.slot_of[expert] >= 0:
                self.hits += 1
                self._lru.move_to_end(expert)
            elif expert not in missing:
                missing.append(expert)
        self.misses += len(missing)
        if missing:
            requests = []
            for expert in missing:
                slot = self._free_slot(keep)
                self.slot_of[expert] = slot
                self.expert_in[slot] = expert
                self._lru[expert] = None
                for tensor in self.group:
                    size = tensor.expert_bytes
                    view = self._views[tensor.name][slot * size : (slot + 1) * size]
                    requests.append((tensor.span.file, tensor.offset(expert), view))
            self.bytes_read += self.reader.read(requests)
        return self.slot_of

    def _free_slot(self, keep: set[int]) -> int:
        for slot, expert in enumerate(self.expert_in):
            if expert < 0:
                return slot
        for expert in self._lru:
            if expert not in keep:
                del self._lru[expert]
                slot = int(self.slot_of[expert])
                self.slot_of[expert] = -1
                self.expert_in[slot] = -1
                return slot
        raise RuntimeError("no slot to evict")


def _streamed_switch_class():
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    class StreamedSwitch(nn.Module):
        """Stands in for a SwitchGLU; runs it on the cached slots.

        The router's choice is evaluated first (that is the one sync per MoE
        layer), the missing experts are read, and the original module runs
        with expert ids replaced by slot ids. When one call needs more
        experts than there are slots, as a long prompt does, the experts go
        through in groups that fit and their outputs are summed.
        """

        def __init__(self, inner, cache: ExpertCache):
            super().__init__()
            self.inner = inner
            self.cache = cache

        def __call__(self, x, indices):
            chosen = np.array(indices)
            needed = np.unique(chosen)
            if len(needed) <= self.cache.slots:
                table = self.cache.ensure(needed)
                return self.inner(x, mx.array(table[chosen].astype(np.uint32)))
            total = None
            for start in range(0, len(needed), self.cache.slots):
                part = needed[start : start + self.cache.slots]
                table = self.cache.ensure(part)
                inside = np.isin(chosen, part)
                local = np.where(inside, table[chosen], 0).astype(np.uint32)
                out = self.inner(x, mx.array(local))
                out = mx.where(mx.array(inside)[..., None], out, mx.zeros_like(out))
                total = out if total is None else total + out
                # The next group may evict these slots, so finish with them now.
                mx.eval(total)
            return total

    return StreamedSwitch


def _module_at(model, dotted: str):
    node = model
    for part in dotted.split("."):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node


def stream_experts(model, index: dict[str, TensorSpan], budget_bytes: int, *, min_slots: int | None = None, workers: int = READ_WORKERS):
    """Swap every SwitchGLU in a lazily loaded mlx-lm ``model`` for a cached one.

    Call before the model's parameters are evaluated, so the experts are
    never loaded whole. ``budget_bytes`` is what the expert caches may use
    together. Returns ``(caches, reader)``.
    """
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    groups = expert_groups(index)
    if not groups:
        raise ValueError("this model has no stacked experts (no switch_mlp tensors)")
    top_k = _top_k(model)
    slots = slots_per_layer(budget_bytes, groups, minimum=min_slots if min_slots is not None else 2 * top_k)
    reader = ExpertReader(workers=workers)
    StreamedSwitch = _streamed_switch_class()
    caches: dict[str, ExpertCache] = {}
    for prefix, group in groups.items():
        owner_path, _, attribute = prefix.rstrip(".").rpartition(".")
        owner = _module_at(model, owner_path)
        inner = getattr(owner, attribute)
        cache = ExpertCache(group, slots, reader)
        local = [(tensor.name[len(prefix):], cache.arrays[tensor.name]) for tensor in group]
        inner.update(tree_unflatten(local))
        setattr(owner, attribute, StreamedSwitch(inner, cache))
        caches[prefix] = cache
    mx.eval(model.parameters())
    return caches, reader


def _top_k(model) -> int:
    args = getattr(model, "args", None)
    for name in ("num_experts_per_tok", "top_k", "moe_top_k", "num_experts_per_token"):
        value = getattr(args, name, None)
        if value:
            return int(value)
    return 8


def resident_bytes(index: dict[str, TensorSpan]) -> int:
    """Bytes of everything that stays in memory: all tensors except the experts."""
    return sum(span.end - span.start for name, span in index.items() if SWITCH not in name)


def is_moe(model_dir: str | Path) -> bool:
    return bool(expert_groups(read_index(model_dir)))


def load_expert_streamed(model_dir: str | Path, budget_bytes: int, *, min_slots: int | None = None, workers: int = READ_WORKERS):
    """An mlx-lm MoE model whose experts are cached and read on demand.

    ``budget_bytes`` covers the resident weights and the expert caches.
    Returns ``(model, tokenizer, info)``.
    """
    from mlx_lm.utils import load_model, load_tokenizer

    model_dir = Path(model_dir)
    index = read_index(model_dir)
    model, _config = load_model(model_dir, lazy=True)
    tokenizer = load_tokenizer(model_dir)
    experts_budget = max(0, budget_bytes - resident_bytes(index))
    caches, reader = stream_experts(model, index, experts_budget, min_slots=min_slots, workers=workers)
    first = next(iter(caches.values()))
    info = {
        "moe_layers": len(caches),
        "experts": first.num_experts,
        "slots": first.slots,
        "expert_bytes": expert_bytes(first.group),
        "caches": caches,
        "reader": reader,
    }
    return model, tokenizer, info


def cache_stats(caches: dict[str, ExpertCache]) -> dict:
    hits = sum(cache.hits for cache in caches.values())
    misses = sum(cache.misses for cache in caches.values())
    return {
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / (hits + misses), 4) if hits + misses else None,
        "bytes_read": sum(cache.bytes_read for cache in caches.values()),
    }
