"""Run an MLX model larger than memory: keep what fits, stream the rest from the SSD.

llama.cpp reaches its weights through the OS page cache, and on a 16 GB Mac
with a 19.85 GB file one decode pass took about 4 s. Most of that was the
cache evicting and re-reading pages. This engine reads each streamed layer
itself, straight from the SSD with ``F_NOCACHE``, into buffers it owns, one
or two layers ahead of the GPU, and drops them after use.

Measured on the M5 for one Qwen2.5-32B layer at 4 bits (274 MB): 47 ms to
read it this way (5.8 GB/s), 22 ms to hand it to MLX, 2.4 ms to multiply it
for one token and 7.4 ms for nine. The GPU is not the limit; the read is.

The first layers that fit the memory budget stay resident. The model code,
the KV cache and speculative decoding are mlx-lm's; this module only
decides where each layer's weights come from.
"""

from __future__ import annotations

import fcntl
import json
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

F_NOCACHE = 48
_DTYPES = {"U32": "uint32", "F16": "float16", "BF16": "bfloat16", "F32": "float32", "I32": "int32", "U8": "uint8"}


@dataclass(frozen=True)
class TensorSpan:
    file: str
    start: int
    end: int
    dtype: str
    shape: tuple[int, ...]


def read_index(model_dir: str | Path, pattern: str = "model*.safetensors") -> dict[str, TensorSpan]:
    """Byte ranges of every tensor in the safetensors shards matching ``pattern``."""
    index: dict[str, TensorSpan] = {}
    for path in sorted(Path(model_dir).glob(pattern)):
        with path.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
        base = 8 + size
        for name, info in header.items():
            if name == "__metadata__":
                continue
            lo, hi = info["data_offsets"]
            index[name] = TensorSpan(str(path), base + lo, base + hi, info["dtype"], tuple(info["shape"]))
    return index


# Where a stack of layers lives in the checkpoint: ``model.layers.3.`` for
# mlx-lm models, ``transformer_blocks.3.`` or ``encoder.layers.3.`` elsewhere.
LAYERS = "model.layers."


def layer_names(index: dict[str, TensorSpan], layer: int, prefix: str = LAYERS) -> list[str]:
    start = f"{prefix}{layer}."
    return sorted(name for name in index if name.startswith(start))


def layer_bytes(index: dict[str, TensorSpan], layer: int, prefix: str = LAYERS) -> int:
    return sum(index[name].end - index[name].start for name in layer_names(index, layer, prefix))


def read_layer(index: dict[str, TensorSpan], layer: int) -> dict[str, "object"]:
    """One layer's tensors as MLX arrays in fresh memory. Used outside the streaming loop."""
    import mlx.core as mx

    slot = mx.zeros((layer_bytes(index, layer),), dtype=mx.uint8)
    mx.eval(slot)
    return tensor_views(index, slot, read_layer_into(index, layer, slot))


def tensor_views(index: dict[str, TensorSpan], slot, placed: dict[str, int]) -> dict[str, "object"]:
    """MLX arrays for each tensor read into ``slot``.

    Built on the thread that will run the layer: MLX ties an operation to a
    stream of the thread that creates it, and mlx-lm generates on its own.
    """
    import mlx.core as mx

    out = {}
    for name, offset in placed.items():
        span = index[name]
        raw = slot[offset : offset + span.end - span.start]
        out[name] = raw.view(getattr(mx, _DTYPES[span.dtype])).reshape(span.shape)
    return out


def read_layer_into(index: dict[str, TensorSpan], layer: int, slot, prefix: str = LAYERS) -> dict[str, int]:
    """Read a layer past the page cache into ``slot``, an evaluated uint8 MLX array.

    MLX memory can be written through numpy, so the SSD reads straight into
    memory MLX owns. Returns each tensor's byte offset in the slot. No MLX
    operation runs here, so readers on other threads never wait for the GPU.
    """
    import numpy as np

    names = sorted(layer_names(index, layer, prefix), key=lambda name: (index[name].file, index[name].start))
    target = memoryview(np.array(slot, copy=False))
    placed: dict[str, int] = {}
    cursor = 0
    run: list[str] = []

    def flush():
        nonlocal cursor
        if not run:
            return
        first, last = index[run[0]], index[run[-1]]
        size = last.end - first.start
        _pread_into(first.file, first.start, target[cursor : cursor + size])
        for name in run:
            placed[name] = cursor + index[name].start - first.start
        cursor += size
        run.clear()

    for name in names:
        if run:
            previous = index[run[-1]]
            span = index[name]
            if span.file != previous.file or span.start != previous.end:
                flush()
        run.append(name)
    flush()
    return placed


def _pread_into(path: str, offset: int, view: memoryview) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        size = len(view)
        done = 0
        while done < size:
            got = os.preadv(fd, [view[done : done + 64 * 1024 * 1024]], offset + done)
            if got <= 0:
                raise OSError(f"short read in {path} at {offset + done}")
            done += got
    finally:
        os.close(fd)


class LayerPrefetcher:
    """Reads streamed layers on background threads into a fixed pool of slots.

    The slots are allocated once. A layer's slot goes back to the pool after
    its block has run, so streaming never allocates and never grows.
    """

    def __init__(
        self, index: dict[str, TensorSpan], order: list[int], depth: int = 3, workers: int = 2, prefix: str = LAYERS
    ):
        import mlx.core as mx

        self.index = index
        self.order = order
        self.depth = depth
        self.prefix = prefix
        size = max(layer_bytes(index, layer, prefix) for layer in order)
        # depth layers ahead, one being computed, one spare for the reader.
        self._free = [mx.zeros((size,), dtype=mx.uint8) for _ in range(depth + 2)]
        mx.eval(self._free)
        self._held: dict[int, object] = {}
        self._ready: dict[int, dict] = {}
        self._wanted: list[int] = []
        # Layers a reader has taken but not finished. Without this, asking for
        # a layer that is being read queued it again, and the second copy
        # was never released: 274 MB per lost layer on the 32B.
        self._inflight: set[int] = set()
        self._cond = threading.Condition()
        self._stop = False
        self.bytes_read = 0
        # Two readers keep two requests in flight; one could not fill the SSD.
        self._threads = [
            threading.Thread(target=self._run, name=f"flowllm-mlx-prefetch-{n}", daemon=True) for n in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def schedule_after(self, layer: int) -> None:
        """Queue the next ``depth`` streamed layers that follow ``layer`` in compute order."""
        if not self.order:
            return
        position = self.order.index(layer) if layer in self.order else -1
        upcoming = [self.order[(position + step) % len(self.order)] for step in range(1, self.depth + 1)]
        with self._cond:
            for item in upcoming:
                if item not in self._ready and item not in self._wanted and item not in self._inflight:
                    self._wanted.append(item)
            self._cond.notify_all()

    def take(self, layer: int) -> tuple:
        with self._cond:
            if layer in self._wanted:
                self._wanted.remove(layer)
                self._wanted.insert(0, layer)
            elif layer not in self._ready and layer not in self._inflight:
                self._wanted.insert(0, layer)
            self._cond.notify_all()
            while layer not in self._ready:
                self._cond.wait()
            return self._ready.pop(layer)

    def release(self, layer: int) -> None:
        """The block has run; its slot can take the next layer."""
        with self._cond:
            slot = self._held.pop(layer, None)
            if slot is not None:
                self._free.append(slot)
                self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            with self._cond:
                while (not self._wanted or not self._free) and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                layer = self._wanted.pop(0)
                slot = self._free.pop()
                self._inflight.add(layer)
            placed = read_layer_into(self.index, layer, slot, self.prefix)
            with self._cond:
                self.bytes_read += layer_bytes(self.index, layer, self.prefix)
                self._inflight.discard(layer)
                self._held[layer] = slot
                self._ready[layer] = (slot, placed)
                self._cond.notify_all()


class StreamedBlock:
    """Stands in for one transformer block; brings its weights in for the call."""

    def __init__(self, block, layer: int, prefix: str, prefetcher: LayerPrefetcher, placeholders: dict):
        self.block = block
        self.layer = layer
        self.prefix = prefix
        self.prefetcher = prefetcher
        self.placeholders = placeholders

    def __call__(self, *args, **kwargs):
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        slot, placed = self.prefetcher.take(self.layer)
        self.prefetcher.schedule_after(self.layer)
        tensors = tensor_views(self.prefetcher.index, slot, placed)
        local = [(name[len(self.prefix):], value) for name, value in tensors.items()]
        self.block.update(tree_unflatten(local))
        out = self.block(*args, **kwargs)
        # Compute now, so the slot can be reused before the next layer.
        mx.eval(out)
        self.block.update(self.placeholders)
        del local, tensors
        self.prefetcher.release(self.layer)
        return out


def resident_layers(index: dict[str, TensorSpan], n_layers: int, budget_bytes: int, prefix: str = LAYERS) -> int:
    """How many of the first layers fit next to the non-layer weights."""
    other = sum(span.end - span.start for name, span in index.items() if not name.startswith(prefix))
    left = budget_bytes - other
    count = 0
    for layer in range(n_layers):
        size = layer_bytes(index, layer, prefix)
        if left < size:
            break
        left -= size
        count += 1
    return count


def load_streamed(model_dir: str | Path, budget_bytes: int, depth: int = 3, workers: int = 2):
    """An mlx-lm model whose first layers are resident and the rest stream.

    Returns ``(model, tokenizer, info)``.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.utils import load_model, load_tokenizer

    model_dir = Path(model_dir)
    model, _config = load_model(model_dir, lazy=True)
    tokenizer = load_tokenizer(model_dir)
    index = read_index(model_dir)
    blocks = model.model.layers
    n_layers = len(blocks)
    keep = resident_layers(index, n_layers, budget_bytes)
    streamed = list(range(keep, n_layers))

    placeholders_by_layer = {}
    for layer in streamed:
        block = blocks[layer]
        # Drop the lazy references to the file, so the first eval below
        # does not pull the streamed layers in.
        flat = tree_flatten(block.parameters())
        placeholder = tree_unflatten([(name, mx.zeros((1,), dtype=value.dtype)) for name, value in flat])
        block.update(placeholder)
        placeholders_by_layer[layer] = placeholder
    mx.eval(model.parameters())

    prefetcher = LayerPrefetcher(index, streamed, depth=depth, workers=workers) if streamed else None
    for layer in streamed:
        blocks[layer] = StreamedBlock(
            blocks[layer], layer, f"model.layers.{layer}.", prefetcher, placeholders_by_layer[layer]
        )
    if streamed:
        prefetcher.schedule_after(streamed[-1])
    info = {
        "layers": n_layers,
        "resident": keep,
        "streamed": len(streamed),
        "layer_bytes": layer_bytes(index, 0),
        "prefetcher": prefetcher,
    }
    return model, tokenizer, info


# -- sessions ---------------------------------------------------------------

# Leaves room for macOS, the draft model, the read slots, the KV cache and
# MLX's cache. Memory MLX allocates is wired: with only 4 GB left over, the
# 32B run reached critical memory pressure on the M5; 6.5 GB stayed normal.
RESERVE_BYTES = int(6.5 * 1024**3)
# A mixture-of-experts model needs no draft and no read slots, and every
# byte left goes to the expert cache, which sets its speed. Qwen3-30B-A3B on
# the M5 with 9.3 to 10 GB available: a 2.5 GB reserve (51 to 55 experts per
# layer) stayed at normal pressure without swap, at 14.7 to 26.3 tok/s;
# 6.5 GB left 17 slots and 7.4 to 8.9 tok/s. 3 GB keeps half a GB more for
# other apps.
EXPERT_RESERVE_BYTES = 3 * 1024**3
# Measured on the 32B with a 1.5B draft, 32 tokens: k=3 0.771, k=4 0.815,
# k=5 0.685 tok/s.
DRAFT_K = 4
# The 1.5B draft (0.87 GB, 1/21 of the 32B) was accepted more often than the
# 0.5B and was faster overall; a draft much larger than this costs more per
# guess than it saves.
MAX_DRAFT_SHARE = 1 / 16


def is_mlx_model(directory: str | Path) -> bool:
    directory = Path(directory)
    shards = sorted(directory.glob("model*.safetensors"))
    if not (directory / "config.json").is_file() or not shards:
        return False
    try:
        with shards[0].open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
    except (OSError, ValueError, struct.error):
        return False
    return (header.get("__metadata__") or {}).get("format") == "mlx"


def model_bytes(directory: str | Path) -> int:
    return sum(path.stat().st_size for path in Path(directory).glob("model*.safetensors"))


def tokenizer_fingerprint(directory: str | Path) -> str | None:
    import hashlib

    path = Path(directory) / "tokenizer.json"
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return None


def scan_mlx(directories: list[str] | None = None, hub: Path | None = None) -> list[Path]:
    """MLX model folders: the newest snapshot of each hub repo, plus folders under ``directories``."""
    from .gguf_files import _hub_cache

    found: dict[str, Path] = {}
    hub = hub or _hub_cache()
    for repo in sorted(hub.glob("models--*")) if hub.is_dir() else []:
        snapshots = sorted((repo / "snapshots").glob("*"), key=lambda path: path.stat().st_mtime)
        for snapshot in reversed(snapshots):
            if is_mlx_model(snapshot):
                found[str(snapshot.resolve())] = snapshot
                break
    for directory in directories or []:
        base = Path(directory).expanduser()
        for candidate in [base, *base.glob("*")] if base.is_dir() else []:
            if candidate.is_dir() and is_mlx_model(candidate):
                found.setdefault(str(candidate.resolve()), candidate)
    return sorted(found.values(), key=lambda path: str(path))


def draft_candidates(model_dir: str | Path, candidates: list[Path]) -> list[Path]:
    """Candidates with the same tokenizer and at most 1/16 the size, smallest first."""
    fingerprint = tokenizer_fingerprint(model_dir)
    if fingerprint is None:
        return []
    limit = model_bytes(model_dir) * MAX_DRAFT_SHARE
    usable = []
    for candidate in candidates:
        if Path(candidate).resolve() == Path(model_dir).resolve():
            continue
        size = model_bytes(candidate)
        if 0 < size <= limit and tokenizer_fingerprint(candidate) == fingerprint:
            usable.append((size, str(candidate), Path(candidate)))
    return [path for _size, _name, path in sorted(usable)]


def pick_draft(model_dir: str | Path, candidates: list[Path]) -> Path | None:
    """The largest candidate with the same tokenizer that is at most 1/16 the size."""
    usable = draft_candidates(model_dir, candidates)
    return usable[-1] if usable else None


def repo_name(directory: str | Path) -> str:
    """``.../models--mlx-community--Qwen2.5-32B-Instruct-4bit/snapshots/<hash>`` -> the repo id."""
    directory = Path(directory)
    if directory.parent.name == "snapshots" and directory.parent.parent.name.startswith("models--"):
        return directory.parent.parent.name[len("models--"):].replace("--", "/")
    return directory.name


def available_memory(moe: bool) -> int:
    """Bytes a model may plan with before the reserve is taken off."""
    import psutil

    available = psutil.virtual_memory().available
    if moe:
        from ..planner import free_or_file_cache_bytes

        # The expert cache takes all that is left, so count the file cache
        # macOS gives back, or one earlier model run halves it.
        available = max(available, free_or_file_cache_bytes())
    return int(available)


class MlxSession:
    """One MLX model for chat. Streams it when it does not fit in memory."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        draft: str | Path | None = "auto",
        draft_k: int | None = None,
        reserve_bytes: int | None = None,
        available_bytes: int | None = None,
        workers: int | None = None,
        use_tuned: bool = True,
    ):
        import mlx.core as mx
        from mlx_lm import load

        from . import mlx_experts

        self.path = Path(model_dir)
        if not is_mlx_model(self.path):
            raise FileNotFoundError(f"{self.path} is not an MLX model folder.")
        mx.set_cache_limit(512 * 1024**2)
        moe = mlx_experts.is_moe(self.path)
        # Settings `flowllm tune` measured on this machine fill in whatever
        # the caller left open.
        self.tuned = None
        if use_tuned:
            from .mlx_tune import load_tuned

            self.tuned = load_tuned(self.path)
        if self.tuned:
            knobs = self.tuned["knobs"]
            if reserve_bytes is None:
                reserve_bytes = int(float(knobs["reserve_gb"]) * 1024**3)
            if workers is None:
                workers = int(knobs["workers"])
            if str(draft).lower() == "auto":
                tuned_draft = knobs.get("draft")
                draft = tuned_draft if tuned_draft and knobs.get("draft_k") and Path(tuned_draft).is_dir() else "none"
                if draft_k is None and knobs.get("draft_k"):
                    draft_k = int(knobs["draft_k"])
        if draft_k is None:
            draft_k = DRAFT_K
        if reserve_bytes is None:
            reserve_bytes = EXPERT_RESERVE_BYTES if moe else RESERVE_BYTES
        available = available_memory(moe) if available_bytes is None else available_bytes
        budget = max(0, int(available) - int(reserve_bytes))
        # A mixture-of-experts model gets no automatic draft: checking several
        # guesses at once touches more experts, and only `flowllm tune`
        # measures whether that pays on a given machine.
        auto = str(draft).lower() == "auto"
        chosen = None
        if draft is not None and str(draft).lower() != "none" and not (auto and moe):
            chosen = pick_draft(self.path, scan_mlx()) if auto else Path(draft)
        if moe and chosen is not None:
            # The expert cache takes everything up to the reserve, so the
            # draft's memory has to come out of the cache, not the reserve.
            # (The dense reserve already leaves room for a draft.)
            budget = max(0, budget - model_bytes(chosen))
        size = model_bytes(self.path)
        self.streamed = size > budget
        self.prefetcher = None
        self.experts = None
        if self.streamed and moe:
            self.model, self.tokenizer, self.experts = mlx_experts.load_expert_streamed(
                self.path, budget, workers=workers or mlx_experts.READ_WORKERS
            )
            self.layers = len(self.model.model.layers)
            self.resident = self.layers
        elif self.streamed:
            self.model, self.tokenizer, info = load_streamed(self.path, budget, workers=workers or 2)
            self.prefetcher = info["prefetcher"]
            self.layers = info["layers"]
            self.resident = info["resident"]
        else:
            self.model, self.tokenizer = load(str(self.path))
            self.layers = len(self.model.model.layers)
            self.resident = self.layers
        # A draft only helps when every pass is expensive, which is the
        # streamed case; a resident model on the GPU is already fast.
        self.draft_path = None
        self.draft_model = None
        self.draft_k = int(draft_k)
        if self.streamed and chosen is not None:
            self.draft_model = load(str(chosen))[0]
            self.draft_path = chosen
        self.last: dict = {}

    def chat(self, messages: list[dict], max_new_tokens: int, temperature: float = 0.7, top_p: float = 0.9):
        """Stream the answer as text pieces. ``self.last`` holds the timing afterwards."""
        import time

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        kwargs = {"max_tokens": int(max_new_tokens), "sampler": make_sampler(temp=float(temperature), top_p=float(top_p))}
        if self.draft_model is not None:
            kwargs.update(draft_model=self.draft_model, num_draft_tokens=self.draft_k)
        started = time.perf_counter()
        first = None
        count = 0
        accepted = 0
        for response in stream_generate(self.model, self.tokenizer, prompt, **kwargs):
            if first is None:
                first = time.perf_counter()
            count += 1
            accepted += int(bool(getattr(response, "from_draft", False)))
            if response.text:
                yield response.text
        finished = time.perf_counter()
        decode = finished - (first or finished)
        self.last = {
            "tokens": count,
            "ttft_seconds": round((first or finished) - started, 3),
            "tokens_per_second": round((count - 1) / decode, 3) if count > 1 and decode > 0 else None,
            "from_draft": accepted,
        }

    def info(self) -> dict:
        out = {
            "backend": "mlx",
            "device": "gpu",
            "dtype": "mlx-4bit" if "4bit" in str(self.path) else "mlx",
            "in_memory": self.resident,
            "on_disk": self.layers - self.resident,
            "plan": "stream" if self.streamed else "resident",
            "draft": repo_name(self.draft_path) if self.draft_path else None,
            "engine_tokens_per_second": self.last.get("tokens_per_second"),
            "tuned": bool(self.tuned),
        }
        if self.experts:
            from .mlx_experts import cache_stats

            out["plan"] = "experts"
            out["experts_cached"] = f"{self.experts['slots']} of {self.experts['experts']} per layer"
            out["expert_hit_rate"] = cache_stats(self.experts["caches"])["hit_rate"]
        return out

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def close(self) -> None:
        import mlx.core as mx

        if self.prefetcher is not None:
            self.prefetcher.close()
            self.prefetcher = None
        if self.experts is not None:
            self.experts["reader"].close()
            self.experts = None
        self.model = None
        self.draft_model = None
        mx.clear_cache()
