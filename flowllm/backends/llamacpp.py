"""llama.cpp as the matmul backend. Flowllm still chooses what stays resident.

llama.cpp is MIT-licensed. This module does not vendor it. ``llama-cpp-python``
is an optional import, so the rest of the package installs without a compiler.

What this can do: open a GGUF with mmap, mlock it when the file fits in the
pin budget, and set ``n_gpu_layers`` so Metal or CUDA runs that many blocks.
What it cannot do: load and free one ggml layer per token. ``llama_model_load``
maps the whole file. A dense model uses every layer on every token, so a file
larger than RAM is paged by the OS, not streamed the way a safetensors shard is.
"""

from __future__ import annotations

import contextlib
import struct
import time
from pathlib import Path
from typing import Iterator

from ..hardware import detect
from ..io_advice import advise_sequential
from ..planner import budgets_for

INSTALL_HINT = (
    "llama-cpp-python is not installed. It is optional, and llama.cpp itself "
    "is MIT-licensed. The rest of flowllm does not need it. "
    "Install with: pip install 'flowllm[llamacpp]'. "
    "On a Mac the Metal build is CMAKE_ARGS='-DGGML_METAL=on' pip install llama-cpp-python."
)

# GGUF value types we have to skip to reach block_count. Unknown types stop the scan.
_SCALAR = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,
    3: 2,
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_INT_TYPES = {4, 5, 10, 11}


def available() -> bool:
    try:
        import llama_cpp  # noqa: F401
    except Exception:
        return False
    return True


def status() -> str:
    if available():
        import llama_cpp

        version = getattr(llama_cpp, "__version__", "unknown")
        return f"llama-cpp-python {version} is installed. --backend llamacpp can load a GGUF."
    return INSTALL_HINT


def plan_residency(
    *,
    file_bytes: int,
    n_layers: int | None,
    pin_budget: int,
    gpu: bool,
    unified: bool = False,
    gpu_limit: int | None = None,
) -> dict:
    """Choose mmap, mlock, and n_gpu_layers for one GGUF.

    ``n_gpu_layers`` of -1 means every block. 0 means the compute stays on
    the CPU and the file is mmap'd. mlock is on only when the whole file
    fits, because locking a file larger than RAM fails or forces swap.

    On a discrete GPU a partial count is how many blocks fit in the budget.
    On unified memory (Apple Silicon) the CPU and the GPU read the same
    pages, so a block on the CPU saves no memory and only runs slower. Every
    block goes to the GPU while the file is within ``gpu_limit`` (Metal's
    working-set limit). Above it the plan is ``stream``: Metal holds the
    buffers it uses resident, and a 20 GB model on 16 GB ran macOS out of
    memory that way. The CPU runs every block from file-backed pages
    instead, and a streamer reads the file ahead of it.
    """
    file_bytes = max(0, int(file_bytes))
    pin_budget = max(0, int(pin_budget))
    layers = int(n_layers) if n_layers else 0
    fits = file_bytes > 0 and file_bytes <= pin_budget
    plan = {
        "file_bytes": file_bytes,
        "pin_budget": pin_budget,
        "n_layers": layers or None,
        "use_mmap": True,
        "use_mlock": fits,
        "fits": fits,
        "gpu": bool(gpu),
        "unified": bool(unified),
    }
    if not gpu:
        plan["n_gpu_layers"] = 0
        plan["resident"] = "pinned" if fits else "mmap"
        return plan
    if fits:
        plan["n_gpu_layers"] = -1
        plan["resident"] = "gpu"
        return plan
    if unified:
        plan["use_mlock"] = False
        limit = int(gpu_limit) if gpu_limit else 0
        if not limit or file_bytes <= limit:
            plan["n_gpu_layers"] = -1
            plan["resident"] = "gpu-paged"
            return plan
        plan["n_gpu_layers"] = 0
        plan["resident"] = "stream"
        plan["stream"] = True
        return plan
    if layers <= 0 or pin_budget <= 0:
        plan["n_gpu_layers"] = 0
        plan["resident"] = "mmap"
        plan["use_mlock"] = False
        return plan
    per_layer = max(file_bytes // layers, 1)
    n_gpu = min(layers, pin_budget // per_layer)
    plan["n_gpu_layers"] = int(n_gpu)
    plan["use_mlock"] = False
    plan["resident"] = "partial" if n_gpu else "mmap"
    return plan


def unified_limits() -> tuple[bool, int | None]:
    """Whether memory is unified, and an estimate of Metal's working-set limit.

    Metal reports ``recommendedMaxWorkingSetSize``; on a 16 GB M5 it was
    12713 MB, about three quarters of RAM. That fraction is used here so
    no Metal device has to be opened just to plan.
    """
    hardware = detect()
    if not hardware.unified:
        return False, None
    return True, int(hardware.ram_total * 0.75)


def pin_budget_and_gpu(max_ram: int | None = None) -> tuple[int, bool]:
    """Bytes the planner will pin, and whether a GPU backend exists."""
    hardware = detect()
    vram, ram = budgets_for(hardware, None, max_ram)
    return int(vram) + int(ram), hardware.backend in {"mps", "cuda"}


def read_block_count(path: Path) -> int | None:
    """``{arch}.block_count`` from the GGUF header. None if it is not there.

    Only the metadata is read. The tensor bytes stay on disk.
    """
    fields = _read_metadata(Path(path), stop_after_block_count=True)
    arch = fields.get("general.architecture")
    if isinstance(arch, str):
        value = fields.get(f"{arch}.block_count")
        if isinstance(value, int) and value > 0:
            return value
    for key, value in fields.items():
        if key.endswith(".block_count") and isinstance(value, int) and value > 0:
            return value
    return None


def _read_metadata(path: Path, stop_after_block_count: bool = False) -> dict:
    try:
        handle = path.open("rb")
    except OSError:
        return {}
    with handle:
        if handle.read(4) != b"GGUF":
            return {}
        version_blob = handle.read(4)
        if len(version_blob) < 4:
            return {}
        version = struct.unpack("<I", version_blob)[0]
        if version < 2:
            return {}
        counts = handle.read(16)
        if len(counts) < 16:
            return {}
        _n_tensors, n_kv = struct.unpack("<QQ", counts)
        if n_kv > 100_000:
            return {}
        found: dict = {}
        for _ in range(n_kv):
            try:
                key = _read_string(handle)
                vtype = struct.unpack("<I", handle.read(4))[0]
                value = _read_value(handle, vtype)
            except (OSError, ValueError, struct.error):
                break
            if key == "general.architecture" or key.endswith(".block_count"):
                found[key] = value
            if stop_after_block_count and _has_block_count(found):
                break
        return found


def _has_block_count(fields: dict) -> bool:
    arch = fields.get("general.architecture")
    if isinstance(arch, str) and isinstance(fields.get(f"{arch}.block_count"), int):
        return True
    return any(key.endswith(".block_count") and isinstance(value, int) for key, value in fields.items())


def _read_string(handle) -> str:
    blob = handle.read(8)
    if len(blob) < 8:
        raise ValueError("truncated gguf string")
    length = struct.unpack("<Q", blob)[0]
    if length > 1_000_000:
        raise ValueError("gguf string is too long")
    data = handle.read(length)
    if len(data) < length:
        raise ValueError("truncated gguf string")
    return data.decode("utf-8", "replace")


def _read_value(handle, vtype: int):
    if vtype == 8:
        return _read_string(handle)
    if vtype == 9:
        element = struct.unpack("<I", handle.read(4))[0]
        count = struct.unpack("<Q", handle.read(8))[0]
        if count > 1_000_000:
            raise ValueError("gguf array is too long")
        for _ in range(count):
            _read_value(handle, element)
        return None
    size = _SCALAR.get(vtype)
    if size is None:
        raise ValueError(f"unknown gguf type {vtype}")
    blob = handle.read(size)
    if len(blob) < size:
        raise ValueError("truncated gguf value")
    if vtype in _INT_TYPES:
        return int.from_bytes(blob, "little", signed=vtype in {5, 11})
    return None


def reset_perf(llm) -> None:
    """Zero llama.cpp's counters, so the next read covers one call only."""
    ctx = getattr(getattr(llm, "_ctx", None), "ctx", None)
    if ctx is None:
        return
    try:
        import llama_cpp

        llama_cpp.llama_perf_context_reset(ctx)
    except Exception:
        pass


def read_perf(llm) -> tuple[float | None, float | None]:
    """tok/s and TTFT from ``llama_perf_context``. Both are None if it is missing.

    ``t_eval_ms`` is the decode time and ``t_p_eval_ms`` is the prompt eval,
    which is the time to the first token.
    """
    ctx_box = getattr(llm, "_ctx", None)
    ctx = getattr(ctx_box, "ctx", None)
    if ctx is None:
        return None, None
    try:
        import llama_cpp

        perf = llama_cpp.llama_perf_context(ctx)
    except Exception:
        return None, None
    try:
        t_eval = float(perf.t_eval_ms)
        n_eval = int(perf.n_eval)
        t_prompt = float(perf.t_p_eval_ms)
    except (TypeError, ValueError, AttributeError):
        return None, None
    tok_s = (n_eval / (t_eval / 1000.0)) if t_eval > 0 and n_eval > 0 else None
    ttft = (t_prompt / 1000.0) if t_prompt > 0 else None
    return tok_s, ttft


class LlamaCppSession:
    """One loaded GGUF. The plan is fixed at construction."""

    def __init__(
        self,
        path: Path,
        *,
        n_ctx: int = 4096,
        max_ram: int | None = None,
        n_gpu_layers: int | None = None,
        loader=None,
        perf_reader=None,
        budget: tuple[int, bool] | None = None,
        draft: str | Path | None = "auto",
        draft_k: int | None = None,
        draft_loader=None,
    ):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is not a GGUF file.")
        if loader is None and not available():
            raise RuntimeError(INSTALL_HINT)
        pin_budget, gpu = budget if budget is not None else pin_budget_and_gpu(max_ram)
        self.path = path
        unified, gpu_limit = unified_limits() if gpu else (False, None)
        self.plan = plan_residency(
            file_bytes=path.stat().st_size,
            n_layers=read_block_count(path),
            pin_budget=pin_budget,
            gpu=gpu,
            unified=unified,
            gpu_limit=gpu_limit,
        )
        if n_gpu_layers is not None:
            # An explicit count from the user wins over the budget.
            self.plan["n_gpu_layers"] = int(n_gpu_layers)
            self.plan["resident"] = "manual"
        self.plan["readahead"] = advise_sequential(path)
        self.plan["n_ctx"] = int(n_ctx)
        self._perf = perf_reader or read_perf
        factory = loader or _default_loader
        n_gpu = self.plan["n_gpu_layers"]
        self.streamer = None
        streaming = bool(self.plan.get("stream")) and n_gpu_layers is None
        self.plan["stream"] = streaming
        if streaming:
            from .gguf_stream import GgufStreamer, no_weight_repack

            # Started before the load, so the first prompt already finds
            # the early blocks in the page cache.
            self.streamer = GgufStreamer(path).start()
            repack = no_weight_repack() if loader is None else contextlib.nullcontext()
        else:
            repack = contextlib.nullcontext()
        self.draft = None
        try:
            extra = {}
            if streaming:
                # Speculative decoding was measured only on the stream plan,
                # where a pass costs the same for one token or nine.
                self.draft = self._open_draft(path, draft, draft_k, draft_loader)
                if self.draft is not None:
                    extra["draft_model"] = self.draft
            self.plan["draft"] = str(self.draft.path) if self.draft is not None else None
            self.plan["draft_k"] = self.draft.k if self.draft is not None else None
            with repack:
                self.llm = factory(
                    model_path=str(path),
                    n_gpu_layers=-1 if n_gpu < 0 else int(n_gpu),
                    use_mmap=True,
                    use_mlock=bool(self.plan["use_mlock"]),
                    n_ctx=int(n_ctx),
                    verbose=False,
                    **extra,
                )
        except BaseException:
            self._close_helpers()
            raise

    @staticmethod
    def _open_draft(path: Path, draft, draft_k, draft_loader):
        from .draft import DRAFT_K, SmallModelDraft, find_draft

        if draft is None or str(draft).lower() == "none":
            return None
        chosen = find_draft(path) if str(draft).lower() == "auto" else Path(draft)
        if chosen is None:
            return None
        return SmallModelDraft(chosen, k=draft_k or DRAFT_K, loader=draft_loader)

    def chat(
        self,
        messages: list[dict],
        max_new_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        """Stream an answer. The GGUF's own chat template formats ``messages``."""
        reset_perf(self.llm)
        stream = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            stream=True,
        )
        for chunk in stream:
            choices = chunk.get("choices") or []
            if not choices:
                continue
            piece = (choices[0].get("delta") or {}).get("content")
            if piece:
                yield piece

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))

    def perf(self) -> tuple[float | None, float | None]:
        """tok/s and TTFT of the last call, from llama.cpp's own counters.

        With a draft model the counters include rejected guesses, so the
        rate is withheld rather than reported too high.
        """
        tok_s, ttft = self._perf(self.llm)
        return (None if self.draft is not None else tok_s), ttft

    def generate(self, prompt: str, max_new_tokens: int, temperature: float = 0.0) -> dict:
        # Drop the cached prompt, so a repeat measures prompt eval again.
        reset = getattr(self.llm, "reset", None)
        if reset is not None:
            reset()
        reset_perf(self.llm)
        if self.draft is not None:
            return self._generate_with_draft(prompt, max_new_tokens, temperature)
        started = time.perf_counter()
        result = self.llm(
            prompt,
            max_tokens=int(max_new_tokens),
            temperature=float(temperature),
            echo=False,
        )
        elapsed = time.perf_counter() - started
        text = ""
        completion_tokens = None
        if isinstance(result, dict):
            choices = result.get("choices") or []
            if choices:
                text = str(choices[0].get("text") or "")
            usage = result.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                completion_tokens = usage["completion_tokens"]
        tok_s, ttft = self._perf(self.llm)
        if tok_s is None and completion_tokens and elapsed > 0:
            tok_s = completion_tokens / elapsed
        return self._result(text, elapsed, completion_tokens, tok_s, ttft)

    def _generate_with_draft(self, prompt: str, max_new_tokens: int, temperature: float) -> dict:
        """Time a drafted generation by the clock.

        llama.cpp counts every verify pass as prompt evaluation and every
        rejected guess as a generated token, so its counters made a 0.5 tok/s
        run look like 22 tok/s. The first streamed piece marks TTFT; the
        rate is the tokens after it over the time after it.
        """
        started = time.perf_counter()
        first = None
        pieces = []
        for chunk in self.llm(
            prompt, max_tokens=int(max_new_tokens), temperature=float(temperature), echo=False, stream=True
        ):
            if first is None:
                first = time.perf_counter()
            pieces.append(str((chunk.get("choices") or [{}])[0].get("text") or ""))
        elapsed = time.perf_counter() - started
        text = "".join(pieces)
        tokens = len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)) if text else 0
        ttft = (first - started) if first is not None else None
        decode = elapsed - ttft if ttft is not None else 0.0
        tok_s = (tokens - 1) / decode if tokens > 1 and decode > 0 else None
        return self._result(text, elapsed, tokens, tok_s, ttft)

    def _result(self, text, elapsed, tokens, tok_s, ttft) -> dict:
        return {
            "status": "ok",
            "text": text,
            "seconds": elapsed,
            "new_tokens": tokens,
            "tokens_per_second": tok_s,
            "ttft_seconds": ttft,
            "plan": dict(self.plan),
        }

    def close(self) -> None:
        self._close_helpers()
        closer = getattr(self.llm, "close", None)
        if closer is not None:
            closer()

    def _close_helpers(self) -> None:
        if self.streamer is not None:
            self.streamer.stop()
            self.streamer = None
        if self.draft is not None:
            self.draft.close()


def _default_loader(**kwargs):
    from llama_cpp import Llama

    return Llama(**kwargs)
