"""One progress line for Hugging Face downloads.

The hub's tqdm bars write straight to stderr and collide with the CLI's own
progress. This replaces that class for the duration of a download so each
file updates a single rich task instead.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.text import Text

from .ui import ACCENT, format_bytes

# Loader chatter. These fire on every Qwen load and say nothing about the run.
_NOISE = (
    r".*incorrect regex pattern.*",
    r".*fix_mistral_regex.*",
    r".*Special tokens have been added.*",
    r".*torch_dtype.*",
    r".*`dtype` is deprecated.*",
    r".*generation flags are not valid.*",
    r".*attention mask is not set.*",
    r".*recommend passing in an `attention_mask`.*",
    r".*resume_download.*",
    r".*unauthenticated requests.*",
    r".*Xet Storage.*",
    r".*hf_xet.*",
    r".*XetSession.*",
    r".*were not initialized from the model checkpoint.*",
    r".*newly initialized.*",
    r".*warmup_ratio.*",
    r".*warmup_steps.*",
)


def quiet_libraries() -> None:
    """Silence the transformers and hub warnings that are not about this run."""
    import logging
    import warnings

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for name in ("transformers", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.ERROR)
    for message in _NOISE:
        warnings.filterwarnings("ignore", message=message)


class _KnownBytesColumn(ProgressColumn):
    """Bytes only when both sides are known. DownloadColumn prints ``0/?`` otherwise."""

    def render(self, task) -> Text:
        total = task.total
        if total is None or total <= 0:
            return Text("")
        return Text(f"{format_bytes(int(task.completed))}/{format_bytes(int(total))}", style="progress.download")


@contextmanager
def download_progress(console=None, on_progress=None):
    """Show hub downloads on one rich bar and silence the library's own bars.

    With no console and no ``on_progress`` (tests, library calls) the hub
    bars are simply turned off. ``hf_transfer`` and Xet are paused when a
    bar is showing: neither one reports bytes as they arrive, so the bar
    stays at zero until the file ends.
    """
    quiet_libraries()
    if console is None and on_progress is None:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass
        yield None
        return
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    previous_transfer = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
    previous_xet = os.environ.get("HF_HUB_DISABLE_XET")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    # The bar is created on the first file that has a real size. An idle
    # task with total=None is what rich renders as "0/? bytes".
    bridge = _Bridge(console if on_progress is None else None, on_progress)
    patched = _patch_hub_tqdm(bridge)
    try:
        yield bridge.progress
    finally:
        bridge.close()
        _restore_hub_tqdm(patched)
        if previous_transfer is None:
            os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        else:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = previous_transfer
        if previous_xet is None:
            os.environ.pop("HF_HUB_DISABLE_XET", None)
        else:
            os.environ["HF_HUB_DISABLE_XET"] = previous_xet


def _positive(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


class _Bridge:
    def __init__(self, console, on_progress=None):
        self.console = console
        self.on_progress = on_progress
        self.progress = None
        self.task_id = None
        self.completed = 0
        self.total = None
        self.desc = "download"

    def open(self, desc, total, initial) -> None:
        name = (desc or "download").strip() or "download"
        if len(name) > 48:
            name = "…" + name[-47:]
        self.desc = name
        self.total = _positive(total)
        self.completed = int(initial or 0)
        self._paint()

    def add(self, n, total=None) -> None:
        parsed = _positive(total)
        if parsed:
            self.total = parsed
        if n:
            self.completed += int(n)
        self._paint()

    def _paint(self) -> None:
        # Unknown size stays hidden. A bar with no total is the "0/?" line.
        if not self.total:
            return
        self._ensure()
        if self.progress is not None and self.task_id is not None:
            self.progress.update(
                self.task_id,
                description=self.desc,
                total=self.total,
                completed=min(self.completed, self.total),
                visible=True,
            )
        if self.on_progress is not None:
            self.on_progress(self.desc, self.completed, self.total)

    def _ensure(self) -> None:
        if self.console is None or self.progress is not None:
            return
        self.progress = Progress(
            SpinnerColumn(style=ACCENT),
            TextColumn("{task.description}"),
            BarColumn(bar_width=28),
            _KnownBytesColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=self.console,
            transient=True,
        )
        self.task_id = self.progress.add_task(self.desc, total=self.total, completed=self.completed)
        self.progress.start()

    def close(self) -> None:
        if self.progress is not None:
            self.progress.stop()
            self.progress = None
            self.task_id = None


def _is_byte_unit(unit) -> bool:
    return str(unit or "") in {"B", "b"}


def _hub_tqdm_class():
    # huggingface_hub.utils.tqdm is the class. The submodule of the same name
    # is shadowed, so a normal import does not return the module.
    import huggingface_hub.utils as hub_utils

    return hub_utils.tqdm


def _patch_hub_tqdm(bridge: _Bridge):
    classes = []
    for cls in (_hub_tqdm_class(), _auto_tqdm_class()):
        if cls is None or cls in classes:
            continue
        classes.append(cls)
    saved = []
    for cls in classes:
        saved.append((cls, cls.__init__, cls.update, cls.close))

        def _init(self, *args, _orig=cls.__init__, **kwargs):
            desc = kwargs.get("desc")
            total = kwargs.get("total")
            initial = kwargs.get("initial") or 0
            unit = kwargs.get("unit")
            kwargs["disable"] = True
            _orig(self, *args, **kwargs)
            unit = getattr(self, "unit", None) or unit
            # The snapshot bar counts files, not bytes. Painting it on the
            # byte line is what produced "0/? bytes" and "3/12 bytes".
            if not _is_byte_unit(unit):
                self._flow_bridge = None
                return
            self._flow_bridge = bridge
            self._flow_n = int(getattr(self, "n", 0) or initial or 0)
            bridge.open(desc or getattr(self, "desc", None), getattr(self, "total", None) or total, self._flow_n)

        def _update(self, n=1, _orig=cls.update, **kwargs):
            try:
                _orig(self, n, **kwargs)
            except TypeError:
                _orig(self, n)
            owner = getattr(self, "_flow_bridge", None)
            if owner is None:
                return
            amount = int(n or 0)
            self._flow_n = int(getattr(self, "_flow_n", 0)) + amount
            seen = getattr(self, "n", None)
            owner.completed = max(owner.completed, self._flow_n, int(seen or 0))
            total = getattr(self, "total", None)
            if total:
                owner.total = int(total)
            owner._paint()

        def _close(self, _orig=cls.close, **kwargs):
            owner = getattr(self, "_flow_bridge", None)
            if owner is not None:
                owner._paint()
            try:
                _orig(self, **kwargs)
            except TypeError:
                _orig(self)

        cls.__init__ = _init
        cls.update = _update
        cls.close = _close
    return saved


def _auto_tqdm_class():
    try:
        from tqdm.auto import tqdm as auto_tqdm
    except Exception:
        return None
    return auto_tqdm


def _restore_hub_tqdm(saved) -> None:
    for cls, init, update, close in saved:
        cls.__init__ = init
        cls.update = update
        cls.close = close


def load_tokenizer(source, trust_remote_code: bool = False, **kwargs):
    """Load a tokenizer and correct the known broken pretokenizer regex.

    Recent transformers warn, and mis-tokenize, when a checkpoint still has
    the old Mistral regex. Qwen checkpoints trip the same warning. Passing
    the flag fixes the pattern; older transformers simply don't accept it.
    """
    from transformers import AutoTokenizer

    quiet_libraries()
    kwargs["trust_remote_code"] = trust_remote_code
    try:
        return AutoTokenizer.from_pretrained(source, fix_mistral_regex=True, **kwargs)
    except TypeError:
        return AutoTokenizer.from_pretrained(source, **kwargs)
    except Exception:
        return None


def load_causal_lm(source, dtype, trust_remote_code: bool = False, **kwargs):
    """Load a causal LM. Uses ``dtype``; older transformers still say ``torch_dtype``."""
    from transformers import AutoModelForCausalLM

    quiet_libraries()
    kwargs["trust_remote_code"] = trust_remote_code
    try:
        return AutoModelForCausalLM.from_pretrained(source, dtype=dtype, low_cpu_mem_usage=True, **kwargs)
    except TypeError:
        pass
    try:
        return AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **kwargs)
