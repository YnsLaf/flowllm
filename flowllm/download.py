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
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

from .ui import ACCENT


@contextmanager
def download_progress(console=None, on_progress=None):
    """Show hub downloads on one rich bar and silence the library's own bars.

    With no console and no ``on_progress`` (tests, library calls) the hub
    bars are simply turned off. ``hf_transfer`` is paused for the duration:
    without a byte callback it leaves the bar at zero until the file ends.
    """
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
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    progress = None
    task = None
    if console is not None and on_progress is None:
        from rich.progress import TransferSpeedColumn

        progress = Progress(
            SpinnerColumn(style=ACCENT),
            TextColumn("{task.description}"),
            BarColumn(bar_width=28),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )
        task = progress.add_task("download", total=None)
        progress.start()
    bridge = _Bridge(progress, task, on_progress)
    patched = _patch_hub_tqdm(bridge)
    try:
        yield progress
    finally:
        if progress is not None:
            progress.stop()
        _restore_hub_tqdm(patched)
        if previous_transfer is None:
            os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        else:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = previous_transfer


class _Bridge:
    def __init__(self, progress: Progress | None, task_id, on_progress=None):
        self.progress = progress
        self.task_id = task_id
        self.on_progress = on_progress
        self.completed = 0
        self.total = None
        self.desc = "download"

    def open(self, desc, total, initial) -> None:
        name = (desc or "download").strip()
        if len(name) > 48:
            name = "…" + name[-47:]
        self.desc = name
        self.total = total if isinstance(total, int) and total > 0 else None
        self.completed = int(initial or 0)
        self._paint()

    def add(self, n, total=None) -> None:
        if total:
            self.total = int(total)
        if n:
            self.completed += int(n)
        self._paint()

    def _paint(self) -> None:
        if self.progress is not None and self.task_id is not None:
            self.progress.update(
                self.task_id,
                description=self.desc,
                total=self.total,
                completed=self.completed,
            )
        if self.on_progress is not None:
            self.on_progress(self.desc, self.completed, self.total)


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
            kwargs["disable"] = True
            _orig(self, *args, **kwargs)
            self._flow_bridge = bridge
            self._flow_n = int(getattr(self, "n", 0) or initial or 0)
            bridge.open(desc or getattr(self, "desc", None), getattr(self, "total", None) or total, self._flow_n)

        def _update(self, n=1, _orig=cls.update, **kwargs):
            try:
                _orig(self, n, **kwargs)
            except TypeError:
                _orig(self, n)
            amount = int(n or 0)
            self._flow_n = int(getattr(self, "_flow_n", 0)) + amount
            owner = getattr(self, "_flow_bridge", None)
            if owner is not None:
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
    import warnings

    from transformers import AutoTokenizer

    kwargs["trust_remote_code"] = trust_remote_code
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")
        warnings.filterwarnings("ignore", message=".*fix_mistral_regex.*")
        try:
            return AutoTokenizer.from_pretrained(source, fix_mistral_regex=True, **kwargs)
        except TypeError:
            return AutoTokenizer.from_pretrained(source, **kwargs)
        except Exception:
            return None


def load_causal_lm(source, dtype, trust_remote_code: bool = False, **kwargs):
    """Load a causal LM. Uses ``dtype``; older transformers still say ``torch_dtype``."""
    import logging

    from transformers import AutoModelForCausalLM

    logging.getLogger("transformers").setLevel(logging.ERROR)
    kwargs["trust_remote_code"] = trust_remote_code
    try:
        return AutoModelForCausalLM.from_pretrained(source, dtype=dtype, low_cpu_mem_usage=True, **kwargs)
    except TypeError:
        pass
    try:
        return AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **kwargs)
