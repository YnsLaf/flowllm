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
def download_progress(console=None):
    """Show hub downloads on one rich bar and silence the library's own bars.

    With no console (tests, library calls) the hub bars are simply turned off.
    """
    if console is None:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass
        yield None
        return
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    progress = Progress(
        SpinnerColumn(style=ACCENT),
        TextColumn("{task.description}"),
        BarColumn(bar_width=28),
        DownloadColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )
    task = progress.add_task("download", total=None)
    bridge = _Bridge(progress, task)
    patched = _patch_hub_tqdm(bridge)
    progress.start()
    try:
        yield progress
    finally:
        progress.stop()
        _restore_hub_tqdm(patched)


class _Bridge:
    def __init__(self, progress: Progress, task_id: int):
        self.progress = progress
        self.task_id = task_id

    def open(self, desc, total, initial) -> None:
        name = (desc or "download").strip()
        if len(name) > 48:
            name = "…" + name[-47:]
        self.progress.reset(self.task_id)
        self.progress.update(
            self.task_id,
            description=name,
            total=total,
            completed=initial or 0,
        )

    def set(self, completed) -> None:
        self.progress.update(self.task_id, completed=completed)


def _hub_tqdm_class():
    # huggingface_hub.utils.tqdm is the class. The submodule of the same name
    # is shadowed, so a normal import does not return the module.
    import huggingface_hub.utils as hub_utils

    return hub_utils.tqdm


def _patch_hub_tqdm(bridge: _Bridge):
    cls = _hub_tqdm_class()
    original = {"init": cls.__init__, "update": cls.update, "close": cls.close}

    def _init(self, *args, **kwargs):
        desc = kwargs.get("desc")
        total = kwargs.get("total")
        initial = kwargs.get("initial") or 0
        kwargs["disable"] = True
        original["init"](self, *args, **kwargs)
        self._flow_bridge = bridge
        bridge.open(desc, total, initial)

    def _update(self, n=1):
        original["update"](self, n)
        bridge = getattr(self, "_flow_bridge", None)
        if bridge is not None:
            bridge.set(getattr(self, "n", 0))

    def _close(self):
        bridge = getattr(self, "_flow_bridge", None)
        if bridge is not None:
            bridge.set(getattr(self, "n", 0))
        original["close"](self)

    cls.__init__ = _init
    cls.update = _update
    cls.close = _close
    return original


def _restore_hub_tqdm(original) -> None:
    cls = _hub_tqdm_class()
    cls.__init__ = original["init"]
    cls.update = original["update"]
    cls.close = original["close"]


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
