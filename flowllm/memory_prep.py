"""Make room in memory before a measurement, and show what is in the way.

flowllm's MoE speed follows the memory free when the model loads: in seven
self-tests in a row its expert cache went from 66 to 33 experts per layer
as other apps took memory, and the speed from 26.8 to 13.1 tok/s. So before
a test this unloads models Ollama keeps in memory (Ollama loads them again
when asked, nothing is lost), lists the apps that use the most memory, and
waits until enough is free or the user presses Enter.

Other apps are never closed from here: they may hold unsaved work.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

from .ui import ACCENT, WARN

# With this much free (counting file cache macOS gives back), the 30B MoE
# model's expert cache had 63 to 68 experts per layer and ran at 25 to 31
# tok/s on the 16 GB M5.
MOE_TARGET_BYTES = 10 * 1024**3
WAIT_SECONDS = 180


def ollama_loaded(host: str | None = None, timeout: float = 2.0) -> list[str]:
    """Models Ollama holds in memory right now, or [] if it is not running."""
    host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/ps", timeout=timeout) as response:
            payload = json.loads(response.read().decode())
    except (OSError, ValueError):
        return []
    return [str(model.get("name")) for model in payload.get("models") or [] if model.get("name")]


def unload_ollama(names: list[str]) -> list[str]:
    """Ask Ollama to unload ``names``; returns the ones it accepted."""
    binary = shutil.which("ollama")
    if not binary:
        return []
    done = []
    for name in names:
        try:
            result = subprocess.run([binary, "stop", name], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            done.append(name)
    return done


def top_apps(limit: int = 5, processes=None) -> list[tuple[str, int]]:
    """The apps using the most memory, with helper processes counted under their app."""
    import psutil

    totals: dict[str, int] = defaultdict(int)
    own = os.getpid()
    for process in processes if processes is not None else psutil.process_iter(["pid", "name", "exe", "memory_info"]):
        info = process.info if hasattr(process, "info") else process
        if info.get("pid") == own or not info.get("memory_info"):
            continue
        totals[app_name(info.get("exe") or "", info.get("name") or "")] += int(info["memory_info"].rss)
    return sorted(totals.items(), key=lambda item: item[1], reverse=True)[:limit]


def app_name(exe: str, name: str) -> str:
    """``/Applications/Google Chrome.app/.../Google Chrome Helper`` -> ``Google Chrome``."""
    for part in exe.split("/"):
        if part.endswith(".app"):
            return part[: -len(".app")]
    return name or exe.rsplit("/", 1)[-1] or "?"


def prepare_memory(out, target_bytes: int = MOE_TARGET_BYTES, wait_seconds: float = WAIT_SECONDS, available=None, interactive: bool | None = None) -> int:
    """Unload Ollama's models, then wait for ``target_bytes`` free. Returns what is free when the test starts."""
    from .backends.mlx_stream import available_memory

    available = available or (lambda: available_memory(True))
    loaded = ollama_loaded()
    if loaded:
        stopped = unload_ollama(loaded)
        if stopped:
            out.print(f"[{ACCENT}]memory[/]  unloaded from Ollama: {', '.join(stopped)}")
            time.sleep(1.0)
    free = available()
    if free >= target_bytes:
        out.print(f"[{ACCENT}]memory[/]  {free / 2**30:.1f} GB free, enough")
        return free
    if interactive is None:
        interactive = sys.stdin.isatty()
    out.print(
        f"[{WARN}]memory[/]  {free / 2**30:.1f} GB free; the test is fastest and fairest with "
        f"{target_bytes / 2**30:.0f} GB. These apps use the most:"
    )
    for name, size in top_apps():
        out.print(f"          {size / 2**30:5.1f} GB  {name}")
    if not interactive:
        out.print("[dim]          not waiting: no keyboard attached[/dim]")
        return free
    out.print("[dim]          close some of them and the test starts by itself. Enter starts it now.[/dim]")
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        free = available()
        out.print(f"\r          {free / 2**30:.1f} GB free ", end="")
        if free >= target_bytes:
            out.print(f"\n[{ACCENT}]memory[/]  {free / 2**30:.1f} GB free, starting")
            return free
        ready, _, _ = select.select([sys.stdin], [], [], 1.0)
        if ready:
            sys.stdin.readline()
            out.print(f"\n[{ACCENT}]memory[/]  starting with {free / 2**30:.1f} GB free")
            return free
    out.print(f"\n[{WARN}]memory[/]  still {free / 2**30:.1f} GB free after {wait_seconds:.0f} s; starting anyway")
    return free
