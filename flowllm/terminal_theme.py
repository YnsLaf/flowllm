"""flowllm's look in the macOS Terminal app, only while flowllm runs.

When flowllm runs in Apple's Terminal, the tab it runs in switches to a
"flowllm" profile (dark blue-green, frosted: translucent with a blur) and
switches back when flowllm exits. Nothing else changes: not the default
profile, not other windows. On a Mac that has not seen flowllm before, the
profile is added once from a .terminal file, the way Terminal imports
profiles; the window that import opens is closed again.

Only Apple's Terminal is touched (TERM_PROGRAM=Apple_Terminal), only when
output goes to a terminal, and FLOWLLM_NO_THEME=1 turns it off. Anything
that fails, such as macOS refusing Terminal automation, is ignored: the
look is a nicety, never a reason for a command to fail.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

PROFILE = "flowllm"
# Colours as in the logo; the background is 78 % opaque, with a blur.
BACKGROUND = ("#0A1517", 0.78)
BLUR = 0.65
TEXT = "#E7EEF2"
BOLD = "#FFFFFF"
CURSOR = "#2EC4B6"
SELECTION = ("#1F6F78", 0.6)


def wanted(env=None, stream=None) -> bool:
    env = os.environ if env is None else env
    stream = sys.stdout if stream is None else stream
    if sys.platform != "darwin" or env.get("TERM_PROGRAM") != "Apple_Terminal" or env.get("FLOWLLM_NO_THEME") == "1":
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _color(hex_rgb: str, alpha: float | None = None) -> bytes:
    """An NSColor archived the way Terminal stores profile colours."""
    r, g, b = (int(hex_rgb[i : i + 2], 16) / 255 for i in (1, 3, 5))
    rgb = f"{r:.10g} {g:.10g} {b:.10g}" + (f" {alpha:g}" if alpha is not None else "")
    archive = {
        "$archiver": "NSKeyedArchiver",
        "$version": 100000,
        "$objects": [
            "$null",
            {"NSRGB": rgb.encode() + b"\x00", "NSColorSpace": 1, "$class": plistlib.UID(2)},
            {"$classname": "NSColor", "$classes": ["NSColor", "NSObject"]},
        ],
        "$top": {"root": plistlib.UID(1)},
    }
    return plistlib.dumps(archive, fmt=plistlib.FMT_BINARY)


def profile_document() -> bytes:
    """The .terminal file for the flowllm profile.

    No font and no window size: the tab keeps the user's, and switching
    profiles does not resize the window.
    """
    profile = {
        "name": PROFILE,
        "type": "Window Settings",
        "ProfileCurrentVersion": 2.07,
        "BackgroundColor": _color(*BACKGROUND),
        "BackgroundBlur": BLUR,
        "BackgroundSettingsForInactiveWindows": False,
        "TextColor": _color(TEXT),
        "TextBoldColor": _color(BOLD),
        "CursorColor": _color(CURSOR),
        "SelectionColor": _color(*SELECTION),
        # The title is flowllm's own (name, version, CPU, memory): none of
        # what Terminal adds by itself, such as the folder, the process
        # name or the window size.
        "ShowComponentsWhenTabHasCustomTitle": False,
        "ShowRepresentedURLInTitle": False,
        "ShowRepresentedURLPathInTitle": False,
        "ShowActiveProcessInTitle": False,
        "ShowActiveProcessArgumentsInTitle": False,
        "ShowShellCommandInTitle": False,
        "ShowTTYNameInTitle": False,
        "ShowDimensionsInTitle": False,
        "ShowWindowSettingsNameInTitle": False,
        "ShowCommandKeyInTitle": False,
        "ShowWorkingDirectoryInTabTitle": False,
        "ShowActiveProcessInTabTitle": False,
    }
    return plistlib.dumps(profile, fmt=plistlib.FMT_XML)


def _osascript(script: str, timeout: float = 5.0) -> str | None:
    try:
        done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def has_profile() -> bool:
    return _osascript(f'tell application "Terminal" to exists settings set {_quote(PROFILE)}') == "true"


def outdated_profile() -> bool:
    """A profile from before the title settings: it still shows the window size."""
    answer = _osascript(f'tell application "Terminal" to get title displays window size of settings set {_quote(PROFILE)}')
    return answer == "true"


def remove_profile() -> None:
    _osascript(f'tell application "Terminal" to delete settings set {_quote(PROFILE)}')


def install_profile(cache: Path | None = None) -> bool:
    """Add the profile to Terminal, closing the window the import opens."""
    cache = cache or Path.home() / ".cache" / "flowllm"
    cache.mkdir(parents=True, exist_ok=True)
    document = cache / f"{PROFILE}.terminal"
    document.write_bytes(profile_document())
    before = _osascript('tell application "Terminal" to get id of every window') or ""
    try:
        subprocess.run(["open", "-g", str(document)], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    for _ in range(20):
        if has_profile():
            break
        time.sleep(0.25)
    else:
        return False
    known = {part.strip() for part in before.split(",") if part.strip()}
    # The import opened one new window with a fresh shell; close that one only.
    _osascript(
        'tell application "Terminal"\n'
        "  repeat with w in windows\n"
        f"    if {{{', '.join(sorted(known)) or '0'}}} does not contain (id of w) then\n"
        f"      if name of current settings of selected tab of w is {_quote(PROFILE)} and not busy of selected tab of w then close w\n"
        "    end if\n"
        "  end repeat\n"
        "end tell"
    )
    return True


class TerminalTheme:
    """``with TerminalTheme(): ...`` shows flowllm's look in this Terminal tab, then restores it."""

    def __init__(self, env=None, stream=None):
        self.enabled = wanted(env, stream)
        self.previous: str | None = None
        self.tty: str | None = None

    def __enter__(self):
        if not self.enabled:
            return self
        try:
            self.tty = os.ttyname(sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            return self
        import threading

        # Each AppleScript call takes 0.1 to 0.2 s; the command starts meanwhile.
        self._switch = threading.Thread(target=self._apply, name="flowllm-theme", daemon=True)
        self._switch.start()
        return self

    def _apply(self) -> None:
        if has_profile() and outdated_profile():
            remove_profile()
        if not has_profile() and not install_profile():
            return
        self.previous = _osascript(
            'tell application "Terminal"\n'
            "  repeat with w in windows\n"
            "    repeat with t in tabs of w\n"
            f"      if tty of t is {_quote(self.tty)} then\n"
            # "before" is an AppleScript keyword, so the name is longer.
            "        set previousName to name of current settings of t\n"
            f"        set current settings of t to settings set {_quote(PROFILE)}\n"
            "        return previousName\n"
            "      end if\n"
            "    end repeat\n"
            "  end repeat\n"
            "end tell"
        )

    def __exit__(self, *exc):
        switch = getattr(self, "_switch", None)
        if switch is not None:
            switch.join(timeout=15)
        if self.previous and self.previous != PROFILE and self.tty:
            _osascript(
                'tell application "Terminal"\n'
                "  repeat with w in windows\n"
                "    repeat with t in tabs of w\n"
                f"      if tty of t is {_quote(self.tty)} then set current settings of t to settings set {_quote(self.previous)}\n"
                "    end repeat\n"
                "  end repeat\n"
                "end tell"
            )
        return False
