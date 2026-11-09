#!/bin/sh
# FlowLLM installer for macOS and Linux.
#
# Installs FlowLLM into its own environment with pipx, from the GitHub
# repository (the package name on pip is "flowllm").
#
# Usage: curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
set -e

REPO="git+https://github.com/YnsLaf/flowllm.git"

say() { printf '\033[1;36m==>\033[0m %s\n' "$1"; }
fail() { printf '\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }

say "Installing FlowLLM"

if ! command -v python3 >/dev/null 2>&1; then
    if [ "$(uname)" = "Darwin" ]; then
        fail "Python 3 was not found. Run 'xcode-select --install' (or 'brew install python') and start this installer again."
    fi
    fail "Python 3 was not found. Install it with your package manager and start this installer again."
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    fail "FlowLLM needs Python 3.10 or newer. You have $(python3 --version 2>&1)."
fi
say "Found $(python3 --version 2>&1)"

if ! command -v pipx >/dev/null 2>&1; then
    say "Installing pipx"
    if command -v brew >/dev/null 2>&1; then
        brew install pipx
    elif command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
        sudo apt-get install -y pipx || python3 -m pip install --user pipx
    else
        python3 -m pip install --user pipx
    fi
    python3 -m pipx ensurepath >/dev/null 2>&1 || pipx ensurepath >/dev/null 2>&1 || true
fi

PIPX="pipx"
command -v pipx >/dev/null 2>&1 || PIPX="python3 -m pipx"

say "Installing flowllm"
# shellcheck disable=SC2086
$PIPX install --force "$REPO"

say "Done. Start it with: flowllm"
echo "    (If the command is not found, open a new terminal window first.)"
echo "    CPU-only machines: see the README for the CPU torch wheel."
