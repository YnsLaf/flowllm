#!/bin/sh
# FlowLLM installer for macOS and Linux.
#
# Finds Python 3.10+, creates a private virtualenv (so an old system pip is
# never asked to do an editable install), upgrades pip inside that env, and
# links `flowllm` onto ~/.local/bin. Running it again updates flowllm.
#
#   curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
#
# From a git checkout, ./install.sh installs that checkout instead of GitHub.
#
# Settings (environment variables):
#   FLOWLLM_VENV    where the virtualenv goes (default ~/.local/share/flowllm/venv)
#   FLOWLLM_EXTRAS  optional extras, comma separated: mlx, llamacpp, app
#                   (default: mlx on Apple Silicon, none elsewhere)
#
# Uninstall: rm -rf ~/.local/share/flowllm ~/.local/bin/flowllm
set -eu

REPO="https://github.com/YnsLaf/flowllm/archive/refs/heads/main.tar.gz"
VENV="${FLOWLLM_VENV:-$HOME/.local/share/flowllm/venv}"
BIN_DIR="${HOME}/.local/bin"

if [ -z "${FLOWLLM_EXTRAS+set}" ]; then
    if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
        FLOWLLM_EXTRAS="mlx"
    else
        FLOWLLM_EXTRAS=""
    fi
fi

say() { printf '\033[1;36m==>\033[0m %s\n' "$1"; }
fail() { printf '\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }

python_ok() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

pick_python() {
    for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && python_ok "$candidate"; then
            command -v "$candidate"
            return 0
        fi
    done
    return 1
}

say "Installing FlowLLM"

if ! PY="$(pick_python)"; then
    current=""
    if command -v python3 >/dev/null 2>&1; then
        current="$(python3 --version 2>&1)"
    fi
    printf '\033[1;31mError:\033[0m flowllm needs Python 3.10 or newer.\n' >&2
    if [ -n "$current" ]; then
        printf '       This python3 is %s.\n' "$current" >&2
    fi
    if [ "$(uname)" = "Darwin" ]; then
        cat >&2 <<'EOF'

macOS system Python is often 3.9, and its pip (21.x) cannot install this package.
Install a current Python, then run this installer again:

  brew install python

or download it from https://www.python.org/downloads/macos/

EOF
    else
        cat >&2 <<'EOF'

Install Python 3.10 or newer from your package manager, then run this installer again.
On Debian/Ubuntu: sudo apt install python3.12 python3.12-venv

EOF
    fi
    exit 1
fi
say "Using $PY ($("$PY" --version 2>&1))"

# A checkout next to this script is installed in place. curl | sh has no checkout.
SOURCE="$REPO"
if [ -n "${0:-}" ] && [ -f "$0" ]; then
    SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
    if [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
        SOURCE="$SCRIPT_DIR"
        say "Installing the checkout at $SOURCE"
    fi
fi

say "Creating $VENV"
if ! "$PY" -m venv "$VENV"; then
    fail "could not create a virtualenv with $PY. On Debian/Ubuntu: sudo apt install python3-venv"
fi
# The venv's pip is current enough for pyproject installs. Upgrade it anyway
# so an old ensurepip wheel is not what resolves the package.
"$VENV/bin/python" -m pip install --upgrade "pip>=23" "setuptools>=64" wheel

if [ "$(uname)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    say "No NVIDIA driver detected; installing the CPU build of PyTorch"
    "$VENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

TARGET="$SOURCE"
if [ -n "$FLOWLLM_EXTRAS" ]; then
    case "$SOURCE" in
        /*) TARGET="$SOURCE[$FLOWLLM_EXTRAS]" ;;
        *) TARGET="flowllm[$FLOWLLM_EXTRAS] @ $SOURCE" ;;
    esac
    case ",$FLOWLLM_EXTRAS," in
        *,llamacpp,*)
            if [ "$(uname)" = "Darwin" ]; then
                export CMAKE_ARGS="${CMAKE_ARGS:--DGGML_METAL=on}"
            fi
            ;;
    esac
    say "Installing flowllm with extras: $FLOWLLM_EXTRAS"
else
    say "Installing flowllm"
fi
# An earlier install of the same version would count as up to date.
"$VENV/bin/python" -m pip uninstall -y -q flowllm >/dev/null 2>&1 || true
"$VENV/bin/python" -m pip install "$TARGET"

mkdir -p "$BIN_DIR"
ln -sfn "$VENV/bin/flowllm" "$BIN_DIR/flowllm"

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
        if [ "$(uname)" = "Darwin" ]; then
            rc="$HOME/.zprofile"
        else
            rc="$HOME/.bashrc"
        fi
        if ! grep -q 'flowllm installer: PATH' "$rc" 2>/dev/null; then
            printf '\n# flowllm installer: PATH\nexport PATH="%s:$PATH"\n' "$BIN_DIR" >> "$rc"
        fi
        say "Added $BIN_DIR to PATH in $rc"
        echo "    Open a new terminal, or run: export PATH=\"$BIN_DIR:\$PATH\""
        ;;
esac

say "Done. Start it with: flowllm"
"$BIN_DIR/flowllm" --version
