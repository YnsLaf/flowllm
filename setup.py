"""Legacy install path.

pip 21.2 and earlier (the pip that ships with some macOS system Pythons)
cannot do a PEP 660 editable install from pyproject.toml alone. A setup.py
lets ``pip install -e .`` fall back to the setuptools path. Modern
setuptools reads the rest of the metadata from pyproject.toml; older
setuptools get an explicit configuration below.
"""

import sys

MIN = (3, 10)

if sys.version_info < MIN:
    sys.stderr.write(
        "flowllm needs Python 3.10 or newer.\n"
        "This interpreter is Python %s.\n\n"
        "macOS system Python is often 3.9. Install a current one and try again:\n"
        "  brew install python\n"
        "or download it from https://www.python.org/downloads/macos/\n"
        % sys.version.split()[0]
    )
    raise SystemExit(1)

import re
from pathlib import Path

from setuptools import find_packages, setup

# The version lives in one place: flowllm/__init__.py.
_INIT = Path(__file__).resolve().parent / "flowllm" / "__init__.py"
VERSION = re.search(r'^__version__ = "([^"]+)"', _INIT.read_text(encoding="utf-8"), re.M).group(1)

_LEGACY = dict(
    name="flowllm",
    version=VERSION,
    description="Run Hugging Face LLMs by pinning the layers that fit and streaming the rest",
    python_requires=">=3.10",
    packages=find_packages(include=["flowllm*"]),
    package_data={"flowllm": ["csrc/*"]},
    install_requires=[
        "torch>=2.2",
        "transformers>=4.44,<5",
        "safetensors>=0.4",
        "huggingface_hub>=0.23",
        "rich>=13",
        "textual>=8",
        "psutil>=5.9",
        "numpy>=1.24",
        "matplotlib>=3.8",
    ],
    entry_points={"console_scripts": ["flowllm=flowllm.cli:main"]},
)


def _modern_setuptools() -> bool:
    try:
        import setuptools

        parts = []
        for piece in setuptools.__version__.split(".")[:2]:
            digits = "".join(ch for ch in piece if ch.isdigit())
            parts.append(int(digits or 0))
        return tuple(parts) >= (61, 0)
    except Exception:
        return False


if __name__ == "__main__":
    # setuptools 61+ reads [project] from pyproject.toml. Passing the same
    # fields again is an error, so the legacy dict is only for older ones.
    setup() if _modern_setuptools() else setup(**_LEGACY)
