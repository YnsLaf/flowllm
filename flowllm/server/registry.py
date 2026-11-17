"""Models the terminal app already knows how to fetch, with the sizes it prints.

Byte counts are not derived here. A string such as ``about 0.4 GB`` is the
self-test's own wording, copied through. Exact bytes come from the hub, via
``GET /v1/models/resolve``, and only from there.
"""

from __future__ import annotations

from typing import Any

# Cited, not measured by this module. The CLI help and docs/moe-experts.md
# both call the MLX MoE folder 17.2 GB. docs/image-streaming.md calls
# mflux-community/qwen-image-2512-mflux-q4 27.6 GB.
_MLX_SIZE = "17.2 GB"
_IMAGE_REPO = "mflux-community/qwen-image-2512-mflux-q4"
_IMAGE_SIZE = "27.6 GB"


def entries() -> list[dict[str, Any]]:
    from flowllm.selftest import MOE_MLX, _GGUF, _OLLAMA

    found: list[dict[str, Any]] = []
    for label, (repo, filename, size) in _GGUF.items():
        found.append(
            {
                "id": f"{repo}/{filename}",
                "repo": repo,
                "file": filename,
                "kind": "gguf",
                "download_size": size,
                "label": label,
            }
        )
    found.append(
        {
            "id": MOE_MLX,
            "repo": MOE_MLX,
            "file": None,
            "kind": "mlx",
            "download_size": _MLX_SIZE,
            "label": "moe-mlx",
        }
    )
    found.append(
        {
            "id": _IMAGE_REPO,
            "repo": _IMAGE_REPO,
            "file": None,
            "kind": "image",
            "download_size": _IMAGE_SIZE,
            "label": "qwen-image",
        }
    )
    for label, (tag, size) in _OLLAMA.items():
        found.append(
            {
                "id": f"ollama:{tag}",
                "repo": None,
                "file": None,
                "kind": "ollama",
                "download_size": size,
                "label": f"ollama-{label}",
            }
        )
    return found


def by_id() -> dict[str, dict[str, Any]]:
    return {entry["id"]: entry for entry in entries()}
