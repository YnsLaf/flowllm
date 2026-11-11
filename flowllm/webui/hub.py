"""Search Hugging Face for models, size them up, and remove local ones.

Search and repo details are the only requests the page sends off this
machine, and only when the user types a query or opens a result.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..backends.gguf_files import _hub_cache
from ..manifest import is_prepared
from .library import valid_repo

KINDS = {"mlx": "mlx", "gguf": "gguf"}
_WEIGHTS = (".safetensors", ".gguf", ".bin", ".npz")


def search(query: str, kind: str = "mlx", limit: int = 24, api=None) -> list[dict]:
    """Models matching ``query``, most downloaded first. ``kind`` is mlx, gguf, or all."""
    query = (query or "").strip()
    if not query:
        return []
    if kind not in (*KINDS, "all"):
        raise ValueError("kind must be mlx, gguf, or all")
    api = api or _api()
    found = api.list_models(
        search=query,
        filter=KINDS.get(kind),
        sort="downloads",
        direction=-1,
        limit=max(1, min(int(limit), 50)),
    )
    return [_summary(model) for model in found]


def repo_details(repo: str, api=None) -> dict:
    """File sizes for one repo: the total, and each GGUF file on its own."""
    if not valid_repo(repo):
        raise ValueError("not a Hugging Face repo id")
    api = api or _api()
    info = api.model_info(repo, files_metadata=True)
    files = [(s.rfilename, int(s.size or 0)) for s in info.siblings or []]
    tags = list(getattr(info, "tags", None) or [])
    ggufs = [
        {"file": name, "size_bytes": size}
        for name, size in sorted(files, key=lambda item: item[1])
        # Later shards of a split file cannot be loaded on their own.
        if name.endswith(".gguf") and ("-of-" not in name or "-00001-of-" in name)
    ]
    return {
        "repo": repo,
        "kind": _kind(tags, bool(ggufs)),
        "total_bytes": sum(size for _name, size in files),
        "weight_bytes": sum(size for name, size in files if name.endswith(_WEIGHTS)),
        "gguf_files": ggufs,
        "pipeline": getattr(info, "pipeline_tag", None),
    }


def pull_args(repo: str, filename: str | None) -> list[str]:
    """Arguments for ``flowllm pull``, validated."""
    if not valid_repo(repo):
        raise ValueError("not a Hugging Face repo id")
    args = ["pull", repo, "--no-banner"]
    if filename:
        if "/" in filename or ".." in filename or not filename.endswith(".gguf"):
            raise ValueError("pick one of the listed .gguf files")
        args += ["--file", filename]
    return args


def removable_root(path: str, prepared_dirs: list[str], hub: Path | None = None) -> Path:
    """The folder that deleting ``path`` would remove, or ValueError.

    A model in the Hugging Face cache is removed as its whole repo folder.
    A prepared flowllm folder is removed only when it is one the page
    listed. Ollama's store and anything else is refused: those are not
    flowllm's to delete.
    """
    target = Path(path).expanduser().resolve()
    hub = (hub or _hub_cache()).resolve()
    if target.is_relative_to(hub) and target != hub:
        repo = hub / target.relative_to(hub).parts[0]
        if repo.name.startswith("models--") and repo.is_dir():
            return repo
    if str(target) in {str(Path(p).resolve()) for p in prepared_dirs} and is_prepared(target):
        return target
    raise ValueError("only Hugging Face downloads and prepared flowllm models can be deleted here")


def remove(root: Path) -> int:
    """Delete ``root`` and return the bytes it held."""
    from .library import dir_size

    size = dir_size(root)
    shutil.rmtree(root)
    return size


def _summary(model) -> dict:
    tags = list(getattr(model, "tags", None) or [])
    return {
        "repo": model.id,
        "downloads": int(getattr(model, "downloads", 0) or 0),
        "likes": int(getattr(model, "likes", 0) or 0),
        "pipeline": getattr(model, "pipeline_tag", None),
        "kind": _kind(tags, False),
    }


def _kind(tags: list[str], has_gguf: bool) -> str:
    if "mlx" in tags:
        return "mlx"
    if "gguf" in tags or has_gguf:
        return "gguf"
    return "other"


def _api():
    from huggingface_hub import HfApi

    return HfApi()
