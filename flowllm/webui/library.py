"""What is on disk: prepared models, raw Hugging Face downloads, reports."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from ..manifest import Manifest, is_prepared

# Sizes are the float16 download on the Hugging Face hub. prepare holds the
# float16 weights in RAM, so anything above 7B swaps on a 16 GB machine.
SUGGESTED = [
    {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "params": "0.5B", "download": "1 GB"},
    {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "params": "1.5B", "download": "3 GB"},
    {"repo": "Qwen/Qwen2.5-3B-Instruct", "params": "3B", "download": "6 GB"},
    {"repo": "Qwen/Qwen2.5-7B-Instruct", "params": "7B", "download": "15 GB"},
]
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


@dataclass
class ModelEntry:
    name: str
    path: str
    kind: str  # "prepared" (flowllm can run it) or "download" (raw Hugging Face files)
    size_bytes: int
    source: str = ""
    quant: str | None = None
    model_type: str = ""
    layers: int = 0

    def to_json(self) -> dict:
        return asdict(self)


def valid_repo(repo: str) -> bool:
    return bool(_REPO.match(repo or "")) and ".." not in repo


def target_dir(repo: str, quant: str | None, cache: Path) -> Path:
    """Where ``prepare`` writes ``repo``. One directory per quant."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo.split("/")[-1]).strip("-") or "model"
    suffix = f"-{quant}" if quant else ""
    return cache / "models" / f"{slug}{suffix}"


def scan_prepared(roots: list[str]) -> list[ModelEntry]:
    """Prepared models in each root and one level below it."""
    seen: set[Path] = set()
    found: list[ModelEntry] = []
    for root in roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        candidates = [base, *_children(base)]
        for child in list(candidates[1:]):
            candidates.extend(_children(child))
        for directory in candidates:
            resolved = directory.resolve()
            if resolved in seen or not is_prepared(directory):
                continue
            seen.add(resolved)
            found.append(_prepared_entry(directory))
    return sorted(found, key=lambda entry: (entry.source.lower(), entry.name.lower()))


def scan_downloads(hub: Path | None = None) -> list[ModelEntry]:
    """Model repos in the Hugging Face cache that have a config.json."""
    hub = hub or hub_cache()
    if not hub.is_dir():
        return []
    found = []
    for repo_dir in sorted(hub.glob("models--*")):
        snapshots = sorted((repo_dir / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime)
        snapshot = next((s for s in reversed(snapshots) if (s / "config.json").is_file()), None)
        # Speech and vision checkpoints share the cache; prepare only splits text LMs.
        if snapshot is None or not _causal_lm(snapshot / "config.json"):
            continue
        repo = repo_dir.name[len("models--"):].replace("--", "/")
        found.append(
            ModelEntry(
                name=repo,
                path=str(snapshot),
                kind="download",
                size_bytes=dir_size(repo_dir / "blobs"),
                source=repo,
                model_type=_model_type(snapshot / "config.json"),
            )
        )
    return found


def hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return home / "hub"


def dir_size(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                continue
    return total


def list_reports(results_dir: str) -> list[dict]:
    """Self-test runs, newest first."""
    base = Path(results_dir).expanduser()
    if not base.is_dir():
        return []
    reports = []
    for folder in base.iterdir():
        data = folder / "results.json"
        if folder.is_dir() and data.is_file():
            reports.append({"id": folder.name, "modified": data.stat().st_mtime})
    return sorted(reports, key=lambda item: item["modified"], reverse=True)


def read_report(results_dir: str, report_id: str) -> dict:
    """One self-test run as table rows. ``report_id`` must be a folder name."""
    if not report_id or "/" in report_id or report_id.startswith("."):
        raise ValueError("bad report id")
    path = Path(results_dir).expanduser() / report_id / "results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [_report_row(step) for step in payload.get("steps") or []]
    environment = payload.get("environment") or {}
    return {
        "id": report_id,
        "started": payload.get("started"),
        "quick": payload.get("quick"),
        "repeats": payload.get("repeats"),
        "tokens": payload.get("tokens"),
        "machine": _machine(environment),
        "rows": [row for row in rows if row is not None],
    }


def _machine(environment: dict) -> str:
    parts = [str(environment.get("chip") or environment.get("processor") or "")]
    version = re.search(r"ProductVersion:\s*(\S+)", str(environment.get("macos") or ""))
    if version:
        parts.append(f"macOS {version.group(1)}")
    if environment.get("torch"):
        parts.append(f"torch {environment['torch']}")
    if environment.get("device"):
        parts.append(str(environment["device"]))
    return ", ".join(part for part in parts if part)


def _report_row(step: dict) -> dict | None:
    name = str(step.get("name") or "")
    if name.startswith("prepare"):
        return None
    bench = step.get("bench") or {}
    row = {
        "name": name,
        "status": step.get("status"),
        "tokens_per_second": bench.get("tokens_per_second"),
        "tokens_per_second_std": bench.get("tokens_per_second_std"),
        "ttft_seconds": bench.get("ttft_seconds"),
        "placement": bench.get("placement"),
        "text": _clean(bench.get("text") or step.get("text") or ""),
        "error": _first_line(step.get("error") or step.get("reason") or ""),
    }
    if "agreement" in step:
        row["agreement"] = step.get("agreement")
        row["cosine"] = step.get("cosine")
    return row


def _clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|.\x08", "", str(text))
    return " ".join(text.split())[:200]


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()[:300]
    return ""


def _children(path: Path) -> list[Path]:
    try:
        return [child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")]
    except OSError:
        return []


def _prepared_entry(directory: Path) -> ModelEntry:
    manifest = Manifest.load(directory)
    return ModelEntry(
        name=directory.name,
        path=str(directory),
        kind="prepared",
        size_bytes=dir_size(directory),
        source=_repo_name(manifest.source),
        quant=manifest.quant,
        model_type=manifest.model_type,
        layers=manifest.num_hidden_layers,
    )


def _repo_name(source: str) -> str:
    """A hub snapshot path reads as its repo id; anything else is unchanged."""
    match = re.search(r"models--([^/]+?)--([^/]+)/snapshots/", source or "")
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return source


def _causal_lm(config: Path) -> bool:
    try:
        payload = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return any(str(name).endswith("ForCausalLM") for name in payload.get("architectures") or [])


def _model_type(config: Path) -> str:
    try:
        return str(json.loads(config.read_text(encoding="utf-8")).get("model_type") or "")
    except (OSError, json.JSONDecodeError):
        return ""
