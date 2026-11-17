"""Resolve and download a Hugging Face model without guessing its size.

``resolve`` reads the hub's file metadata (a listing, not the weights) so
the app can show the total before anyone confirms. ``run_download`` then
fetches those files. The hub cache is never asked to start over:
``force_download`` stays false, and an ``.incomplete`` blob is counted as
bytes already on disk. The next call continues it.

hf_transfer and Xet are off while a download runs. Neither one reports
bytes as they arrive, so the progress events would sit at zero until a
file finished.
"""

from __future__ import annotations

import inspect
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from .errors import Cancelled, HubError
from .registry import by_id

_REPO = re.compile(r"^[^/\s]+/[^/\s]+$")
# The fake engine's stand-in. Not a model, and not a hub measurement.
FAKE_FILES = (
    {"path": "config.json", "bytes": 128},
    {"path": "model.safetensors", "bytes": 1024},
)
FAKE_DOWNLOAD_BYTES = 1152


class Spec:
    def __init__(self, raw: str, repo: str | None, file: str | None, kind: str, documented_size: str | None):
        self.raw = raw
        self.repo = repo
        self.file = file
        self.kind = kind
        self.documented_size = documented_size


def parse_model_id(model_id: str) -> Spec:
    """A registry id, ``owner/name``, or ``owner/name/file``.

    ``mlx:`` is the ref the model list uses for a hub folder. A local
    ``image:/path`` is not a download.
    """
    text = (model_id or "").strip()
    if not text:
        raise ValueError("id is empty")
    if text.startswith("mlx:"):
        text = text[len("mlx:") :]
    if text.startswith("image:"):
        rest = text[len("image:") :]
        if rest.startswith(("/", "~")):
            raise ValueError("that image path is already local; pass the Hugging Face repo id to download it")
        text = rest
    known = by_id().get(text)
    if known is not None:
        return Spec(text, known.get("repo"), known.get("file"), known["kind"], known.get("download_size"))
    if text.startswith("ollama:"):
        raise ValueError(f"{text} is not a registry id and not a Hugging Face repo")
    parts = text.split("/")
    if len(parts) < 2 or not _REPO.match("/".join(parts[:2])):
        raise ValueError("a Hugging Face id looks like owner/name")
    repo = "/".join(parts[:2])
    filename = "/".join(parts[2:]) or None
    kind = "gguf" if filename and filename.endswith(".gguf") else ("file" if filename else "snapshot")
    return Spec(text, repo, filename, kind, None)


def parse_quant(value) -> str | None:
    if value is None or value == "":
        return None
    if value not in {"int8", "int4"}:
        raise ValueError("quant must be int8, int4, or omitted")
    return value


def models_root() -> Path:
    return Path(os.environ.get("FLOWLLM_MODELS", str(Path.home() / "FlowLLM" / "models")))


def prepare_destination(repo: str, quant: str | None) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo).strip("-") or "model"
    if quant:
        slug = f"{slug}-{quant}"
    return models_root() / slug


def resolve_model(model_id: str, *, list_files: Callable | None = None, cached: Callable | None = None) -> dict:
    """File list and byte total. ``list_files`` hits the hub; ``cached`` only looks at disk."""
    spec = parse_model_id(model_id)
    if spec.kind == "ollama":
        return _ollama_view(spec)
    files_meta = (list_files or list_hub_files)(spec.repo, spec.file)
    probe = cached or default_cached
    files = []
    unknown = False
    download_bytes = 0
    cached_bytes = 0
    remaining = 0
    for item in files_meta:
        size = item.get("bytes")
        have, complete = probe(spec.repo, item["path"], item.get("etag"))
        have = int(have or 0)
        if isinstance(size, int) and have > size:
            # A complete file can stat a few bytes over a stale listing.
            # The hub's size is the one the sheet adds up.
            have = size
        if not isinstance(size, int):
            unknown = True
        else:
            download_bytes += size
            remaining += max(0, size - have)
        cached_bytes += have
        files.append(
            {
                "path": item["path"],
                "bytes": size if isinstance(size, int) else None,
                "cached_bytes": have,
                "complete": bool(complete),
            }
        )
    supported, reason = _prepare_ok(spec, files)
    return {
        "id": spec.raw,
        "repo": spec.repo,
        "file": spec.file,
        "kind": spec.kind,
        "source": "hub",
        "download_bytes": None if unknown else download_bytes,
        "cached_bytes": cached_bytes,
        "remaining_bytes": None if unknown else remaining,
        "files": files,
        "prepare_supported": supported,
        "prepare_reason": reason,
        "documented_size": spec.documented_size,
        "needs_download": unknown or remaining > 0 or not files,
        "fake": False,
    }


def fake_resolve(model_id: str) -> dict:
    """Same shape as ``resolve_model``, with the stand-in file list.

    ``fake`` is true on purpose. ``download_bytes`` is ``FAKE_DOWNLOAD_BYTES``
    for a checkpoint-shaped id and null for a GGUF or Ollama id, where the
    only size we will state is the registry's own string.
    """
    spec = parse_model_id(model_id)
    base = {
        "id": spec.raw,
        "repo": spec.repo,
        "file": spec.file,
        "kind": spec.kind,
        "source": "fake",
        "documented_size": spec.documented_size,
        "fake": True,
        "cached_bytes": 0,
    }
    if spec.kind in {"gguf", "ollama", "image"} or (spec.file or "").endswith(".gguf"):
        reason = "prepare_layers reads a Hugging Face checkpoint (config.json and safetensors), not this file"
        base.update(
            download_bytes=None,
            remaining_bytes=None,
            files=[],
            prepare_supported=False,
            prepare_reason=reason,
            needs_download=True,
        )
        return base
    files = [
        {"path": item["path"], "bytes": item["bytes"], "cached_bytes": 0, "complete": False}
        for item in FAKE_FILES
    ]
    base.update(
        download_bytes=FAKE_DOWNLOAD_BYTES,
        remaining_bytes=FAKE_DOWNLOAD_BYTES,
        files=files,
        prepare_supported=True,
        prepare_reason=None,
        needs_download=True,
    )
    return base


class Aggregator:
    """Sum per-file tqdm updates into one byte counter.

    Bytes already in the cache at the start are the baseline. ``speed`` is
    only the bytes that arrived during this run, divided by the seconds
    since the aggregator was created. It is null until both are non-zero,
    so a cached file does not show up as a download rate.
    """

    def __init__(self, files: list[dict], clock: Callable[[], float] | None = None):
        self.files = files
        self.clock = clock or time.monotonic
        self.t0 = self.clock()
        self.state: dict[str, int] = {}
        self.known: dict[str, int | None] = {}
        for item in files:
            size = item.get("bytes") if isinstance(item.get("bytes"), int) else None
            self.known[item["path"]] = size
            if item.get("complete") and size is not None:
                self.state[item["path"]] = size
            else:
                self.state[item["path"]] = int(item.get("cached_bytes") or 0)
        self.baseline = sum(self.state.values())
        self.label = files[0]["path"] if files else "download"

    def note(self, desc: str, done: int | None, total: int | None) -> bool:
        path = match_name(desc, list(self.state))
        if path is None:
            return False
        self.label = path
        if isinstance(done, int) and done >= 0:
            self.state[path] = done
        if isinstance(total, int) and total >= 0 and self.known.get(path) is None:
            self.known[path] = total
        return True

    def finish(self) -> None:
        """The fetch returned, so every sized file is complete."""
        for path, size in self.known.items():
            if isinstance(size, int):
                self.state[path] = size

    def view(self) -> tuple[int, int | None, float | None, float | None, str]:
        done = sum(self.state.values())
        if any(size is None for size in self.known.values()):
            total = None
            fraction = None
        else:
            total = sum(size or 0 for size in self.known.values())
            fraction = 1.0 if total == 0 else min(1.0, done / total)
        fresh = done - self.baseline
        elapsed = self.clock() - self.t0
        speed = (fresh / elapsed) if fresh > 0 and elapsed > 0 else None
        return done, total, speed, fraction, self.label


def match_name(desc: str, names: list[str]) -> str | None:
    text = (desc or "").strip().lstrip("…").strip()
    if text.endswith(":"):
        text = text[:-1].strip()
    if text in names:
        return text
    hits = [name for name in names if text.endswith(name) or name.endswith(text)]
    if len(hits) == 1:
        return hits[0]
    contained = [name for name in names if name and name in text]
    if len(contained) == 1:
        return contained[0]
    return None


def progress_event(agg: Aggregator, phase: str) -> dict:
    done, total, speed, fraction, label = agg.view()
    return {
        "type": "progress",
        "phase": phase,
        "fraction": fraction,
        "label": label,
        "bytes_done": done,
        "bytes_total": total,
        "speed": speed,
    }


def run_download(
    model_id: str,
    *,
    on_event: Callable[[dict], None],
    cancel,
    prepare: bool = False,
    quant: str | None = None,
    list_files: Callable | None = None,
    cached: Callable | None = None,
    fetch: Callable | None = None,
    prepare_fn: Callable | None = None,
    clock: Callable[[], float] | None = None,
    pull=None,
) -> dict:
    spec = parse_model_id(model_id)
    if cancel.is_set():
        raise Cancelled()
    if spec.kind == "ollama":
        tag = spec.raw.split(":", 1)[1]
        return (pull or pull_ollama)(tag, on_event, cancel, spec)
    info = resolve_model(model_id, list_files=list_files, cached=cached)
    if prepare and not info["prepare_supported"]:
        raise ValueError(info["prepare_reason"] or "this model cannot be prepared")
    on_event({"type": "log", "line": _size_line(info)})
    agg = Aggregator(info["files"], clock)
    on_event(progress_event(agg, "download"))

    def on_bytes(desc, done, total):
        if cancel.is_set():
            raise Cancelled()
        if agg.note(desc, done, total):
            on_event(progress_event(agg, "download"))

    local = (fetch or fetch_repo)(spec.repo, spec.file, on_bytes)
    if cancel.is_set():
        raise Cancelled()
    agg.finish()
    on_event(progress_event(agg, "download"))
    result = {
        "id": spec.raw,
        "repo": spec.repo,
        "path": str(local),
        "download_bytes": info["download_bytes"],
        "fake": False,
    }
    if prepare:
        result["prepare"] = _prepare(spec.repo, local, quant, on_event, cancel, prepare_fn)
    return result


def run_fake_download(model_id: str, *, on_event: Callable[[dict], None], prepare: bool = False, quant: str | None = None) -> dict:
    """Progress over the fake file list. Nothing is fetched and speed stays null.

    The clock is frozen so a jump from zero to the fixture size is not
    reported as a rate.
    """
    info = fake_resolve(model_id)
    if prepare and not info["prepare_supported"]:
        raise ValueError(info["prepare_reason"] or "this model cannot be prepared")
    on_event({"type": "log", "line": "fake engine: no download", "fake": True})
    agg = Aggregator(info["files"], clock=lambda: 0.0)

    def emit(phase: str) -> None:
        event = progress_event(agg, phase)
        event["fake"] = True
        on_event(event)

    emit("download")
    for item in info["files"]:
        if isinstance(item.get("bytes"), int):
            agg.note(item["path"], item["bytes"], item["bytes"])
    agg.finish()
    emit("download")
    result = {
        "fake": True,
        "id": info["id"],
        "repo": info["repo"],
        "path": None,
        "download_bytes": info["download_bytes"],
    }
    if prepare:
        emit_prepare = {
            "type": "progress",
            "phase": "prepare",
            "fraction": 1.0,
            "label": "fake",
            "bytes_done": None,
            "bytes_total": None,
            "speed": None,
            "fake": True,
        }
        on_event(emit_prepare)
        result["prepare"] = {"fake": True, "quant": quant}
    return result


def list_hub_files(repo: str, only: str | None) -> list[dict]:
    """Sibling listing with sizes. This is the hub API, not a file download."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise HubError("huggingface_hub is not installed") from exc
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except Exception as exc:
        raise _hub_error(repo, exc) from exc
    files = []
    for sib in info.siblings or []:
        name = getattr(sib, "rfilename", None) or (sib.get("rfilename") if isinstance(sib, dict) else None)
        if not name or (only and name != only):
            continue
        size = getattr(sib, "size", None) if not isinstance(sib, dict) else sib.get("size")
        etag = getattr(sib, "blob_id", None) if not isinstance(sib, dict) else sib.get("blob_id")
        files.append(
            {
                "path": name,
                "bytes": int(size) if isinstance(size, int) and not isinstance(size, bool) else None,
                "etag": etag if isinstance(etag, str) else None,
            }
        )
    if only and not files:
        raise HubError(f"{repo} has no file {only}", status=404)
    return files


def default_cached(repo: str, filename: str, etag: str | None) -> tuple[int, bool]:
    complete = complete_bytes(repo, filename)
    if complete is not None:
        return complete, True
    return incomplete_bytes(repo, etag), False


def complete_bytes(repo: str, filename: str) -> int | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    found = try_to_load_from_cache(repo, filename)
    if not isinstance(found, str):
        return None
    path = Path(found)
    if path.is_file():
        return path.stat().st_size
    return None


def incomplete_bytes(repo: str, etag: str | None, *, cache_dir: Path | None = None) -> int:
    """Size of the hub's partial blob, or 0. The next download appends to it."""
    if not etag:
        return 0
    path = _blob_dir(repo, cache_dir) / f"{etag}.incomplete"
    if path.is_file():
        return path.stat().st_size
    return 0


def snapshot_cached(repo: str) -> bool:
    folder = _repo_dir(repo) / "snapshots"
    if not folder.is_dir():
        return False
    return any(path.name == "config.json" and path.is_file() for path in folder.rglob("config.json"))


def fetch_repo(repo: str, filename: str | None, on_bytes: Callable) -> str:
    with capture_byte_progress(on_bytes):
        if filename:
            from huggingface_hub import hf_hub_download

            return str(hf_hub_download(repo, filename, **_resume_kwargs(hf_hub_download)))
        from huggingface_hub import snapshot_download

        return str(snapshot_download(repo, **_resume_kwargs(snapshot_download)))


def pull_ollama(tag: str, on_event: Callable, cancel, spec: Spec) -> dict:
    """``ollama pull``. Its text log is not parsed into a byte count."""
    import shutil
    import subprocess

    binary = shutil.which("ollama")
    if binary is None:
        raise FileNotFoundError("ollama is not installed")
    proc = subprocess.Popen(
        [binary, "pull", tag],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if cancel.is_set():
            proc.kill()
            raise Cancelled()
        line = line.strip()
        if line:
            on_event({"type": "log", "line": line})
    code = proc.wait()
    if cancel.is_set():
        raise Cancelled()
    if code != 0:
        raise RuntimeError(f"ollama pull exited {code}")
    return {"id": spec.raw, "repo": None, "path": None, "download_bytes": None, "fake": False, "documented_size": spec.documented_size}


@contextmanager
def capture_byte_progress(on_bytes: Callable) -> Iterator[None]:
    """Forward each file's byte tqdm to ``on_bytes(desc, done, total)``.

    The CLI bridge shortens names to fit a column. The API matches on the
    full filename, so this hook keeps it. Bars are disabled: the events
    are the progress UI.
    """
    from flowllm.download import quiet_libraries

    quiet_libraries()
    previous = {
        "HF_HUB_ENABLE_HF_TRANSFER": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"),
        "HF_HUB_DISABLE_XET": os.environ.get("HF_HUB_DISABLE_XET"),
        "HF_HUB_DISABLE_PROGRESS_BARS": os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"),
    }
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    patched = _patch_tqdm(on_bytes)
    try:
        yield
    finally:
        _restore_tqdm(patched)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _resume_kwargs(fn) -> dict:
    """Do not start the file over.

    The hub resumes an ``.incomplete`` blob unless ``force_download`` is set.
    ``resume_download=True`` is a deprecated alias that only warns, so it is
    not passed.
    """
    params = inspect.signature(fn).parameters
    if "force_download" not in params:
        return {}
    return {"force_download": False}


def _prepare(repo, local, quant, on_event, cancel, prepare_fn) -> dict:
    out = prepare_destination(repo, quant)

    def on_shard(index, total, name):
        if cancel.is_set():
            raise Cancelled()
        fraction = (index / total) if total else None
        on_event(
            {
                "type": "progress",
                "phase": "prepare",
                "fraction": fraction,
                "label": name,
                "bytes_done": None,
                "bytes_total": None,
                "speed": None,
            }
        )

    report = (prepare_fn or _call_prepare_layers)(str(local), out, quant, on_shard)
    return _prepare_payload(report, out)


def _call_prepare_layers(source: str, out: Path, quant: str | None, on_shard):
    from flowllm.prepare_layers import prepare_layers

    return prepare_layers(source, out, quant=quant, on_shard=on_shard)


def _prepare_payload(report, out: Path) -> dict:
    if isinstance(report, dict):
        payload = dict(report)
        payload.setdefault("path", str(out))
        payload.setdefault("fake", False)
        return payload
    return {
        "path": str(out),
        "quant": report.manifest.quant,
        "layers": report.manifest.num_hidden_layers,
        "elapsed_s": report.elapsed_s,
        "weight_bytes": report.weight_bytes,
        "directory_bytes": report.directory_bytes,
        "source_bytes": report.source_bytes,
        "peak_rss_bytes": report.peak_rss_bytes,
        "max_held_bytes": report.max_held_bytes,
        "shards_written": report.shards_written,
        "shards_skipped": report.shards_skipped,
        "shards_rewritten": report.shards_rewritten,
        "fake": False,
    }


def _prepare_ok(spec: Spec, files: list[dict]) -> tuple[bool, str | None]:
    if spec.kind in {"gguf", "ollama", "image"} or (spec.file or "").endswith(".gguf"):
        return False, "prepare_layers reads a Hugging Face checkpoint (config.json and safetensors), not this file"
    names = {item["path"] for item in files}
    if "config.json" in names and any(name.endswith(".safetensors") for name in names):
        return True, None
    return False, "prepare_layers needs config.json and at least one safetensors file"


def _ollama_view(spec: Spec) -> dict:
    return {
        "id": spec.raw,
        "repo": None,
        "file": None,
        "kind": "ollama",
        "source": "registry",
        "download_bytes": None,
        "cached_bytes": None,
        "remaining_bytes": None,
        "files": [],
        "prepare_supported": False,
        "prepare_reason": "an Ollama tag is pulled by ollama, not prepared as a checkpoint",
        "documented_size": spec.documented_size,
        "needs_download": True,
        "fake": False,
    }


def _size_line(info: dict) -> str:
    total = info.get("download_bytes")
    cached = info.get("cached_bytes")
    if not isinstance(total, int):
        return "the hub did not report a total size; the download will still report bytes as each file starts"
    line = f"hub reports {total} bytes"
    if isinstance(cached, int) and cached:
        line += f", {cached} already in the cache; the download resumes"
    return line


def _hub_error(repo: str, exc: Exception) -> HubError:
    name = type(exc).__name__
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if code == 401:
        return HubError(f"the hub refused access to {repo}", status=502)
    if code == 404 or name in {"RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError"}:
        return HubError(f"no Hugging Face repo {repo}", status=404)
    return HubError(f"could not read {repo} from the hub: {name}: {exc}", status=502)


def _repo_dir(repo: str, cache_dir: Path | None = None) -> Path:
    if cache_dir is None:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_dir = Path(HF_HUB_CACHE)
        except ImportError:
            cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    return Path(cache_dir) / f"models--{repo.replace('/', '--')}"


def _blob_dir(repo: str, cache_dir: Path | None) -> Path:
    return _repo_dir(repo, cache_dir) / "blobs"


def _patch_tqdm(on_bytes: Callable):
    classes = []
    for cls in (_hub_tqdm(), _auto_tqdm()):
        if cls is not None and cls not in classes:
            classes.append(cls)
    saved = []
    for cls in classes:
        saved.append((cls, cls.__init__, cls.update, cls.close))

        def _init(self, *args, _orig=cls.__init__, **kwargs):
            desc = kwargs.get("desc")
            total = kwargs.get("total")
            initial = kwargs.get("initial") or 0
            unit = kwargs.get("unit")
            kwargs["disable"] = True
            _orig(self, *args, **kwargs)
            unit = getattr(self, "unit", None) or unit
            if str(unit or "") not in {"B", "b"}:
                self._flow_cb = None
                return
            self._flow_cb = on_bytes
            self._flow_desc = desc or getattr(self, "desc", None) or "download"
            self._flow_n = int(getattr(self, "n", 0) or initial or 0)
            total_now = getattr(self, "total", None) or total
            on_bytes(self._flow_desc, self._flow_n, int(total_now) if total_now else None)

        def _update(self, n=1, _orig=cls.update, **kwargs):
            try:
                _orig(self, n, **kwargs)
            except TypeError:
                _orig(self, n)
            if getattr(self, "_flow_cb", None) is None:
                return
            self._flow_n = int(getattr(self, "_flow_n", 0)) + int(n or 0)
            seen = getattr(self, "n", None)
            done = max(self._flow_n, int(seen or 0))
            total = getattr(self, "total", None)
            self._flow_cb(self._flow_desc, done, int(total) if total else None)

        def _close(self, _orig=cls.close, **kwargs):
            try:
                _orig(self, **kwargs)
            except TypeError:
                try:
                    _orig(self)
                except Exception:
                    return

        cls.__init__ = _init
        cls.update = _update
        cls.close = _close
    return saved


def _restore_tqdm(saved) -> None:
    for cls, init, update, close in saved:
        cls.__init__ = init
        cls.update = update
        cls.close = close


def _hub_tqdm():
    try:
        import huggingface_hub.utils as hub_utils

        return hub_utils.tqdm
    except Exception:
        return None


def _auto_tqdm():
    try:
        from tqdm.auto import tqdm

        return tqdm
    except Exception:
        return None
