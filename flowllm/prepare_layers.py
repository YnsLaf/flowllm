"""Prepare a sharded Hugging Face checkpoint one layer at a time.

``prepare`` builds the model in memory. A 14B or 32B checkpoint does not fit
the RAM of a 16 GB machine, so this path never does that. It reads the
safetensors index, loads the tensors that belong to one output shard, writes
that shard in flowllm's layout, and drops them before the next shard.

int8 stores one symmetric scale per row. int4 stores groups of 128 along the
input dimension; attention, the embedding, and ``lm_head`` stay int8, the
same split ``split_quantized`` uses. The scales are measured from the stored
weights. The GPTQ pass in ``prepare`` needs a calibration forward of the
whole model, which this path does not run.

``prepare_layers.json`` records a sha256 of each finished output file and of
each source shard. The same command again checks those hashes, keeps files
that still match, and rewrites files that do not. The report has the bytes
on disk, the wall time, and the RSS sampled while converting.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import shutil
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .hardware import dtype_name, parse_dtype
from .io_advice import advise_sequential
from .manifest import MANIFEST_NAME, Manifest, Shard, classify_key, group_keys
from .quant import quant_metadata, split_quantized
from .ui import ACCENT, format_bytes

JOURNAL_NAME = "prepare_layers.json"
_HEADER_LIMIT = 64 * 1024 * 1024
_HASH_CHUNK = 8 * 1024 * 1024
_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".msgpack"}
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass
class PrepareReport:
    """What one ``prepare_layers`` run did.

    ``max_held_bytes`` is the most weight storage this process kept at once
    (the layer being converted, plus its packed copy). It does not grow with
    the number of layers. ``peak_rss_bytes`` is the process RSS sampled during
    the run, which also covers the quantizer's temporary buffers.
    """

    manifest: Manifest
    elapsed_s: float
    weight_bytes: int
    directory_bytes: int
    source_bytes: int
    peak_rss_bytes: int
    rss_before_bytes: int
    max_held_bytes: int
    shards_written: int
    shards_skipped: int
    shards_rewritten: int
    verified: int
    source_verified: int


def prepare_layers(
    source: str,
    out_dir: str | Path,
    quant: str | None = None,
    storage_dtype: torch.dtype = torch.float16,
    trust_remote_code: bool = False,
    on_shard=None,
    console=None,
) -> PrepareReport:
    """Write ``out_dir`` one shard at a time and return a report.

    ``source`` is a Hugging Face repo id or a local directory that contains
    ``config.json`` and safetensors weights. ``quant`` is ``None``, ``"int8"``,
    or ``"int4"``. An existing output of the same source and quant is resumed.
    """
    started = time.perf_counter()
    quant_name = _canonical_quant(quant)
    dtype_label = dtype_name(storage_dtype)
    source_dir, source_label = _locate(source)
    out = Path(out_dir).expanduser()
    _refuse_overlap(source_dir, out)

    weight_map = _weight_map(source_dir)
    config = _read_config(source_dir)
    tie = bool(config.get("tie_word_embeddings", False))
    groups = group_keys(list(weight_map), tie_word_embeddings=tie)
    order = _shard_order(groups)
    files = _source_files(weight_map)
    for name in files:
        _safe_join(source_dir, name)

    out.mkdir(parents=True, exist_ok=True)
    journal = _open_journal(out, source_label, quant_name, dtype_label)
    _copy_sidecars(source_dir, out, trust_remote_code=trust_remote_code)

    if console is not None:
        label = quant_name or "none"
        console.print(f"[dim]{len(order)} output shards from {len(files)} source files, quant {label}[/dim]")
        console.print(f"[dim]hashing {len(files)} source shards[/dim]")

    rewritten: set[str] = set()
    held = [0]
    written = 0
    total = len(order)
    with _RssProbe() as probe:
        source_verified = _hash_sources(source_dir, files, journal, rewritten)
        verified = _drop_stale_outputs(out, journal, groups, rewritten)
        _save_journal(out, journal)

        pending = [name for name in order if name not in journal["shards"]]
        manifest_path = out / MANIFEST_NAME
        if pending and manifest_path.is_file():
            # A half-converted directory must not look finished to the engine.
            manifest_path.unlink()

        for index, name in enumerate(order):
            if on_shard is not None:
                on_shard(index, total, name)
            if name in journal["shards"]:
                continue
            record = _convert_group(
                source_dir,
                out,
                name,
                groups[name],
                weight_map,
                quant_name,
                storage_dtype,
                held,
            )
            journal["shards"][name] = record
            _save_journal(out, journal)
            written += 1
            _release_heap()
        if on_shard is not None:
            on_shard(total, total, "done")
        manifest = _build_manifest(source_label, config, order, journal, quant_name, dtype_label, tie)
        manifest.save(out)

    weight_bytes = sum((out / journal["shards"][name]["file"]).stat().st_size for name in order)
    report = PrepareReport(
        manifest=manifest,
        elapsed_s=time.perf_counter() - started,
        weight_bytes=weight_bytes,
        directory_bytes=_tree_bytes(out),
        source_bytes=sum((source_dir / name).stat().st_size for name in files),
        peak_rss_bytes=probe.peak,
        rss_before_bytes=probe.before,
        max_held_bytes=held[0],
        shards_written=written,
        shards_skipped=total - written,
        shards_rewritten=sum(1 for name in rewritten if name in journal["shards"]),
        verified=verified,
        source_verified=source_verified,
    )
    if console is not None:
        summary, usage = format_report(report).split("\n", 1)
        console.print(f"[{ACCENT}]prepare[/]  {summary}")
        console.print(f"[dim]{usage}[/dim]")
    return report


def format_report(report: PrepareReport) -> str:
    """One short summary. Numbers come from the run that just finished."""
    replaced = ""
    if report.shards_rewritten:
        replaced = f", {report.shards_rewritten} replaced a file that failed its checksum"
    done = (
        f"{report.shards_written} written, {report.shards_skipped} already done, "
        f"{report.verified} checksums matched{replaced}"
    )
    usage = (
        f"disk {format_bytes(report.directory_bytes)} (weights {format_bytes(report.weight_bytes)}), "
        f"{report.elapsed_s:.1f} s, peak RSS {format_bytes(report.peak_rss_bytes)}, "
        f"held {format_bytes(report.max_held_bytes)}"
    )
    return done + "\n" + usage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m flowllm.prepare_layers",
        description="Convert a Hugging Face checkpoint one layer at a time.",
    )
    parser.add_argument("model", help="Hugging Face repo id or a local model directory")
    parser.add_argument("--out", required=True, help="directory to write")
    parser.add_argument("--quant", choices=("int8", "int4"), default=None)
    parser.add_argument("--dtype", default="float16", help="storage dtype: float16, bfloat16, or float32")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from .ui import console as make_console

    out = make_console()
    out.print(f"[{ACCENT}]prepare[/]  {args.model}")
    with Progress(
        SpinnerColumn(style=ACCENT),
        TextColumn("{task.description}"),
        BarColumn(bar_width=32),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=out,
    ) as progress:
        task = progress.add_task("checksums", total=1)

        def on_shard(index, total, name, _task=task):
            progress.update(_task, completed=index, total=max(total, 1), description=name)

        prepare_layers(
            args.model,
            args.out,
            quant=args.quant,
            storage_dtype=parse_dtype(args.dtype),
            trust_remote_code=args.trust_remote_code,
            on_shard=on_shard,
            console=out,
        )
    return 0


def _locate(source: str) -> tuple[Path, str]:
    path = Path(source).expanduser()
    if path.is_dir():
        return path.resolve(), str(path.resolve())
    if path.exists():
        raise ValueError(f"{path} is not a model directory")
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            source,
            allow_patterns=[
                "*.json",
                "*.txt",
                "*.model",
                "*.jinja",
                "*.py",
                "*.safetensors",
                "LICENSE*",
                "README*",
            ],
        )
    )
    return local, source


def _refuse_overlap(source_dir: Path, out: Path) -> None:
    left = source_dir.resolve()
    right = out.resolve()
    if left == right or left in right.parents or right in left.parents:
        raise ValueError("output directory overlaps the checkpoint; pick a separate --out")


def _read_config(directory: Path) -> dict:
    path = directory / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{directory} has no config.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _weight_map(directory: Path) -> dict[str, str]:
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        mapping = payload.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{index} has no weight_map")
        return {str(key): str(filename) for key, filename in mapping.items()}
    singles = sorted(path for path in directory.glob("*.safetensors") if path.is_file())
    if not singles:
        raise FileNotFoundError(
            f"{directory} has no .safetensors weights. "
            "Layer-wise prepare reads safetensors shards and does not load a pytorch .bin."
        )
    mapping: dict[str, str] = {}
    for path in singles:
        for name in _read_header(path):
            if name == "__metadata__":
                continue
            if name in mapping:
                raise ValueError(
                    f"{name} is in both {mapping[name]} and {path.name}, and there is no index"
                )
            mapping[name] = path.name
    if not mapping:
        raise ValueError(f"{directory} safetensors files contain no tensors")
    return mapping


def _source_files(weight_map: dict[str, str]) -> list[str]:
    return sorted(set(weight_map.values()))


def _read_header(path: Path) -> dict:
    """Parse a safetensors header and check that every tensor fits in the file."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name}: file is too small to be safetensors")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len <= 1 or header_len > _HEADER_LIMIT or 8 + header_len > size:
            raise ValueError(f"{path.name}: header length {header_len} does not fit in a {size}-byte file")
        blob = handle.read(header_len)
    if len(blob) != header_len:
        raise ValueError(f"{path.name}: header was cut off")
    try:
        header = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: safetensors header is not JSON") from exc
    base = 8 + header_len
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "data_offsets" not in info:
            raise ValueError(f"{path.name}: tensor {name} has no data_offsets")
        dtype = info.get("dtype")
        shape = info.get("shape")
        if dtype not in _DTYPE_BYTES or not isinstance(shape, list):
            raise ValueError(f"{path.name}: tensor {name} has dtype {dtype!r} shape {shape!r}")
        try:
            lo, hi = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"{path.name}: tensor {name} has bad offsets") from exc
        if lo < 0 or hi < lo or base + hi > size:
            raise ValueError(f"{path.name}: tensor {name} points outside the file")
        expect = _DTYPE_BYTES[dtype]
        for dim in shape:
            expect *= int(dim)
        if hi - lo != expect:
            raise ValueError(
                f"{path.name}: tensor {name} spans {hi - lo} bytes, {dtype} {shape} needs {expect}"
            )
    return header


def _safe_join(root: Path, name: str) -> Path:
    if not name or name.startswith(("/", "\\")) or ".." in Path(name).parts:
        raise ValueError(f"shard name {name!r} is not inside the model directory")
    path = (root / name).resolve()
    root_resolved = root.resolve()
    if path != root_resolved and root_resolved not in path.parents:
        raise ValueError(f"shard name {name!r} is not inside the model directory")
    if not path.is_file():
        raise FileNotFoundError(f"missing shard {name}")
    return path


def _copy_sidecars(source: Path, dest: Path, trust_remote_code: bool) -> None:
    for path in source.iterdir():
        if not path.is_file():
            continue
        if path.suffix == ".py" and not trust_remote_code:
            continue
        if path.suffix in _WEIGHT_SUFFIXES or "safetensors" in path.name:
            continue
        if path.name in (JOURNAL_NAME, MANIFEST_NAME):
            continue
        shutil.copy2(path, dest / path.name)


def _open_journal(out: Path, source: str, quant: str | None, dtype_label: str) -> dict:
    path = out / JOURNAL_NAME
    if not path.is_file():
        return _fresh_journal(source, quant, dtype_label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON") from exc
    if int(payload.get("version", 0)) != 1:
        raise ValueError(f"{path} is not a prepare_layers v1 journal")
    if (
        payload.get("source") != source
        or payload.get("quant") != quant
        or payload.get("storage_dtype") != dtype_label
    ):
        raise RuntimeError(
            f"{path} belongs to {payload.get('source')!r} "
            f"quant={payload.get('quant')!r} dtype={payload.get('storage_dtype')!r}. "
            f"This run is {source!r} quant={quant!r} dtype={dtype_label!r}. "
            "Pick a new output directory."
        )
    payload.setdefault("sources", {})
    payload.setdefault("shards", {})
    return payload


def _fresh_journal(source: str, quant: str | None, dtype_label: str) -> dict:
    return {
        "version": 1,
        "source": source,
        "quant": quant,
        "storage_dtype": dtype_label,
        "sources": {},
        "shards": {},
    }


def _save_journal(out: Path, journal: dict) -> None:
    path = out / JOURNAL_NAME
    _atomic_text(path, json.dumps(journal, indent=2) + "\n")


def _hash_sources(source_dir: Path, files: list[str], journal: dict, rewritten: set[str]) -> int:
    verified = 0
    changed: list[str] = []
    for filename in files:
        path = _safe_join(source_dir, filename)
        _read_header(path)
        digest = _sha256(path)
        published = _published_sha256(source_dir, filename)
        if published is not None and published != digest:
            raise ValueError(f"{filename} sha256 is {digest}, the published checksum is {published}")
        previous = journal["sources"].get(filename) or {}
        if previous.get("sha256") not in (None, digest):
            changed.append(filename)
        journal["sources"][filename] = {"sha256": digest, "bytes": path.stat().st_size}
        verified += 1
    if changed:
        for name, record in list(journal["shards"].items()):
            if any(filename in changed for filename in record.get("sources") or []):
                journal["shards"].pop(name, None)
                rewritten.add(name)
    return verified


def _drop_stale_outputs(out: Path, journal: dict, groups: dict[str, list[str]], rewritten: set[str]) -> int:
    """Forget journal entries whose file was removed, edited, or is for other keys."""
    matched = 0
    for name, record in list(journal["shards"].items()):
        keys = groups.get(name)
        if keys is None or sorted(record.get("keys") or []) != sorted(keys):
            journal["shards"].pop(name, None)
            continue
        path = out / record["file"]
        digest = record.get("sha256")
        if not isinstance(digest, str) or not path.is_file() or _sha256(path) != digest:
            journal["shards"].pop(name, None)
            if path.is_file():
                rewritten.add(name)
            continue
        _read_header(path)
        matched += 1
    return matched


def _convert_group(
    source_dir: Path,
    out: Path,
    name: str,
    keys: list[str],
    weight_map: dict[str, str],
    quant: str | None,
    storage_dtype: torch.dtype,
    held: list[int],
) -> dict:
    by_file: dict[str, list[str]] = {}
    for key in keys:
        filename = weight_map.get(key)
        if filename is None:
            raise KeyError(key)
        by_file.setdefault(filename, []).append(key)
    tensors: dict[str, torch.Tensor] = {}
    numel = 0
    for filename, file_keys in by_file.items():
        path = _safe_join(source_dir, filename)
        advise_sequential(path)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in file_keys:
                try:
                    # get_tensor can alias the mmap. Quantize runs after the
                    # file is closed, so the copy has to outlive the handle.
                    tensor = handle.get_tensor(key).clone()
                except Exception as exc:
                    raise RuntimeError(f"{filename} does not contain {key}") from exc
                tensors[key] = tensor
                numel += int(tensor.numel())
                _note(held, tensors)
        _drop_pages(path)
    _note(held, tensors)
    stored, meta = split_quantized(tensors, quant, storage_dtype)
    _note(held, tensors, stored)
    del tensors
    filename = f"shards/{name}.safetensors"
    dest = out / filename
    _write_tensors(dest, stored, meta)
    _read_header(dest)
    digest = _sha256(dest)
    del stored
    kind, layer, expert = classify_key(keys[0])
    return {
        "file": filename,
        "sha256": digest,
        "bytes": dest.stat().st_size,
        "keys": list(keys),
        "numel": numel,
        "kind": kind,
        "layer": layer,
        "expert": expert,
        "sources": sorted(by_file),
    }


def _write_tensors(path: Path, tensors: dict[str, torch.Tensor], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    try:
        save_file(tensors, str(tmp), metadata=quant_metadata(meta) or None)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _build_manifest(
    source: str,
    config: dict,
    order: list[str],
    journal: dict,
    quant: str | None,
    dtype_label: str,
    tie: bool,
) -> Manifest:
    shards: list[Shard] = []
    for name in order:
        record = journal["shards"][name]
        shards.append(
            Shard(
                name=name,
                file=record["file"],
                kind=record["kind"],
                keys=list(record["keys"]),
                numel=int(record["numel"]),
                layer=record.get("layer"),
                expert=record.get("expert"),
            )
        )
    return Manifest(
        source=source,
        model_type=str(config.get("model_type", "unknown")),
        num_hidden_layers=_layer_count(config, order),
        tie_word_embeddings=tie,
        storage_dtype=dtype_label,
        quant=quant,
        shards=shards,
    )


def _layer_count(config: dict, order: list[str]) -> int:
    if "num_hidden_layers" in config:
        return int(config["num_hidden_layers"])
    found = [int(name.split("_")[1]) for name in order if name.startswith("layer_")]
    if not found:
        return 0
    return max(found) + 1


def _published_sha256(directory: Path, filename: str) -> str | None:
    for candidate in _checksum_candidates(directory, filename):
        if not candidate.is_file():
            continue
        found = _parse_checksum_file(candidate)
        if found:
            return found
    return None


def _checksum_candidates(directory: Path, filename: str):
    yield directory / f"{filename}.sha256"
    yield directory / ".huggingface" / "download" / f"{filename}.metadata"
    if directory.parent.name == "snapshots":
        yield directory.parents[1] / ".huggingface" / "download" / f"{filename}.metadata"


def _parse_checksum_file(path: Path) -> str | None:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    if text[0] == "{":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        for key in ("sha256", "oid", "etag"):
            if key in payload and payload[key] is not None:
                cleaned = _as_sha256(str(payload[key]))
                if cleaned:
                    return cleaned
        return None
    for token in text.replace(",", " ").split():
        cleaned = _as_sha256(token)
        if cleaned:
            return cleaned
    return None


def _as_sha256(value: str) -> str | None:
    value = value.strip().strip('"').lower()
    if value.startswith("sha256:"):
        value = value[len("sha256:") :]
    if len(value) == 64 and all(char in "0123456789abcdef" for char in value):
        return value
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _note(held: list[int], *groups: dict[str, torch.Tensor]) -> None:
    total = 0
    for tensors in groups:
        for tensor in tensors.values():
            total += int(tensor.numel()) * int(tensor.element_size())
    if total > held[0]:
        held[0] = total


def _drop_pages(path: Path) -> None:
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    fadvise = getattr(os, "posix_fadvise", None)
    if advice is None or fadvise is None:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        fadvise(fd, 0, 0, advice)
    except OSError:
        return
    finally:
        os.close(fd)


def _release_heap() -> None:
    gc.collect()
    if os.name != "posix":
        return
    for library in ("libc.so.6", "libc.dylib"):
        try:
            lib = ctypes.CDLL(library)
        except OSError:
            continue
        trim = getattr(lib, "malloc_trim", None)
        if trim is None:
            return
        try:
            trim(0)
        except Exception:
            return
        return


def _tree_bytes(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def _canonical_quant(quant: str | None) -> str | None:
    if quant is None:
        return None
    key = quant.lower()
    if key in ("8bit", "int8"):
        return "int8"
    if key in ("4bit", "int4"):
        return "int4"
    raise ValueError(f"Unknown quant scheme {quant!r}. Use int8 or int4.")


def _shard_order(groups: dict[str, list[str]]) -> list[str]:
    # Same order as prepare(): embedding, layers, final norm, head.
    def sort_key(name: str):
        if name == "embed":
            return (0, 0, 0, name)
        if name.startswith("layer_"):
            layer = int(name.split("_")[1])
            expert = int(name.split("_")[3]) if "_expert_" in name else -1
            return (1, layer, expert, name)
        if name == "norm":
            return (2, 0, 0, name)
        if name == "lm_head":
            return (3, 0, 0, name)
        return (4, 0, 0, name)

    return sorted(groups, key=sort_key)


class _RssProbe:
    def __init__(self):
        self.proc = psutil.Process()
        self.before = int(self.proc.memory_info().rss)
        self.peak = self.before
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="prepare-rss", daemon=True)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._observe()
            self._stop.wait(0.05)

    def _observe(self) -> None:
        try:
            rss = int(self.proc.memory_info().rss)
        except Exception:
            return
        if rss > self.peak:
            self.peak = rss

    def __enter__(self) -> "_RssProbe":
        self._observe()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._observe()
        return False


if __name__ == "__main__":
    raise SystemExit(main())
