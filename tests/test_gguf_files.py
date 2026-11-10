"""Finding GGUF files: loose files, the Hugging Face cache, and Ollama blobs."""

from __future__ import annotations

import json

from flowllm.backends import gguf_files


def _gguf(path, size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * (size - 4))


def _ollama(root, name: str, tag: str, digest: str, namespace: str = "library") -> None:
    manifest = root / "manifests" / "registry.ollama.ai" / namespace / name / tag
    manifest.parent.mkdir(parents=True, exist_ok=True)
    layers = [
        {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:aaaa"},
        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"},
    ]
    manifest.write_text(json.dumps({"layers": layers}), encoding="utf-8")


def test_ollama_models_are_found_by_their_manifest(tmp_path):
    root = tmp_path / "ollama"
    _gguf(root / "blobs" / "sha256-1111", size=100)
    _ollama(root, "qwen2.5", "7b", "1111")
    _gguf(root / "blobs" / "sha256-2222")
    _ollama(root, "tiny", "latest", "2222", namespace="someone")
    # A manifest whose model blob is missing is skipped, not an error.
    _ollama(root, "gone", "1b", "3333")
    found = {entry.name: entry for entry in gguf_files.ollama_models(root)}
    assert set(found) == {"qwen2.5:7b", "someone/tiny:latest"}
    assert found["qwen2.5:7b"].size_bytes == 100
    assert found["qwen2.5:7b"].origin == "ollama"


def test_resolve_accepts_a_file_or_an_ollama_name(tmp_path):
    root = tmp_path / "ollama"
    _gguf(root / "blobs" / "sha256-1111")
    _ollama(root, "qwen2.5", "latest", "1111")
    loose = tmp_path / "model.gguf"
    _gguf(loose)
    not_gguf = tmp_path / "notes.gguf"
    not_gguf.write_text("hello", encoding="utf-8")
    assert gguf_files.resolve(str(loose)) == loose
    assert gguf_files.resolve("ollama:qwen2.5", root) == root / "blobs" / "sha256-1111"
    assert gguf_files.resolve("ollama:qwen2.5:latest", root) == root / "blobs" / "sha256-1111"
    assert gguf_files.resolve("ollama:missing:7b", root) is None
    assert gguf_files.resolve(str(not_gguf)) is None
    assert gguf_files.resolve(str(tmp_path / "models")) is None


def test_scan_reads_folders_the_hub_and_skips_later_shards(tmp_path):
    folder = tmp_path / "models"
    _gguf(folder / "a.gguf")
    _gguf(folder / "nested" / "b.gguf")
    _gguf(folder / "split-00001-of-00002.gguf")
    _gguf(folder / "split-00002-of-00002.gguf")
    hub = tmp_path / "hub"
    _gguf(hub / "models--Qwen--Tiny-GGUF" / "snapshots" / "abc" / "tiny-q4_k_m.gguf")
    names = {entry.name: entry.origin for entry in gguf_files.scan([str(folder)], hub=hub, ollama=tmp_path / "none")}
    assert names == {
        "a.gguf": "file",
        "b.gguf": "file",
        "split-00001-of-00002.gguf": "file",
        "Qwen/Tiny-GGUF/tiny-q4_k_m.gguf": "huggingface",
    }


def test_the_same_blob_is_listed_once(tmp_path):
    root = tmp_path / "ollama"
    _gguf(root / "blobs" / "sha256-1111")
    _ollama(root, "qwen2.5", "7b", "1111")
    _ollama(root, "qwen2.5", "latest", "1111")
    found = gguf_files.scan([], hub=tmp_path / "hub", ollama=root)
    assert len(found) == 1
