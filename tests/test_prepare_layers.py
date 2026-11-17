"""Layer-wise prepare: sharded safetensors, resume, checksums, bounded memory.

The checkpoint is built on disk. Nothing is downloaded.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from flowllm.engine import FlowLLM
from flowllm.manifest import Manifest
from flowllm.prepare import prepare
from flowllm.prepare_layers import prepare_layers
from flowllm.store import read_raw

from .helpers import save_tiny_qwen


def _write_checkpoint(directory: Path, tensors: dict[str, torch.Tensor], files: list[list[str]], layers: int, tie: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    total = 0
    count = len(files)
    for index, keys in enumerate(files, start=1):
        name = f"model-{index:05d}-of-{count:05d}.safetensors"
        save_file({key: tensors[key].contiguous() for key in keys}, str(directory / name))
        for key in keys:
            weight_map[key] = name
            tensor = tensors[key]
            total += int(tensor.numel()) * int(tensor.element_size())
    payload = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(payload), encoding="utf-8")
    config = {
        "model_type": "qwen2",
        "num_hidden_layers": layers,
        "tie_word_embeddings": tie,
        "hidden_size": 32,
        "vocab_size": 128,
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _layer_files(directory: Path, layers: int, rows: int, cols: int) -> None:
    torch.manual_seed(0)
    tensors = {}
    files = []
    for index in range(layers):
        key = f"model.layers.{index}.mlp.down_proj.weight"
        tensors[key] = torch.randn(rows, cols)
        files.append([key])
    tensors["model.embed_tokens.weight"] = torch.randn(16, cols)
    files.append(["model.embed_tokens.weight"])
    tensors["model.norm.weight"] = torch.randn(cols)
    files.append(["model.norm.weight"])
    _write_checkpoint(directory, tensors, files, layers=layers, tie=True)


def _shard_model(directory: Path, parts: int = 3) -> None:
    """Split ``model.safetensors`` so one layer's keys land in different files."""
    source = directory / "model.safetensors"
    tensors = load_file(str(source))
    keys = list(tensors)
    buckets: list[list[str]] = [[] for _ in range(parts)]
    for index, key in enumerate(keys):
        buckets[index % parts].append(key)
    source.unlink()
    weight_map = {}
    total = 0
    for index, group in enumerate(buckets, start=1):
        name = f"model-{index:05d}-of-{parts:05d}.safetensors"
        save_file({key: tensors[key] for key in group}, str(directory / name))
        for key in group:
            weight_map[key] = name
            total += int(tensors[key].numel()) * int(tensors[key].element_size())
    payload = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(payload), encoding="utf-8")


def _packed(directory: Path):
    manifest = Manifest.load(directory)
    blobs: dict[str, torch.Tensor] = {}
    metas: dict = {}
    for shard in manifest.shards:
        tensors, meta = read_raw(directory / shard.file)
        blobs.update(tensors)
        metas.update(meta)
    return blobs, metas


def _journal(directory: Path) -> dict:
    return json.loads((directory / "prepare_layers.json").read_text(encoding="utf-8"))


def test_streamed_int8_matches_the_in_memory_prepare(tmp_path):
    source = tmp_path / "hf"
    save_tiny_qwen(source, layers=2)
    classic = tmp_path / "classic"
    prepare(str(source), classic, quant="int8", storage_dtype=torch.float32)

    single = tmp_path / "single"
    prepare_layers(str(source), single, quant="int8", storage_dtype=torch.float32)
    left, left_meta = _packed(classic)
    right, right_meta = _packed(single)
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(left[key], right[key]), key
    assert left_meta == right_meta

    sharded = tmp_path / "sharded"
    shutil.copytree(source, sharded)
    _shard_model(sharded)
    # The round-robin split puts neighbouring keys in different files, so a
    # layer is assembled from more than one shard.
    streamed = tmp_path / "streamed"
    report = prepare_layers(str(sharded), streamed, quant="int8", storage_dtype=torch.float32)
    assert any(len(record["sources"]) > 1 for record in _journal(streamed)["shards"].values())
    got, got_meta = _packed(streamed)
    assert set(got) == set(left)
    for key in left:
        assert torch.equal(left[key], got[key]), key
    assert got_meta == left_meta
    assert report.weight_bytes > 0
    assert report.directory_bytes >= report.weight_bytes
    assert report.elapsed_s >= 0
    assert report.peak_rss_bytes >= report.rss_before_bytes
    assert report.source_verified == 3

    ids = torch.tensor([[3, 4, 5, 6]])
    reference = FlowLLM(classic, dtype="float32", attn_implementation="eager")
    candidate = FlowLLM(streamed, dtype="float32", attn_implementation="eager")
    try:
        expected = reference.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
        actual = candidate.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
    finally:
        reference.close()
        candidate.close()
    assert actual.sequences == expected.sequences


def test_single_file_prepare_still_loads_the_model(tmp_path, monkeypatch):
    source = tmp_path / "hf"
    save_tiny_qwen(source)

    def explode(*args, **kwargs):
        raise AssertionError("streamed a single file")

    monkeypatch.setattr(sys.modules["flowllm.prepare_layers"], "prepare_layers", explode)
    prepare(str(source), tmp_path / "out", storage_dtype=torch.float32)
    assert (tmp_path / "out" / "flowllm.json").is_file()


def test_sharded_prepare_does_not_load_the_model(tmp_path, monkeypatch):
    source = tmp_path / "hf"
    save_tiny_qwen(source, layers=2)
    _shard_model(source)

    def explode(*args, **kwargs):
        raise AssertionError("loaded the whole model")

    monkeypatch.setattr(sys.modules["flowllm.prepare"], "load_causal_lm", explode)
    manifest = prepare(str(source), tmp_path / "out", quant="int8", storage_dtype=torch.float32)
    assert manifest.quant == "int8"
    assert manifest.num_hidden_layers == 2
    assert (tmp_path / "out" / "config.json").is_file()
    assert (tmp_path / "out" / "tokenizer.json").is_file() or (tmp_path / "out" / "tokenizer_config.json").is_file()


def test_int4_is_grouped_and_attention_stays_int8(tmp_path):
    source = tmp_path / "hf"
    q = "model.layers.0.self_attn.q_proj.weight"
    k = "model.layers.0.self_attn.k_proj.weight"
    down = "model.layers.0.mlp.down_proj.weight"
    norm = "model.layers.0.input_layernorm.weight"
    tensors = {
        q: torch.randn(32, 256),
        k: torch.randn(32, 256),
        down: torch.randn(64, 256),
        norm: torch.randn(32),
    }
    # q is alone in the first file; k and down share the second; norm is last.
    # All four belong to layer_000, so the convert has to stitch three files.
    _write_checkpoint(source, tensors, [[q], [k, down], [norm]], layers=1, tie=True)
    out = tmp_path / "out"
    report = prepare_layers(str(source), out, quant="int4", storage_dtype=torch.float16)
    assert [shard.name for shard in report.manifest.shards] == ["layer_000"]
    assert _journal(out)["shards"]["layer_000"]["sources"] == [
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    _tensors, meta = read_raw(out / "shards" / "layer_000.safetensors")
    assert meta[q]["bits"] == 8
    assert meta[k]["bits"] == 8
    assert meta[down]["bits"] == 4
    assert meta[down]["group"] == 128
    assert meta[down]["zero"] is True
    assert "gptq" not in meta[down]
    assert norm not in meta
    assert _tensors[norm].dtype == torch.float16


def test_resume_rewrites_a_bad_checksum_and_a_changed_source(tmp_path):
    source = tmp_path / "hf"
    _layer_files(source, layers=4, rows=32, cols=64)
    out = tmp_path / "out"

    def stop(index, total, name):
        if index >= 2:
            raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32, on_shard=stop)
    assert not (out / "flowllm.json").is_file()
    assert len(_journal(out)["shards"]) == 2

    report = prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32)
    assert report.shards_skipped == 2
    assert report.shards_written == len(report.manifest.shards) - 2
    assert (out / "flowllm.json").is_file()
    for record in _journal(out)["shards"].values():
        digest = hashlib.sha256((out / record["file"]).read_bytes()).hexdigest()
        assert digest == record["sha256"]

    again = prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32)
    assert again.shards_written == 0
    assert again.shards_rewritten == 0
    assert again.verified == len(again.manifest.shards)

    target = out / "shards" / "layer_000.safetensors"
    original = _journal(out)["shards"]["layer_000"]["sha256"]
    blob = bytearray(target.read_bytes())
    blob[-20] ^= 0x5A
    target.write_bytes(blob)
    fixed = prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32)
    assert fixed.shards_rewritten == 1
    assert fixed.shards_written == 1
    assert _journal(out)["shards"]["layer_000"]["sha256"] == original
    assert hashlib.sha256(target.read_bytes()).hexdigest() == original

    weight = next(source.glob("model-*.safetensors"))
    raw = bytearray(weight.read_bytes())
    raw[-1] ^= 0x11
    weight.write_bytes(raw)
    changed = prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32)
    assert changed.shards_written >= 1
    recorded = _journal(out)["sources"][weight.name]["sha256"]
    assert recorded == hashlib.sha256(weight.read_bytes()).hexdigest()


def test_peak_held_does_not_grow_with_the_checkpoint(tmp_path):
    """Two layers and six layers of the same matrix must hold the same amount.

    RSS itself moves around with the allocator, so the bound that has to stay
    flat is the weight storage the converter keeps: one layer, then its packed
    copy. Six layers that were loaded together would be about three times that.
    """
    small_src = tmp_path / "two"
    large_src = tmp_path / "six"
    _layer_files(small_src, layers=2, rows=1024, cols=1024)
    _layer_files(large_src, layers=6, rows=1024, cols=1024)
    small = prepare_layers(str(small_src), tmp_path / "two-out", quant="int8", storage_dtype=torch.float32)
    large = prepare_layers(str(large_src), tmp_path / "six-out", quant="int8", storage_dtype=torch.float32)
    assert small.max_held_bytes > 0
    assert large.max_held_bytes == small.max_held_bytes
    assert large.max_held_bytes * 2 < large.source_bytes
    assert large.directory_bytes > large.weight_bytes
    assert large.elapsed_s < 120
    assert large.peak_rss_bytes > 0


def test_published_checksum_and_a_truncated_shard(tmp_path):
    source = tmp_path / "hf"
    _layer_files(source, layers=1, rows=8, cols=16)
    shard = sorted(source.glob("*.safetensors"))[0]
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    sidecar = source / f"{shard.name}.sha256"
    sidecar.write_text(("0" * 64) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="published checksum"):
        prepare_layers(str(source), tmp_path / "bad", quant=None, storage_dtype=torch.float32)
    sidecar.write_text(digest + "\n", encoding="utf-8")
    report = prepare_layers(str(source), tmp_path / "ok", quant=None, storage_dtype=torch.float32)
    assert report.source_verified == len(list(source.glob("*.safetensors")))

    broken = tmp_path / "broken"
    _layer_files(broken, layers=1, rows=8, cols=16)
    victim = sorted(broken.glob("*.safetensors"))[0]
    victim.write_bytes(b"\xff" * 8)
    with pytest.raises(ValueError, match="header"):
        prepare_layers(str(broken), tmp_path / "nope", storage_dtype=torch.float32)


def test_checksum_files_and_hub_metadata(tmp_path):
    from flowllm.prepare_layers import _published_sha256

    digest = "ab" * 32
    (tmp_path / "model.safetensors.sha256").write_text(f"{digest}  model.safetensors\n", encoding="utf-8")
    assert _published_sha256(tmp_path, "model.safetensors") == digest

    meta = tmp_path / ".huggingface" / "download"
    meta.mkdir(parents=True)
    (tmp_path / "model.safetensors.sha256").unlink()
    (meta / "model.safetensors.metadata").write_text(
        json.dumps({"etag": digest, "commit_hash": "ignored"}),
        encoding="utf-8",
    )
    assert _published_sha256(tmp_path, "model.safetensors") == digest
    (meta / "plain.safetensors.metadata").write_text(json.dumps({"etag": "sha1-not-a-file-hash"}), encoding="utf-8")
    assert _published_sha256(tmp_path, "plain.safetensors") is None

    snapshot = tmp_path / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (meta / "weights.safetensors.metadata").write_text(
        json.dumps({"oid": "sha256:" + digest}),
        encoding="utf-8",
    )
    assert _published_sha256(snapshot, "weights.safetensors") == digest


def test_tied_head_is_omitted_and_an_expert_is_its_own_file(tmp_path):
    source = tmp_path / "hf"
    embed = "model.embed_tokens.weight"
    head = "lm_head.weight"
    expert = "model.layers.1.mlp.experts.3.down_proj.weight"
    norm = "model.norm.weight"
    tensors = {
        embed: torch.randn(8, 16),
        head: torch.randn(8, 16),
        expert: torch.randn(8, 16),
        norm: torch.randn(16),
    }
    files = [[embed, head], [expert], [norm]]
    _write_checkpoint(source, tensors, files, layers=2, tie=True)
    tied = prepare_layers(str(source), tmp_path / "tied", storage_dtype=torch.float32)
    names = [shard.name for shard in tied.manifest.shards]
    assert "lm_head" not in names
    assert "layer_001_expert_003" in names
    expert_shard = tied.manifest.shard("layer_001_expert_003")
    assert expert_shard.layer == 1
    assert expert_shard.expert == 3
    assert expert_shard.kind == "expert"

    untied_src = tmp_path / "untied"
    _write_checkpoint(untied_src, tensors, files, layers=2, tie=False)
    untied = prepare_layers(str(untied_src), tmp_path / "untied-out", storage_dtype=torch.float32)
    assert "lm_head" in [shard.name for shard in untied.manifest.shards]


def test_refuses_a_different_quant_and_an_overlapping_directory(tmp_path):
    source = tmp_path / "hf"
    _layer_files(source, layers=1, rows=8, cols=16)
    out = tmp_path / "out"
    prepare_layers(str(source), out, quant="int8", storage_dtype=torch.float32)
    with pytest.raises(RuntimeError, match="output directory"):
        prepare_layers(str(source), out, quant="int4", storage_dtype=torch.float32)
    assert _journal(out)["quant"] == "int8"
    with pytest.raises(ValueError, match="overlaps"):
        prepare_layers(str(source), source, storage_dtype=torch.float32)


def test_module_command(tmp_path):
    from flowllm.prepare_layers import main

    source = tmp_path / "hf"
    _layer_files(source, layers=1, rows=8, cols=16)
    out = tmp_path / "out"
    code = main([str(source), "--out", str(out), "--quant", "int8", "--dtype", "float32"])
    assert code == 0
    manifest = Manifest.load(out)
    assert manifest.quant == "int8"
    assert manifest.storage_dtype == "float32"
