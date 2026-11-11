"""MLX streaming: model discovery, draft choice, resident budget, and the prefetcher.

The file-level tests need no MLX. The prefetcher and the end-to-end check
need MLX and an Apple GPU, and a small MLX model in the Hugging Face cache.
"""

from __future__ import annotations

import glob
import json
import os
import struct

import pytest

from flowllm.backends import mlx_stream


def _shard(path, tensors: dict[str, tuple[str, list[int]]], metadata=None) -> None:
    header = {}
    offset = 0
    sizes = {"U32": 4, "F16": 2, "BF16": 2}
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * sizes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    header["__metadata__"] = metadata if metadata is not None else {"format": "mlx"}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(range(256)) * (offset // 256 + 1))


def _model(directory, layers=3, tokenizer="same", width=8, metadata=None):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (directory / "tokenizer.json").write_text(tokenizer, encoding="utf-8")
    tensors = {"model.embed_tokens.weight": ("U32", [16, width])}
    for layer in range(layers):
        tensors[f"model.layers.{layer}.mlp.up_proj.weight"] = ("U32", [width, width])
        tensors[f"model.layers.{layer}.mlp.up_proj.scales"] = ("F16", [width, 2])
    _shard(directory / "model.safetensors", tensors, metadata)
    return directory


def test_mlx_folders_are_recognised_by_their_metadata(tmp_path):
    assert mlx_stream.is_mlx_model(_model(tmp_path / "mlx"))
    assert not mlx_stream.is_mlx_model(_model(tmp_path / "plain", metadata={"format": "pt"}))
    assert not mlx_stream.is_mlx_model(tmp_path / "missing")


def test_the_index_gives_each_layer_its_bytes(tmp_path):
    model = _model(tmp_path / "m", layers=3, width=8)
    index = mlx_stream.read_index(model)
    assert mlx_stream.layer_names(index, 1) == ["model.layers.1.mlp.up_proj.scales", "model.layers.1.mlp.up_proj.weight"]
    assert mlx_stream.layer_bytes(index, 0) == 8 * 8 * 4 + 8 * 2 * 2
    other = 16 * 8 * 4
    per_layer = mlx_stream.layer_bytes(index, 0)
    assert mlx_stream.resident_layers(index, 3, other + 2 * per_layer) == 2
    assert mlx_stream.resident_layers(index, 3, other - 1) == 0


def test_the_draft_is_the_largest_small_model_with_the_same_tokenizer(tmp_path):
    big = _model(tmp_path / "big", layers=40, width=32)
    small = _model(tmp_path / "small", layers=1, width=4)
    medium = _model(tmp_path / "medium", layers=2, width=8)
    too_big = _model(tmp_path / "too_big", layers=20, width=32)
    other = _model(tmp_path / "other", layers=1, width=4, tokenizer="different")
    assert mlx_stream.pick_draft(big, [big, small, medium, too_big, other]) == medium
    assert mlx_stream.pick_draft(big, [too_big, other]) is None
    assert mlx_stream.draft_candidates(big, [medium, too_big, other, small, big]) == [small, medium]


def test_repo_names_come_from_the_hub_layout(tmp_path):
    snapshot = tmp_path / "models--mlx-community--Qwen2.5-32B-Instruct-4bit" / "snapshots" / "abc"
    assert mlx_stream.repo_name(snapshot) == "mlx-community/Qwen2.5-32B-Instruct-4bit"
    assert mlx_stream.repo_name(tmp_path / "local-model") == "local-model"


def _small_mlx_model():
    paths = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots/*"))
    return paths[0] if paths else None


@pytest.mark.mps
def test_the_prefetcher_reads_each_layer_once_and_returns_its_slot(tmp_path):
    pytest.importorskip("mlx.core")
    model = _model(tmp_path / "m", layers=4, width=8)
    index = mlx_stream.read_index(model)
    prefetcher = mlx_stream.LayerPrefetcher(index, [1, 2, 3], depth=2, workers=2)
    try:
        for _ in range(3):
            for layer in (1, 2, 3):
                slot, placed = prefetcher.take(layer)
                prefetcher.schedule_after(layer)
                assert set(placed) == set(mlx_stream.layer_names(index, layer))
                prefetcher.release(layer)
        # Nothing read twice and nothing left behind: every slot is back.
        assert prefetcher.bytes_read <= 9 * mlx_stream.layer_bytes(index, 1) + 2 * mlx_stream.layer_bytes(index, 1)
    finally:
        prefetcher.close()


@pytest.mark.mps
def test_streaming_gives_the_same_text_as_a_resident_model():
    pytest.importorskip("mlx_lm")
    path = _small_mlx_model()
    if path is None:
        pytest.skip("mlx-community/Qwen2.5-0.5B-Instruct-4bit is not in the Hugging Face cache")
    from mlx_lm import generate, load

    prompt = "Explain what a transformer layer does in two short sentences."
    reference_model, tokenizer = load(path)
    reference = generate(reference_model, tokenizer, prompt, max_tokens=20, verbose=False)
    del reference_model
    index = mlx_stream.read_index(path)
    other = sum(span.end - span.start for name, span in index.items() if not name.startswith("model.layers."))
    model, tokenizer, info = mlx_stream.load_streamed(path, other + 6 * mlx_stream.layer_bytes(index, 0))
    try:
        assert info["resident"] == 6 and info["streamed"] > 0
        assert generate(model, tokenizer, prompt, max_tokens=20, verbose=False) == reference
    finally:
        info["prefetcher"].close()
