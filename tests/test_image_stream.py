"""Streaming a list of blocks from safetensors gives the same output as keeping them in memory.

image_stream.py runs in mflux's environment, but its block streaming needs
only MLX, so it is tested here on a tiny stack of layers saved the way
mflux saves Qwen-Image (``transformer_blocks.N....``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def _image_stream():
    path = Path(__file__).resolve().parents[1] / "flowllm" / "backends" / "image_stream.py"
    spec = importlib.util.spec_from_file_location("flowllm_image_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def __call__(self, x, scale=1.0):
        return x + scale * self.down(nn.gelu(self.up(x)))


class Stack(nn.Module):
    def __init__(self, width: int, count: int):
        super().__init__()
        self.transformer_blocks = [Block(width) for _ in range(count)]

    def __call__(self, x):
        for block in self.transformer_blocks:
            x = block(x, scale=0.5)
        return x


def _saved(tmp_path, count=6, width=32):
    from mlx.utils import tree_flatten

    mx.random.seed(0)
    model = Stack(width, count)
    mx.eval(model.parameters())
    folder = tmp_path / "transformer"
    folder.mkdir()
    flat = dict(tree_flatten(model.parameters()))
    # Two shards, like mflux's numbered files.
    names = sorted(flat)
    mx.save_safetensors(str(folder / "0.safetensors"), {k: flat[k] for k in names[: len(names) // 2]})
    mx.save_safetensors(str(folder / "1.safetensors"), {k: flat[k] for k in names[len(names) // 2 :]})
    return model, folder


@pytest.mark.mps
@pytest.mark.parametrize("keep", [0, 2, 6])
def test_streamed_blocks_give_the_same_output(tmp_path, keep):
    stream = _image_stream()
    reference, folder = _saved(tmp_path)
    x = mx.random.normal((2, 5, 32))
    expected = reference(x)

    model = Stack(32, 6)
    model.load_weights(str(folder / "0.safetensors"), strict=False)
    model.load_weights(str(folder / "1.safetensors"), strict=False)
    ms = stream._mlx_stream()
    index = ms.read_index(folder, "*.safetensors")
    reader = stream.stream_blocks(model.transformer_blocks, index, "transformer_blocks.", keep=keep, depth=2, workers=2)
    try:
        for _ in range(3):  # streaming wraps around for the next pass
            assert mx.allclose(model(x), expected, atol=1e-5).item()
        streamed = 6 - keep
        if streamed:
            assert reader.bytes_read >= 3 * streamed * ms.layer_bytes(index, keep, "transformer_blocks.")
        else:
            assert reader is None
    finally:
        if reader is not None:
            reader.close()


def test_resident_blocks_are_counted_with_the_given_prefix(tmp_path):
    stream = _image_stream()
    _model, folder = _saved(tmp_path)
    ms = stream._mlx_stream()
    index = ms.read_index(folder, "*.safetensors")
    per_block = ms.layer_bytes(index, 0, "transformer_blocks.")
    assert ms.resident_layers(index, 6, 3 * per_block, "transformer_blocks.") == 3
    assert ms.resident_layers(index, 6, 0, "transformer_blocks.") == 0
