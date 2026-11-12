"""Finding prepared models for the home screen."""

from __future__ import annotations

import torch

from flowllm.models import scan_prepared
from flowllm.prepare import prepare

from .helpers import save_tiny_qwen


def test_scan_finds_prepared_models_one_level_down(tmp_path):
    source = tmp_path / "hf"
    save_tiny_qwen(source)
    prepare(source, tmp_path / "cache" / "models" / "tiny-int8", quant="int8", storage_dtype=torch.float32)
    prepare(source, tmp_path / "cache" / "tiny-fp", storage_dtype=torch.float32)
    found = scan_prepared([str(tmp_path / "cache"), str(tmp_path / "missing")])
    assert [entry.name for entry in found] == ["tiny-fp", "tiny-int8"]
    assert {entry.name: entry.quant for entry in found} == {"tiny-fp": None, "tiny-int8": "int8"}
    assert all(entry.size_bytes > 0 and entry.layers == 2 for entry in found)
