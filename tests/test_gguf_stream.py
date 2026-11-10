"""GGUF layout parsing, the streamer, and the repack switch. No llama.cpp needed."""

from __future__ import annotations

import struct
import sys
import time
import types

import pytest

from flowllm.backends.gguf_layout import read_layout
from flowllm.backends.gguf_stream import GgufStreamer, no_weight_repack


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path, tensors: list[tuple[str, int]], alignment: int = 32) -> None:
    """A minimal GGUF: one alignment key, then tensors of the given byte sizes."""
    header = bytearray(b"GGUF") + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1)
    header += _string("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", alignment)
    offset = 0
    for name, size in tensors:
        header += _string(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<I", 0)
        header += struct.pack("<Q", offset)
        offset += size
    pad = (-len(header)) % alignment
    data = bytes(range(256)) * (offset // 256 + 1)
    path.write_bytes(bytes(header) + b"\0" * pad + data[:offset])


def test_layout_gives_each_block_its_byte_range(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(path, [("token_embd.weight", 4096), ("blk.0.attn_q.weight", 1024), ("blk.0.ffn_up.weight", 2048),
                       ("blk.1.attn_q.weight", 1024), ("output.weight", 512)])
    layout = read_layout(path)
    blocks = layout.blocks()
    assert [block.name for block in blocks] == ["blk.0", "blk.1"]
    assert blocks[0].size == 3072
    assert blocks[0].start == layout.data_start + 4096
    assert blocks[1].end == layout.tensor("output.weight").start
    assert layout.tensor("output.weight").end == layout.file_size
    assert layout.data_start % 32 == 0


def test_layout_rejects_a_file_that_is_not_gguf(tmp_path):
    path = tmp_path / "x.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(ValueError):
        read_layout(path)


def test_the_streamer_reads_the_blocks_in_passes_and_skips_the_embedding(tmp_path):
    path = tmp_path / "m.gguf"
    _write_gguf(path, [("token_embd.weight", 64 * 1024), ("blk.0.attn_q.weight", 32 * 1024),
                       ("blk.1.attn_q.weight", 32 * 1024)])
    streamer = GgufStreamer(path, chunk=8 * 1024)
    assert streamer.first_byte == read_layout(path).blocks()[0].start
    streamer.start()
    deadline = time.time() + 5
    while streamer.passes < 3 and time.time() < deadline:
        time.sleep(0.01)
    streamer.stop()
    assert streamer.passes >= 3
    per_pass = streamer.end_byte - streamer.first_byte
    assert per_pass == 64 * 1024
    assert streamer.bytes_read >= 3 * per_pass


def test_no_weight_repack_switches_the_default_params_and_restores_them(monkeypatch):
    class Params:
        use_extra_bufts = True

    native = types.SimpleNamespace(llama_model_default_params=lambda: Params())
    package = types.ModuleType("llama_cpp")
    package.llama_cpp = native
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_cpp", native)
    original = native.llama_model_default_params
    with no_weight_repack():
        assert native.llama_model_default_params().use_extra_bufts is False
    assert native.llama_model_default_params is original
    assert native.llama_model_default_params().use_extra_bufts is True
