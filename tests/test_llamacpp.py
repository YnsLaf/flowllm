"""The llama.cpp backend's plan and GGUF header reader. No library required."""

import struct
from pathlib import Path

from flowllm.backends.llamacpp import (
    LlamaCppSession,
    plan_residency,
    read_block_count,
    read_perf,
)


def test_a_file_that_fits_is_mlocked_and_fully_offloaded():
    plan = plan_residency(file_bytes=4_000_000_000, n_layers=28, pin_budget=6_000_000_000, gpu=True)
    assert plan["use_mmap"] is True
    assert plan["use_mlock"] is True
    assert plan["n_gpu_layers"] == -1
    assert plan["resident"] == "gpu"


def test_a_file_larger_than_the_budget_is_not_mlocked():
    file_bytes = 8_988_110_976  # Qwen2.5-14B Q4_K_M
    budget = 6 * 1024**3
    plan = plan_residency(file_bytes=file_bytes, n_layers=48, pin_budget=budget, gpu=True)
    assert plan["fits"] is False
    assert plan["use_mlock"] is False
    assert plan["use_mmap"] is True
    assert 0 < plan["n_gpu_layers"] < 48
    assert plan["resident"] == "partial"
    # The offload cannot claim more bytes than the budget.
    assert plan["n_gpu_layers"] * (file_bytes // 48) <= budget


def test_unified_memory_puts_every_block_on_the_gpu():
    # 7B Q4_K_M with 4.9 GB free: a partial offload would only move blocks
    # to the slower CPU, reading the same pages.
    plan = plan_residency(
        file_bytes=4_683_073_952, n_layers=28, pin_budget=4 * 1024**3, gpu=True,
        unified=True, gpu_limit=12 * 1024**3,
    )
    assert plan["n_gpu_layers"] == -1
    assert plan["use_mlock"] is False
    assert plan["resident"] == "gpu-paged"


def test_unified_memory_streams_a_file_above_the_metal_limit():
    # A 32B Q4_K_M on 16 GB: all-GPU ran macOS out of memory, a CPU run with
    # the streamer was the fastest correct one measured.
    file_bytes = 19_851_336_576
    plan = plan_residency(
        file_bytes=file_bytes, n_layers=64, pin_budget=6 * 1024**3, gpu=True, unified=True,
        gpu_limit=12 * 1024**3,
    )
    assert plan["n_gpu_layers"] == 0
    assert plan["use_mlock"] is False
    assert plan["resident"] == "stream"
    assert plan["stream"] is True


def test_a_14b_file_below_the_metal_limit_stays_on_the_gpu():
    plan = plan_residency(
        file_bytes=8_988_110_976, n_layers=48, pin_budget=8 * 1024**3, gpu=True, unified=True,
        gpu_limit=12 * 1024**3,
    )
    assert plan["n_gpu_layers"] == -1
    assert "stream" not in plan


def test_cpu_keeps_n_gpu_layers_at_zero():
    plan = plan_residency(file_bytes=500_000_000, n_layers=24, pin_budget=2_000_000_000, gpu=False)
    assert plan["n_gpu_layers"] == 0
    assert plan["use_mlock"] is True
    assert plan["resident"] == "pinned"


def test_unknown_layer_count_does_not_guess_a_partial_offload():
    plan = plan_residency(file_bytes=9_000_000_000, n_layers=None, pin_budget=6_000_000_000, gpu=True)
    assert plan["n_gpu_layers"] == 0
    assert plan["use_mlock"] is False
    assert plan["resident"] == "mmap"


def _gguf(path: Path, arch: str, blocks: int) -> None:
    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    blob = bytearray()
    blob += b"GGUF"
    blob += struct.pack("<I", 3)
    blob += struct.pack("<QQ", 0, 2)
    blob += string("general.architecture")
    blob += struct.pack("<I", 8)  # string
    blob += string(arch)
    blob += string(f"{arch}.block_count")
    blob += struct.pack("<I", 4)  # uint32
    blob += struct.pack("<I", blocks)
    path.write_bytes(blob)


def test_block_count_comes_from_the_gguf_header(tmp_path):
    path = tmp_path / "tiny.gguf"
    _gguf(path, "qwen2", 48)
    assert read_block_count(path) == 48
    assert read_block_count(tmp_path / "missing.gguf") is None
    (tmp_path / "not-gguf.bin").write_bytes(b"hello")
    assert read_block_count(tmp_path / "not-gguf.bin") is None


class _Perf:
    t_eval_ms = 250.0
    n_eval = 8
    t_p_eval_ms = 40.0


class _Ctx:
    ctx = object()


class _FakeLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._ctx = _Ctx()
        self.closed = False

    def __call__(self, prompt, **kwargs):
        self.prompt = prompt
        self.call = kwargs
        return {"choices": [{"text": "a layer"}], "usage": {"completion_tokens": 8}}

    def close(self):
        self.closed = True


def test_generate_uses_the_plan_and_the_perf_struct(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    _gguf(path, "qwen2", 24)
    # Make the file look larger than the header. The plan uses st_size.
    with path.open("ab") as handle:
        handle.write(b"\0" * 1000)
    monkeypatch.setattr(
        "flowllm.backends.llamacpp.pin_budget_and_gpu",
        lambda max_ram=None: (10_000_000, True),
    )
    created = {}

    def loader(**kwargs):
        created["kwargs"] = kwargs
        return _FakeLlama(**kwargs)

    session = LlamaCppSession(path, n_ctx=512, loader=loader, perf_reader=lambda llm: read_perf_fake(llm))
    assert session.plan["n_gpu_layers"] == -1
    assert created["kwargs"]["use_mmap"] is True
    assert created["kwargs"]["use_mlock"] is True
    assert created["kwargs"]["n_ctx"] == 512
    result = session.generate("hello", 8, temperature=0.0)
    session.close()
    assert result["text"] == "a layer"
    assert abs(result["tokens_per_second"] - 32.0) < 1e-6
    assert abs(result["ttft_seconds"] - 0.04) < 1e-9
    assert result["plan"]["resident"] == "gpu"
    assert session.llm.closed is True


def read_perf_fake(llm):
    assert llm._ctx.ctx is not None
    return read_perf_numbers(_Perf())


def read_perf_numbers(perf):
    tok_s = perf.n_eval / (perf.t_eval_ms / 1000.0)
    ttft = perf.t_p_eval_ms / 1000.0
    return tok_s, ttft


def test_read_perf_returns_nothing_without_a_context():
    assert read_perf(object()) == (None, None)
