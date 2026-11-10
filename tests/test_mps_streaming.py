"""Streamed layers on the Apple GPU must match a fully resident run.

The CPU suite cannot see this path. Both Metal regressions (garbage text,
NaN logits) passed every test on Linux and only failed on a real Mac.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flowllm.engine import FlowLLM
from flowllm.prepare import prepare

from .helpers import save_tiny_qwen

pytestmark = pytest.mark.mps

QUANTS = (None, "int8", "int4")


def _logits(engine: FlowLLM, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = engine.model(input_ids=ids.to(engine.device)).logits
    return out.float().cpu()


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(F.cosine_similarity(left.reshape(1, -1), right.reshape(1, -1)))


@pytest.mark.parametrize("quant", QUANTS)
@pytest.mark.parametrize("resident_layers", (0, 1))
def test_streamed_layers_match_the_resident_model(tmp_path, quant, resident_layers):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3)
    prepare(source, prepared, quant=quant, storage_dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    resident = FlowLLM(prepared, device="mps", dtype="float32", attn_implementation="eager")
    streamed = FlowLLM(
        prepared,
        device="mps",
        dtype="float32",
        max_resident_layers=resident_layers,
        attn_implementation="eager",
    )
    try:
        assert resident.plan.counts()["disk"] == 0
        assert streamed.plan.counts()["disk"] == 3 - resident_layers
        left = _logits(resident, ids)
        right = _logits(streamed, ids)
        assert torch.isfinite(left).all()
        assert torch.isfinite(right).all()
        assert _cosine(left, right) > 0.9999

        # Decode is the single-token path, which is where the shader runs.
        first = resident.generate(input_ids=ids, max_new_tokens=4, temperature=0.0)
        second = streamed.generate(input_ids=ids, max_new_tokens=4, temperature=0.0)
        assert first.sequences == second.sequences
        assert second.disk_loads > 0
    finally:
        resident.close()
        streamed.close()


@pytest.mark.parametrize("quant", QUANTS)
def test_the_gpu_matches_the_cpu_reference(tmp_path, quant):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3)
    prepare(source, prepared, quant=quant, storage_dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    cpu = FlowLLM(prepared, device="cpu", dtype="float32", attn_implementation="eager")
    gpu = FlowLLM(
        prepared,
        device="mps",
        dtype="float32",
        max_resident_layers=0,
        attn_implementation="eager",
    )
    try:
        assert _cosine(_logits(cpu, ids), _logits(gpu, ids)) > 0.999
    finally:
        cpu.close()
        gpu.close()


def test_bfloat16_streaming_stays_finite_and_close(tmp_path):
    """bfloat16 is what a Mac runs by default, so the default path gets a test."""
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3)
    prepare(source, prepared, quant="int4", storage_dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    resident = FlowLLM(prepared, device="mps", attn_implementation="eager")
    streamed = FlowLLM(prepared, device="mps", max_resident_layers=0, attn_implementation="eager")
    try:
        assert resident.dtype == streamed.dtype
        left = _logits(resident, ids)
        right = _logits(streamed, ids)
        assert torch.isfinite(right).all()
        assert _cosine(left, right) > 0.99
    finally:
        resident.close()
        streamed.close()


def test_explicit_byte_budgets_keep_weights_on_the_gpu(tmp_path):
    """One memory pool: a zero budget must not park the embedding on the CPU."""
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3)
    prepare(source, prepared, storage_dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    resident = FlowLLM(prepared, device="mps", dtype="float32", attn_implementation="eager")
    starved = FlowLLM(
        prepared,
        device="mps",
        dtype="float32",
        max_ram_bytes=0,
        max_vram_bytes=0,
        attn_implementation="eager",
    )
    try:
        assert starved.plan.counts()["ram"] == 0
        assert starved.plan.placement("layer_000") == "disk"
        assert _cosine(_logits(resident, ids), _logits(starved, ids)) > 0.9999
        first = resident.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
        second = starved.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
        assert first.sequences == second.sequences
    finally:
        resident.close()
        starved.close()


@pytest.mark.parametrize("quant", ("int8", "int4"))
def test_an_untied_head_matches_the_cpu_on_the_gpu(tmp_path, quant):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3, tied=False)
    prepare(source, prepared, quant=quant, storage_dtype=torch.float32)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    cpu = FlowLLM(prepared, device="cpu", dtype="float32", attn_implementation="eager")
    gpu = FlowLLM(prepared, device="mps", dtype="float32", attn_implementation="eager")
    try:
        assert _cosine(_logits(cpu, ids), _logits(gpu, ids)) > 0.999
    finally:
        cpu.close()
        gpu.close()
