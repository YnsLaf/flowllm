"""Quantized streaming, the hard layer cap, and the int8 KV cache."""

import torch
import torch.nn.functional as F

import pytest

from flowllm.engine import FlowLLM, _FiniteLogits
from flowllm.kv import make_int8_cache
from flowllm.prepare import prepare

from .helpers import save_tiny_qwen


def test_int4_low_memory_keeps_layers_on_disk_and_stays_close(tmp_path):
    source = tmp_path / "hf"
    plain = tmp_path / "fp"
    quantized = tmp_path / "int4"
    save_tiny_qwen(source)
    prepare(source, plain, storage_dtype=torch.float32)
    prepare(source, quantized, quant="int4", storage_dtype=torch.float16)

    full = FlowLLM(plain, dtype="float32", attn_implementation="eager")
    low = FlowLLM(quantized, dtype="float16", low_memory=True, attn_implementation="eager")
    try:
        assert low.plan.placement("layer_000") == "disk"
        assert low.plan.placement("embed") == "ram"
        assert low.kv_bits == 8
        assert low.packed_embed is not None
        assert low.packed_embed.weight.numel() == 1
        ids = torch.tensor([[3, 4, 5, 6]])
        with torch.no_grad():
            reference = full.model(input_ids=ids).logits.float()
            candidate = low.model(input_ids=ids, past_key_values=make_int8_cache(low.model.config)).logits.float()
        cosine = F.cosine_similarity(reference.reshape(1, -1), candidate.reshape(1, -1))
        assert float(cosine) > 0.85
        generated = low.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
        assert generated.new_tokens == 3
    finally:
        full.close()
        low.close()


def test_pinned_int4_keeps_the_embedding_packed(tmp_path):
    source = tmp_path / "hf"
    quantized = tmp_path / "int4"
    save_tiny_qwen(source)
    prepare(source, quantized, quant="int4", storage_dtype=torch.float16)
    pinned = FlowLLM(quantized, dtype="float16", attn_implementation="eager")
    try:
        assert pinned.plan.placement("layer_000") == "ram"
        assert pinned.packed_embed is not None
        generated = pinned.generate(input_ids=torch.tensor([[3, 4, 5]]), max_new_tokens=2, temperature=0.0)
        assert generated.new_tokens == 2
        assert generated.disk_loads == 0
    finally:
        pinned.close()


def test_nonfinite_logits_name_the_dtype_and_device():
    processor = _FiniteLogits("float16", torch.device("mps"))
    scores = torch.tensor([[1.0, float("nan"), float("inf")]])
    with pytest.raises(RuntimeError, match="not finite") as caught:
        processor(torch.tensor([[1]]), scores)
    message = str(caught.value)
    assert "float16" in message
    assert "bfloat16" in message


def test_int8_kv_cache_is_stored_packed_and_tracks_the_fp_logits(tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "fp"
    save_tiny_qwen(source)
    prepare(source, prepared, storage_dtype=torch.float32)
    model = FlowLLM(prepared, dtype="float32", kv_bits=8, attn_implementation="eager")
    try:
        ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
        cache = make_int8_cache(model.model.config)
        with torch.no_grad():
            quantized = model.model(input_ids=ids, past_key_values=cache, use_cache=True).logits.float()
            reference = model.model(input_ids=ids, use_cache=True).logits.float()
        assert cache.layers[0].keys.dtype == torch.int8
        cosine = F.cosine_similarity(reference.reshape(1, -1), quantized.reshape(1, -1))
        assert float(cosine) > 0.98
    finally:
        model.close()
