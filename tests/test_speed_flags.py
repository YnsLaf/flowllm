"""Speculative verification, CATS sparsity, int4 KV, and the I/O hint."""

import torch

from flowllm.engine import FlowLLM
from flowllm.io_advice import advise_sequential
from flowllm.kv import dequantize_kv, quantize_kv
from flowllm.prepare import prepare
from flowllm.speculative import speculative_generate
from flowllm.tune import tune

from .helpers import save_tiny_qwen


def _prepared(tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source)
    prepare(source, prepared, storage_dtype=torch.float32)
    return prepared


def test_speculative_matches_greedy_when_the_draft_is_the_target(tmp_path):
    prepared = _prepared(tmp_path)
    target = FlowLLM(prepared, dtype="float32", attn_implementation="eager")
    draft = FlowLLM(prepared, dtype="float32", attn_implementation="eager")
    try:
        ids = torch.tensor([[3, 4, 5, 6]])
        greedy = target.generate(input_ids=ids, max_new_tokens=6, temperature=0.0)
        # The first generate left no cache on the module; speculative starts clean.
        speculated = speculative_generate(target, draft, ids, max_new_tokens=6, k=3)
        assert speculated == greedy.new_token_ids
    finally:
        target.close()
        draft.close()


def test_cats_keeps_a_structured_ffn_close_and_identity_at_full_keep(tmp_path):
    prepared = _prepared(tmp_path)
    # Zero most of the gate so only a few neurons can matter.
    from transformers import AutoModelForCausalLM

    source = tmp_path / "hf"
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.gate_proj.weight[:4].fill_(0.8)
    model.save_pretrained(source)
    sparse_dir = tmp_path / "sparse"
    prepare(source, sparse_dir, storage_dtype=torch.float32)
    dense = FlowLLM(sparse_dir, dtype="float32", attn_implementation="eager")
    cats = FlowLLM(sparse_dir, dtype="float32", attn_implementation="eager", sparse="cats", sparse_keep=0.25)
    full = FlowLLM(sparse_dir, dtype="float32", attn_implementation="eager", sparse="cats", sparse_keep=1.0)
    try:
        ids = torch.tensor([[3, 4, 5, 6, 7]])
        with torch.no_grad():
            base = dense.model(ids).logits.float()
            kept = cats.model(ids).logits.float()
            same = full.model(ids).logits.float()
        import torch.nn.functional as F

        assert torch.allclose(base, same, atol=1e-4, rtol=1e-4)
        cosine = F.cosine_similarity(base.reshape(1, -1), kept.reshape(1, -1))
        assert float(cosine) > 0.95
    finally:
        dense.close()
        cats.close()
        full.close()


def test_int4_kv_roundtrip_stays_close():
    torch.manual_seed(0)
    states = torch.randn(1, 2, 3, 8)
    packed, scale = quantize_kv(states, bits=4)
    restored = dequantize_kv(packed, scale, torch.float32, bits=4, dim=8)
    assert restored.shape == states.shape
    assert torch.nn.functional.cosine_similarity(states.reshape(1, -1), restored.reshape(1, -1)) > 0.95


def test_advise_sequential_does_not_raise(tmp_path):
    path = tmp_path / "shard.bin"
    path.write_bytes(b"01234567" * 8)
    assert advise_sequential(path) in (True, False)


def test_tune_keeps_a_faithful_config(tmp_path):
    prepared = _prepared(tmp_path)
    best, trials = tune(
        prepared,
        prompt="",
        max_new_tokens=4,
        min_agreement=0.9,
        input_ids=torch.tensor([[3, 4, 5, 6]]),
    )
    assert best is not None
    assert any(trial.name == "fp16" and trial.agreement == 1.0 for trial in trials)


def test_mlx_status_is_honest():
    from flowllm.backends.mlx import status

    text = status()
    assert "MLX" in text
