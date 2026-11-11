"""MoE expert caching: slot sizing, and streamed logits equal to a resident model's.

The end-to-end test builds a tiny random Qwen3-MoE model, quantizes it the
way mlx-community models are, and saves it, so it needs MLX and an Apple
GPU but no download.
"""

from __future__ import annotations

import json

import pytest

from flowllm.backends import mlx_experts
from flowllm.backends.mlx_stream import TensorSpan


def _span(start, experts, per_expert):
    return TensorSpan("f", start, start + experts * per_expert, "U32", (experts, 4, 4))


def test_experts_are_grouped_by_their_switch_module():
    index = {
        "model.layers.0.mlp.switch_mlp.up_proj.weight": _span(0, 8, 64),
        "model.layers.0.mlp.switch_mlp.up_proj.scales": _span(512, 8, 8),
        "model.layers.0.self_attn.q_proj.weight": TensorSpan("f", 576, 640, "U32", (4, 4)),
        "model.layers.1.mlp.switch_mlp.down_proj.weight": _span(640, 8, 64),
    }
    groups = mlx_experts.expert_groups(index)
    assert list(groups) == ["model.layers.0.mlp.switch_mlp.", "model.layers.1.mlp.switch_mlp."]
    first = groups["model.layers.0.mlp.switch_mlp."]
    assert mlx_experts.expert_bytes(first) == 72
    assert first[0].offset(3) == 512 + 3 * 8  # sorted: scales before weight
    assert mlx_experts.resident_bytes(index) == 64


def test_slots_share_the_budget_and_stay_within_bounds():
    groups = {
        f"model.layers.{n}.mlp.switch_mlp.": [mlx_experts.ExpertTensor("w", _span(0, 128, 1000))] for n in range(4)
    }
    assert mlx_experts.slots_per_layer(4 * 1000 * 50, groups, minimum=16) == 50
    assert mlx_experts.slots_per_layer(0, groups, minimum=16) == 16
    assert mlx_experts.slots_per_layer(10**12, groups, minimum=16) == 128


def _tiny_moe(directory):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen3_moe

    config = {
        "model_type": "qwen3_moe",
        "hidden_size": 128,
        "num_hidden_layers": 3,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "moe_intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 512,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "max_position_embeddings": 512,
        "norm_topk_prob": True,
    }
    mx.random.seed(0)
    model = qwen3_moe.Model(qwen3_moe.ModelArgs(**config))
    nn.quantize(model, group_size=64, bits=4)
    config["quantization"] = {"group_size": 64, "bits": 4}
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    mx.save_safetensors(str(directory / "model.safetensors"), dict(tree_flatten(model.parameters())), metadata={"format": "mlx"})
    return directory


@pytest.mark.mps
@pytest.mark.parametrize("slots", [16, 6, 2])
def test_cached_experts_give_the_same_logits_as_a_resident_model(tmp_path, slots):
    pytest.importorskip("mlx_lm")
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    path = _tiny_moe(tmp_path / "moe")
    reference, _ = load_model(path)
    streamed, _ = load_model(path, lazy=True)
    caches, reader = mlx_experts.stream_experts(streamed, mlx_experts.read_index(path), 0, min_slots=slots)
    try:
        prompt = mx.array([[5, 17, 300, 42, 9, 88, 1, 250]])
        # A prompt, then single tokens: the decode path and, with few
        # slots, the grouped path and eviction.
        ref_cache, our_cache = make_prompt_cache(reference), make_prompt_cache(streamed)
        expected = [reference(prompt, cache=ref_cache)]
        got = [streamed(prompt, cache=our_cache)]
        for token in (7, 400, 7, 123):
            step = mx.array([[token]])
            expected.append(reference(step, cache=ref_cache))
            got.append(streamed(step, cache=our_cache))
        for want, have in zip(expected, got):
            assert mx.allclose(want, have, atol=1e-4, rtol=1e-4).item()
        stats = mlx_experts.cache_stats(caches)
        assert stats["misses"] > 0
        if slots < 16:
            # More was read than the slots hold: experts were evicted and read again.
            assert stats["bytes_read"] > 3 * slots * mlx_experts.expert_bytes(next(iter(caches.values())).group)
    finally:
        reader.close()
