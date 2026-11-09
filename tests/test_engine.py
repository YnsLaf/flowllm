import torch
from transformers import AutoModelForCausalLM

from flowllm.engine import FlowLLM
from flowllm.prepare import prepare

from .helpers import save_tiny_mixtral, save_tiny_qwen, save_tiny_qwen_moe


def _reference(path, ids, new_tokens):
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=None,
        )
    return out[0].tolist()


def test_pinned_generation_matches_transformers_and_uses_the_kv_cache(tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source)
    prepare(source, prepared, storage_dtype=torch.float32)
    engine = FlowLLM(prepared, dtype="float32", prefetch=True, trace=True, attn_implementation="eager")
    ids = torch.tensor([[3, 4, 5, 6]])
    generated = engine.generate(input_ids=ids, max_new_tokens=4, temperature=0.0)
    assert generated.sequences == _reference(source, ids, 4)
    # Prefill sees the prompt. Decode steps see a single new token.
    assert engine.stats.seq_lengths[0] == 4
    assert engine.stats.seq_lengths[1:] == [1, 1, 1]
    assert generated.disk_loads == 0
    engine.close()


def test_streaming_matches_and_reloads_from_disk(tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source, layers=3)
    prepare(source, prepared, storage_dtype=torch.float32)
    engine = FlowLLM(
        prepared,
        dtype="float32",
        max_ram_bytes=0,
        max_vram_bytes=0,
        prefetch=True,
        trace=True,
        attn_implementation="eager",
    )
    ids = torch.tensor([[3, 4, 5, 6]])
    generated = engine.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
    assert generated.sequences == _reference(source, ids, 3)
    assert generated.disk_loads > 0
    assert engine.plan.placement("layer_000") == "disk"
    assert engine.plan.placement("embed") == "ram"
    engine.close()


def test_prefetch_off_still_matches(tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source)
    prepare(source, prepared, storage_dtype=torch.float32)
    engine = FlowLLM(
        prepared,
        dtype="float32",
        max_ram_bytes=0,
        prefetch=False,
        attn_implementation="eager",
    )
    ids = torch.tensor([[8, 9, 10]])
    generated = engine.generate(input_ids=ids, max_new_tokens=2, temperature=0.0)
    assert generated.sequences == _reference(source, ids, 2)
    engine.close()


def _assert_moe(source_factory, tmp_path):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    source_factory(source)
    prepare(source, prepared, storage_dtype=torch.float32)
    engine = FlowLLM(
        prepared,
        dtype="float32",
        max_ram_bytes=0,
        max_vram_bytes=0,
        prefetch=True,
        attn_implementation="eager",
    )
    ids = torch.tensor([[5]])
    generated = engine.generate(input_ids=ids, max_new_tokens=1, temperature=0.0)
    assert generated.sequences == _reference(source, ids, 1)
    assert engine.stats.experts_skipped > 0
    for layer in range(2):
        used = [expert for (index, expert) in engine.stats.expert_runs if index == layer]
        assert len(used) == 2
        assert len(used) < 4
    engine.close()


def test_mixtral_loads_only_routed_experts(tmp_path):
    _assert_moe(save_tiny_mixtral, tmp_path)


def test_qwen_moe_loads_only_routed_experts(tmp_path):
    _assert_moe(save_tiny_qwen_moe, tmp_path)
