from flowllm.manifest import Shard
from flowllm.planner import plan_shards


def _shard(name, kind, numel, layer=None, expert=None):
    return Shard(name=name, file=f"{name}.safetensors", kind=kind, keys=[], numel=numel, layer=layer, expert=expert)


def test_largest_layers_are_pinned_before_experts_spill():
    shards = [
        _shard("embed", "embed", 100),
        _shard("norm", "norm", 4),
        _shard("layer_000", "layer", 50, layer=0),
        _shard("layer_001", "layer", 50, layer=1),
        _shard("layer_000_expert_000", "expert", 80, layer=0, expert=0),
        _shard("layer_000_expert_001", "expert", 80, layer=0, expert=1),
    ]
    # 100+4+50+50 = 204, budget 210. Experts do not fit and are the ones streamed.
    plan = plan_shards(shards, vram_budget=0, ram_budget=210, dtype_bytes=1)
    assert plan.placement("embed") == "ram"
    assert plan.placement("layer_000") == "ram"
    assert plan.placement("layer_001") == "ram"
    assert plan.placement("layer_000_expert_000") == "disk"
    assert plan.placement("layer_000_expert_001") == "disk"


def test_vram_is_spent_before_ram():
    shards = [
        _shard("layer_000", "layer", 30, layer=0),
        _shard("layer_001", "layer", 30, layer=1),
    ]
    plan = plan_shards(shards, vram_budget=40, ram_budget=40, dtype_bytes=1)
    assert plan.placement("layer_000") == "vram"
    assert plan.placement("layer_001") == "ram"


def test_embedding_stays_resident_when_the_budget_is_empty():
    shards = [
        _shard("embed", "embed", 500),
        _shard("norm", "norm", 8),
        _shard("layer_000", "layer", 100, layer=0),
    ]
    plan = plan_shards(shards, vram_budget=0, ram_budget=0, dtype_bytes=1)
    assert plan.placement("embed") == "ram"
    assert plan.placement("norm") == "ram"
    assert plan.placement("layer_000") == "disk"
    assert "embed" in plan.forced
