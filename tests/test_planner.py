from flowllm.hardware import Hardware, default_compute_dtype
from flowllm.manifest import Shard
from flowllm.planner import budgets_for, plan_shards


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


def _mps(free_gb: float) -> Hardware:
    free = int(free_gb * 1024**3)
    total = int(16 * 1024**3)
    return Hardware(
        backend="mps",
        device="mps",
        name="Apple GPU",
        vram_total=total,
        vram_free=free,
        ram_total=total,
        ram_free=free,
        processor="Apple M2",
        unified=True,
    )


def test_unified_memory_keeps_the_pool_on_device(monkeypatch):
    from flowllm.planner import unified_pin_budget

    # vm_stat reads this machine's inactive pages, which would make the
    # expected budget depend on whatever else is running.
    monkeypatch.setattr("flowllm.planner.reclaimable_bytes", lambda: 0)
    hardware = _mps(10)
    vram, ram = budgets_for(hardware, None, None)
    assert ram == 0
    assert vram == unified_pin_budget(hardware.ram_total, hardware.ram_free, 0)


def test_unified_budget_fits_int4_when_seven_gb_is_free():
    from flowllm.planner import unified_pin_budget

    total = 16 * 1024**3
    free = 7 * 1024**3
    budget = unified_pin_budget(total, free, 0)
    assert budget >= int(4.6 * 1024**3)
    # The int8 file is about 7.1 GB. 8.9 GB free still covers it.
    assert unified_pin_budget(total, int(8.9 * 1024**3), 0) >= int(7.1 * 1024**3)


def test_mps_default_dtype_avoids_float16(monkeypatch):
    hardware = _mps(8)
    monkeypatch.setattr("flowllm.hardware._mps_bf16_works", lambda: True)
    assert default_compute_dtype(hardware) == __import__("torch").bfloat16
    monkeypatch.setattr("flowllm.hardware._mps_bf16_works", lambda: False)
    assert default_compute_dtype(hardware) == __import__("torch").float32


def test_max_layers_leaves_the_rest_on_disk():
    shards = [
        _shard("embed", "embed", 20),
        _shard("layer_000", "layer", 10, layer=0),
        _shard("layer_001", "layer", 10, layer=1),
        _shard("layer_002", "layer", 10, layer=2),
    ]
    plan = plan_shards(shards, vram_budget=0, ram_budget=10_000, dtype_bytes=1, max_layers=1)
    assert plan.placement("embed") == "ram"
    pinned = [name for name, where in plan.where.items() if where == "ram" and name.startswith("layer")]
    assert pinned == ["layer_000"] or len(pinned) == 1
    assert sum(1 for name, where in plan.where.items() if name.startswith("layer") and where == "disk") == 2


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
