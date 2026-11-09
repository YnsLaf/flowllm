"""Decide which shards stay in VRAM, which stay in RAM, and which stream."""

from __future__ import annotations

from dataclasses import dataclass, field

from .manifest import Shard

# Lower sorts first. Experts go last so that, when memory runs out, the
# parameters we can skip (unrouted experts) are the ones left on disk.
_PRIORITY = {"embed": 0, "norm": 0, "head": 0, "extra": 0, "layer": 1, "expert": 2}

# Always resident. The embedding also fixes ``module.device``, which
# ``generate`` uses to place the input ids.
_FORCED = {"embed", "norm"}
# Left free on a unified-memory Mac: OS, KV cache, activations.
UNIFIED_HEADROOM = 2 * 1024**3


@dataclass
class Plan:
    where: dict[str, str]
    vram_budget: int
    ram_budget: int
    vram_used: int = 0
    ram_used: int = 0
    forced: list[str] = field(default_factory=list)

    def placement(self, name: str) -> str:
        return self.where[name]

    def counts(self) -> dict[str, int]:
        counts = {"vram": 0, "ram": 0, "disk": 0}
        for place in self.where.values():
            counts[place] = counts.get(place, 0) + 1
        return counts


def plan_shards(
    shards: list[Shard],
    vram_budget: int,
    ram_budget: int,
    dtype_bytes: int,
    max_layers: int | None = None,
    cost_of=None,
) -> Plan:
    """Greedy pin: forced shards, then the largest remaining shard that fits.

    ``vram_budget`` and ``ram_budget`` are bytes. A shard's cost is
    ``numel * dtype_bytes`` in the compute dtype, which is what will actually
    sit in memory after dequantization.
    """
    if dtype_bytes <= 0:
        raise ValueError("dtype_bytes must be positive.")
    def _cost(shard: Shard) -> int:
        if cost_of is not None:
            return int(cost_of(shard))
        return shard.numel * dtype_bytes

    costs = {shard.name: _cost(shard) for shard in shards}
    layers_pinned = 0
    ordered = sorted(
        shards,
        key=lambda shard: (_PRIORITY.get(shard.kind, 9), -costs[shard.name], shard.name),
    )

    where: dict[str, str] = {}
    vram_left = max(0, int(vram_budget))
    ram_left = max(0, int(ram_budget))
    vram_used = 0
    ram_used = 0
    forced: list[str] = []

    for shard in ordered:
        cost = costs[shard.name]
        if shard.kind == "layer" and max_layers is not None and layers_pinned >= max_layers:
            where[shard.name] = "disk"
            continue
        if cost == 0:
            where[shard.name] = "ram"
            continue
        if vram_left >= cost and vram_budget > 0:
            where[shard.name] = "vram"
            vram_left -= cost
            vram_used += cost
            if shard.kind == "layer":
                layers_pinned += 1
            continue
        if ram_left >= cost and ram_budget > 0:
            where[shard.name] = "ram"
            ram_left -= cost
            ram_used += cost
            if shard.kind == "layer":
                layers_pinned += 1
            continue
        if shard.kind in _FORCED:
            # Over budget on purpose. Streaming the embedding every token
            # costs more than a one-time overshoot, and generate() needs a
            # real parameter to discover the device.
            if vram_budget > 0:
                where[shard.name] = "vram"
                vram_used += cost
                vram_left = 0
            else:
                where[shard.name] = "ram"
                ram_used += cost
                ram_left = 0
            forced.append(shard.name)
            continue
        where[shard.name] = "disk"

    return Plan(
        where=where,
        vram_budget=int(vram_budget),
        ram_budget=int(ram_budget),
        vram_used=vram_used,
        ram_used=ram_used,
        forced=forced,
    )


def budgets_for(
    hardware,
    max_vram_bytes: int | None,
    max_ram_bytes: int | None,
    reserve_ratio: float = 0.25,
) -> tuple[int, int]:
    """Turn free memory into pin budgets, leaving room for KV cache and the OS."""
    if not 0 <= reserve_ratio < 1:
        raise ValueError("reserve_ratio must be in [0, 1).")
    keep = 1.0 - reserve_ratio

    if getattr(hardware, "unified", False) and max_vram_bytes is None and max_ram_bytes is None:
        # One physical pool, already the free memory psutil just reported.
        # Two gigabytes stay with macOS, the KV cache, and activations.
        # The rest is pinned on device. A 25% cut of that free number was
        # leaving a 4.6 GB int4 model half on disk.
        free = int(max(0, hardware.ram_free))
        return max(0, free - UNIFIED_HEADROOM), 0

    if max_vram_bytes is not None:
        vram = max(0, int(max_vram_bytes))
    elif hardware.vram_free and not getattr(hardware, "unified", False):
        vram = int(hardware.vram_free * keep)
    else:
        vram = 0

    if max_ram_bytes is not None:
        ram = max(0, int(max_ram_bytes))
    elif getattr(hardware, "unified", False):
        pool = int(max(0, hardware.ram_free) * keep)
        ram = max(0, pool - vram)
    else:
        ram = int(max(0, hardware.ram_free) * keep)

    if hardware.backend == "cpu":
        vram = 0 if max_vram_bytes is None else vram
    return vram, ram
