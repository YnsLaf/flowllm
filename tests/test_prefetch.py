import time

from flowllm.predictor import bundle_order, coalesce_ranges
from flowllm.prefetch import Prefetcher


def test_prefetch_overlaps_the_load_with_the_caller():
    class Store:
        def load(self, name):
            time.sleep(0.2)
            return {"name": name}

    prefetcher = Prefetcher(Store().load, enabled=True)
    try:
        started = time.perf_counter()
        prefetcher.start("layer_000")
        time.sleep(0.2)  # stand-in for the current layer's compute
        loaded = prefetcher.take("layer_000")
        elapsed = time.perf_counter() - started
    finally:
        prefetcher.close()
    assert loaded == {"name": "layer_000"}
    # Sequential load-then-compute would be ~0.4s. Overlap stays near 0.2s.
    assert elapsed < 0.32


def test_take_without_prefetch_still_loads():
    calls = []

    def load(name):
        calls.append(name)
        return {"ok": True}

    prefetcher = Prefetcher(load, enabled=False)
    assert prefetcher.take("embed") == {"ok": True}
    assert calls == ["embed"]


def test_coactivation_packs_partners_into_one_bundle():
    # Neurons 1 and 4 always fire together. Nothing else fires.
    active = torch_bool([
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
    ])
    order = bundle_order(active, bundle_size=4)
    assert order.index(1) // 4 == order.index(4) // 4


def test_coalesce_ranges_merges_neighbors():
    assert coalesce_ranges([0, 1, 2, 5, 6, 9]) == [(0, 3), (5, 7), (9, 10)]


def torch_bool(rows):
    import torch

    return torch.tensor(rows, dtype=torch.bool)
