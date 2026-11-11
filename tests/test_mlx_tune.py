"""The MLX tuner's search, its safety rules, and where it keeps results.

The search runs against a fake runner with fixed speeds, so no model is
loaded here.
"""

from __future__ import annotations

import pytest

from flowllm.backends import mlx_experts, mlx_stream, mlx_tune
from flowllm.backends.mlx_tune import Knobs, Trial


@pytest.fixture
def moe_model(tmp_path, monkeypatch):
    model = tmp_path / "models--mlx-community--Tiny-MoE" / "snapshots" / "abc"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"\0" * 64)
    monkeypatch.setattr(mlx_experts, "is_moe", lambda _path: True)
    monkeypatch.setattr(mlx_stream, "scan_mlx", lambda *a, **k: [])
    monkeypatch.setattr(mlx_stream, "available_memory", lambda _moe: 10 * 1024**3)
    return model


def _runner(speeds, unsafe=(), other_text=()):
    calls = []

    def run(_model, knobs, _prompts, _tokens, *, available_bytes):
        # Every candidate plans with the memory read once at the start.
        assert available_bytes == 10 * 1024**3
        calls.append(knobs)
        trial = Trial(knobs, tokens_per_second=speeds(knobs), text="different" if knobs.reserve_gb in other_text else "same answer")
        if knobs.reserve_gb in unsafe:
            trial.worst_pressure = 2
        return trial

    return run, calls


def test_the_search_gives_memory_to_the_model_until_it_stops_paying_or_is_unsafe(moe_model):
    run, calls = _runner(lambda k: 10 + (3.0 - k.reserve_gb) * 4 + (0.1 if k.workers == 16 else -1 if k.workers == 4 else 0), unsafe={1.5})
    best, defaults, trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run, min_reserve_gb=1.5)
    assert defaults.knobs == Knobs(3.0, 8)
    # 3.0 -> 2.5 -> 2.0 pay; 1.5 raised the pressure and was not taken.
    assert best.knobs == Knobs(2.0, 8)
    assert Knobs(1.5, 8) in calls
    # 16 readers was 0.1 tok/s faster: noise, not a win.
    assert Knobs(2.0, 16) in calls and best.knobs.workers == 8
    # The winner ran again between two runs of the defaults at the end.
    assert calls[-4:] == [Knobs(3.0, 8), Knobs(2.0, 8), Knobs(2.0, 8), Knobs(3.0, 8)]


def test_the_final_check_cancels_a_steady_slowdown(moe_model):
    # Every run is 0.1 tok/s slower than the one before, as on a Mac that
    # heats up. 2 GB is really 1 tok/s faster than the defaults.
    clock = {"runs": 0}

    def speeds(knobs):
        clock["runs"] += 1
        real = {3.0: 10.0, 2.5: 10.5, 2.0: 11.0}[knobs.reserve_gb] - (0.5 if knobs.workers != 8 else 0)
        return real - 0.1 * clock["runs"]

    run, _calls = _runner(speeds)
    best, defaults, _trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    assert best.knobs == Knobs(2.0, 8)
    # Defaults, winner, winner, defaults: both sides carry the same drift.
    assert best.tokens_per_second - defaults.tokens_per_second == pytest.approx(1.0)


def test_the_default_floor_leaves_room_for_apps_opened_later(moe_model):
    run, calls = _runner(lambda k: 10 + (3.0 - k.reserve_gb) * 4)
    best, _defaults, _trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    assert min(k.reserve_gb for k in calls) == mlx_tune.MOE_MIN_RESERVE_GB
    assert best.knobs.reserve_gb == mlx_tune.MOE_MIN_RESERVE_GB


def test_a_faster_setting_that_changes_the_answer_is_not_kept(moe_model):
    run, _calls = _runner(lambda k: 10 + (3.0 - k.reserve_gb) * 4, other_text={2.5})
    best, _defaults, trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    assert best.knobs.reserve_gb == 3.0
    assert any(t.knobs.reserve_gb == 2.5 and not t.usable for t in trials)


def test_every_draft_on_disk_is_tried_at_a_few_k(moe_model, monkeypatch):
    monkeypatch.setattr(mlx_stream, "draft_candidates", lambda *_a: ["/drafts/small", "/drafts/large"])
    speed = {("/drafts/small", 2): 11, ("/drafts/small", 4): 13, ("/drafts/small", 6): 12, ("/drafts/large", 4): 12.5}
    run, calls = _runner(lambda k: speed.get((k.draft, k.draft_k), 10.0))
    best, _defaults, _trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    tried = {(k.draft, k.draft_k) for k in calls}
    assert {("/drafts/small", 2), ("/drafts/small", 4), ("/drafts/small", 6), ("/drafts/large", 2), ("/drafts/large", 4), ("/drafts/large", 6)} <= tried
    assert (best.knobs.draft, best.knobs.draft_k) == ("/drafts/small", 4)


def test_unsafe_defaults_give_no_result(moe_model):
    run, calls = _runner(lambda k: 10, unsafe={3.0})
    best, defaults, _trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    assert best is None and not defaults.safe and len(calls) == 1


def test_a_win_that_does_not_hold_up_in_the_final_check_keeps_the_defaults(moe_model):
    seen = {}

    def speeds(knobs):
        seen[knobs] = seen.get(knobs, 0) + 1
        if knobs == Knobs(2.5, 8):
            return 12.0 if seen[knobs] == 1 else 10.1  # fast once, then not
        return 10.0 if knobs.reserve_gb == 3.0 else 9.0

    run, _calls = _runner(speeds)
    best, _defaults, _trials = mlx_tune.tune(moe_model, report=lambda _line: None, runner=run)
    assert best.knobs == Knobs(3.0, 8)


def test_results_are_kept_per_machine_and_model(moe_model, tmp_path):
    store = tmp_path / "tuned.json"
    assert mlx_tune.load_tuned(moe_model, store, machine="Apple M5, 16 GB") is None
    best = Trial(Knobs(2.0, 8), tokens_per_second=14.0)
    defaults = Trial(Knobs(3.0, 8), tokens_per_second=10.0)
    mlx_tune.save_tuned(moe_model, mlx_tune.entry_for(best, defaults, [defaults, best]), store, machine="Apple M5, 16 GB")
    entry = mlx_tune.load_tuned(moe_model, store, machine="Apple M5, 16 GB")
    assert entry["knobs"] == {"reserve_gb": 2.0, "workers": 8, "draft": None, "draft_k": 0}
    assert entry["defaults_tokens_per_second"] == 10.0
    assert mlx_tune.load_tuned(moe_model, store, machine="Apple M1, 8 GB") is None
    store.write_text("not json", encoding="utf-8")
    assert mlx_tune.load_tuned(moe_model, store, machine="Apple M5, 16 GB") is None


def test_agreement_is_the_shared_prefix_of_the_longer_text():
    assert mlx_tune.agreement("abcd", "abcd") == 1.0
    assert mlx_tune.agreement("abcd", "abXd") == 0.5
    assert mlx_tune.agreement("ab", "abcd") == 0.5
