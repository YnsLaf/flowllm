"""The Metal path is gated by a numerical decision. These tests do not need MPS."""

import torch

from flowllm.mps_gemv import can_expand, decide, generation_cases, matches
from flowllm.planner import parse_vm_stat, vm_stat_bytes
from flowllm.selftest import ollama_metrics, parse_llama_timings


def test_int8_probe_contains_a_negative_code():
    from flowllm.quant import quantize_tensor

    weight = torch.zeros(8, 16)
    weight[0, 0] = -2.5
    weight[0, 1] = 2.5
    packed, _scale, meta = quantize_tensor(weight, "int8")
    assert meta["bits"] == 8
    assert int(packed.min()) < 0
    packed4, scale4, meta4 = quantize_tensor(torch.randn(32, 256), "int4")
    assert meta4["zero"] is True
    assert scale4.shape[-1] == 2


def test_generation_cases_cover_the_shapes_decode_uses():
    cases = generation_cases()
    shapes = {(case["rows"], case["cols"], case["bits"]) for case in cases}
    assert (64, 128, 8) in shapes
    assert (64, 256, 4) in shapes
    assert (3584, 3584, 8) in shapes
    assert (18944, 3584, 8) in shapes
    assert (3584, 18944, 8) in shapes
    assert (152064, 3584, 8) in shapes
    assert (18944, 3584, 4) in shapes
    assert all(case["dtype"] == "bfloat16" for case in cases)
    tall = [case for case in cases if case["rows"] > case["cols"]]
    assert tall


def test_matches_rejects_nan_and_a_sign_error():
    reference = torch.tensor([[1.0, -2.0, 0.5]])
    assert matches(reference, reference)[0]
    assert not matches(reference, torch.tensor([[1.0, float("nan"), 0.5]]))[0]
    assert not matches(reference, torch.tensor([[1.0, 2.0, 0.5]]))[0]
    assert not matches(reference, None)[0]


def test_a_failed_shader_is_not_used_on_a_large_matrix():
    mode, used = decide(False, 0.001, 0.01, 18944, 3584, 2, 0, True)
    assert mode == "dequant"
    assert used == 0


def test_a_slow_shader_expands_a_small_resident_matrix():
    rows, cols = 4864, 896
    assert can_expand(rows, cols, 2, 0)
    mode, used = decide(True, 0.02, 0.005, rows, cols, 2, 0, True)
    assert mode == "expand"
    assert used == rows * cols * 2


def test_a_fast_correct_shader_stays():
    mode, used = decide(True, 0.001, 0.01, 64, 128, 2, 0, True)
    assert mode == "shader"
    assert used == 0


def test_a_tie_expands_a_small_resident_matrix():
    # Inside the noise of one MPS timing. Expanding is the steady choice.
    mode, _used = decide(True, 0.97, 1.0, 4864, 896, 2, 0, True)
    assert mode == "expand"


def test_a_clearly_faster_shader_is_kept_on_a_small_matrix():
    mode, used = decide(True, 0.5, 1.0, 4864, 896, 2, 0, True)
    assert mode == "shader"
    assert used == 0


def test_launch_covers_one_simdgroup_per_row():
    from flowllm.mps_gemv import launch_threads

    threads = launch_threads(151936)
    assert threads >= 151936 * 32
    assert threads % 256 == 0
    assert launch_threads(1) == 256


def test_metal_shader_coalesces_a_row_across_a_simdgroup():
    from flowllm.mps_gemv import shader_source

    source = shader_source()
    assert "simd_sum" in source
    assert "gid >> 5" in source


def test_a_correct_shader_is_kept_when_expanding_would_not_fit():
    mode, _used = decide(True, 0.05, 0.01, 18944, 3584, 2, 0, True)
    assert mode == "shader"


def test_streamed_layers_are_not_expanded():
    mode, used = decide(False, 0.02, 0.005, 64, 64, 2, 0, False)
    assert mode == "dequant"
    assert used == 0


def test_half_b_head_can_expand_and_7b_head_cannot():
    assert can_expand(151936, 896, 2, 0)
    assert not can_expand(152064, 3584, 2, 0)


def test_vm_stat_counts_free_and_inactive_pages():
    text = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1000.
Pages inactive:                           2000.
Pages purgeable:                          500.
Pages wired down:                         99999.
"""
    assert parse_vm_stat(text) == 16384 * 3000
    assert parse_vm_stat("not vm_stat") == 0


def test_vm_stat_reads_file_backed_pages_by_their_own_label():
    text = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1000.
Pages active:                             7000.
File-backed pages:                        4000.
Anonymous pages:                          3000.
"""
    assert vm_stat_bytes(text, ("Pages free", "File-backed pages")) == 16384 * 5000
    assert vm_stat_bytes(text, ("Pages speculative",)) == 0


def test_ollama_metrics_use_the_http_durations():
    # 8 tokens in 0.25 s, prompt eval 0.04 s. Durations are nanoseconds.
    tok_s, ttft = ollama_metrics(
        {"eval_count": 8, "eval_duration": 250_000_000, "prompt_eval_duration": 40_000_000, "response": "hello"}
    )
    assert abs(tok_s - 32.0) < 1e-6
    assert abs(ttft - 0.04) < 1e-9
    assert ollama_metrics({}) == (None, None)


def test_llama_timings_ignore_the_prompt_line():
    text = """
llama_perf_context_print: prompt eval time =     80.00 ms /    20 tokens (  4.00 ms per token,   250.00 tokens per second)
llama_perf_context_print:        eval time =    400.00 ms /     8 runs   (  50.00 ms per token,    20.00 tokens per second)
"""
    tok_s, ttft = parse_llama_timings(text)
    assert abs(tok_s - 20.0) < 1e-6
    assert abs(ttft - 0.08) < 1e-9


def test_download_bar_stays_hidden_until_a_download(monkeypatch):
    from flowllm.selftest import _WorkBar

    class Out:
        def print(self, *args, **kwargs):
            return None

        file = None

    bar = _WorkBar(Out())
    assert bar.download_active is False
    assert bar.dl is None
    bar.memory("swap 0 B  free 7.0 GB")
    assert bar.dl is None
    bar.download("weights", 0, None)
    assert bar.dl is None
    assert bar.download_active is False
    bar.download("weights", 10, 100)
    assert bar.download_active is True
    bar.idle()
    assert bar.download_active is False
    assert bar.dl is None


def test_llama_bench_rows_split_prompt_and_generation():
    from flowllm.selftest import parse_llama_bench

    text = """build: 12110
[
  {"n_prompt": 16, "n_gen": 0, "avg_ts": 400.0, "stddev_ts": 3.0},
  {"n_prompt": 0, "n_gen": 16, "avg_ts": 25.0, "stddev_ts": 0.5}
]"""
    tok_s, ttft = parse_llama_bench(text, 16)
    assert tok_s == 25.0
    assert abs(ttft - 0.04) < 1e-9
    assert parse_llama_bench("Loading model... |-\\|/", 16) == (None, None)
