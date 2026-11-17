import io
import sys
import zipfile
from pathlib import Path

from rich.console import Console

from flowllm.selftest import Job, build_jobs, read_pressure, run_suite, write_summary
from flowllm.ui import clear_terminal, show_banner


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_clear_wipes_screen_and_scrollback_on_a_tty():
    buf = _Tty()
    out = Console(file=buf, force_terminal=True, width=80)
    clear_terminal(out)
    text = buf.getvalue()
    assert text.startswith("\033[H\033[2J\033[3J\033[H")


def test_clear_and_banner_stay_quiet_when_piped():
    buf = io.StringIO()
    out = Console(file=buf, force_terminal=False, width=80)
    clear_terminal(out)
    assert buf.getvalue() == ""
    show_banner(out, animate=False)
    assert "\033[2J" not in buf.getvalue()
    assert "flowllm" in buf.getvalue()


def test_no_banner_does_not_clear_a_tty():
    buf = _Tty()
    out = Console(file=buf, force_terminal=True, width=80)
    show_banner(out, animate=False, clear=False)
    assert "\033[2J" not in buf.getvalue()
    assert "flowllm" in buf.getvalue()


def test_banner_on_a_tty_clears_before_the_wordmark():
    buf = _Tty()
    out = Console(file=buf, force_terminal=True, width=80)
    show_banner(out, animate=False)
    text = buf.getvalue()
    assert text.startswith("\033[H\033[2J\033[3J\033[H")
    assert text.index("flowllm") > text.index("\033[3J")


def test_quick_plan_skips_7b():
    names = [job.name for job in build_jobs(quick=True, airllm=False, tokens=16)]
    assert names == ["0.5b-fp16", "0.5b-int8", "0.5b-int4"]
    full = [job.name for job in build_jobs(quick=False, airllm=True, tokens=16)]
    assert "7b-int4" in full
    assert "0.5b-airllm" in full
    assert "7b-airllm" in full


def test_suite_skips_a_prepared_model_records_a_failure_and_zips(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    prepared = cache / "Qwen2.5-0.5B-Instruct"
    prepared.mkdir()
    (prepared / "flowllm.json").write_text("{}\n", encoding="utf-8")
    calls = {"prepare": 0}

    def prepare_fn(model_id, destination, quant, out):
        calls["prepare"] += 1
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "flowllm.json").write_text("{}\n", encoding="utf-8")

    def bench_fn(job, model, repeats, folder):
        if job.name == "0.5b-int4":
            raise RuntimeError("metal allocator gave up")
        return {
            "name": job.name,
            "status": "ok",
            "tokens_per_second": 10.0,
            "tokens_per_second_std": 0.2,
            "ttft_seconds": 0.1,
            "peak_rss_bytes": 1000,
            "pinned": {"vram": 1, "ram": 2, "disk": 3},
            "text": "hello",
        }

    def quality_fn(reference, candidate, prompt, low_memory):
        return {"cosine": 0.99, "agreement": 1.0, "reference_text": "hello", "text": "hello"}

    buf = io.StringIO()
    out = Console(file=buf, force_terminal=False, width=100)
    jobs = [Job("0.5b-fp16", "Qwen/Qwen2.5-0.5B-Instruct", None, 4)]
    jobs.append(Job("0.5b-int4", "Qwen/Qwen2.5-0.5B-Instruct", "int4", 4, reference="0.5b-fp16"))
    report = run_suite(
        quick=True,
        dest=tmp_path / "out",
        cache=cache,
        banner=False,
        out=out,
        jobs=jobs,
        prepare_fn=prepare_fn,
        bench_fn=bench_fn,
        quality_fn=quality_fn,
        mps_fn=lambda: {"status": "ok", "max_abs_error": 1e-5},
        env_fn=lambda: {"python": "3.12.0", "torch": "test", "system": "Darwin", "chip": "test", "backend": "cpu"},
    )
    assert calls["prepare"] == 1  # fp16 was already prepared
    assert report["zip"]
    archive = Path(report["zip"])
    assert archive.is_file()
    names = zipfile.ZipFile(archive).namelist()
    assert any(name.endswith("summary.md") for name in names)
    assert any(name.endswith("results.json") for name in names)
    summary = (Path(report["folder"]) / "summary.md").read_text(encoding="utf-8")
    assert "metal allocator gave up" in summary
    assert "0.99" in summary
    text = buf.getvalue()
    assert "\033[2J" not in text
    assert "already prepared" in text


def test_download_bridge_counts_bytes_even_if_tqdm_does_not():
    from flowllm.download import _Bridge

    seen = {}
    bridge = _Bridge(None, lambda desc, done, total: seen.update(desc=desc, done=done, total=total))
    bridge.open("model.safetensors", 1000, 0)
    bridge.add(400)
    bridge.add(100, total=1000)
    assert seen["desc"] == "model.safetensors"
    assert seen["done"] == 500
    assert seen["total"] == 1000


def test_download_bridge_hides_an_unknown_total():
    from flowllm.download import _Bridge

    seen = []
    bridge = _Bridge(None, lambda *args: seen.append(args))
    bridge.open("weights", None, 0)
    bridge.add(32)
    assert seen == []
    bridge.add(8, total=64)
    assert seen[-1] == ("weights", 40, 64)


def test_file_count_bars_do_not_clobber_the_byte_total():
    from tqdm.auto import tqdm

    from flowllm.download import _Bridge, _patch_hub_tqdm, _restore_hub_tqdm

    seen = {}
    bridge = _Bridge(None, lambda desc, done, total: seen.update(done=done, total=total, desc=desc))
    saved = _patch_hub_tqdm(bridge)
    files = bytes_bar = None
    try:
        files = tqdm(total=12, desc="Fetching 12 files", disable=True)
        files.update(3)
        assert seen == {}
        bytes_bar = tqdm(total=2000, desc="model.safetensors", unit="B", unit_scale=True, disable=True)
        bytes_bar.update(500)
        assert seen["desc"] == "model.safetensors"
        assert seen["done"] == 500
        assert seen["total"] == 2000
        files.update(1)
        assert seen["total"] == 2000
        assert seen["done"] == 500
    finally:
        if files is not None:
            files.close()
        if bytes_bar is not None:
            bytes_bar.close()
        _restore_hub_tqdm(saved)


def test_known_loader_warnings_are_hidden_and_others_are_not():
    import warnings

    from flowllm.download import quiet_libraries

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet_libraries()
        warnings.warn("fix_mistral_regex is unset on this checkpoint", UserWarning)
        warnings.warn(
            "hf_xet.download_files() is deprecated. Use XetSession().new_file_download_group() instead.",
            DeprecationWarning,
        )
        warnings.warn("the download really failed", UserWarning)
    texts = [str(item.message) for item in caught]
    assert not any("mistral" in text for text in texts)
    assert not any("hf_xet" in text for text in texts)
    assert any("really failed" in text for text in texts)


def test_decode_score_passes_a_fast_steady_run():
    from flowllm.selftest import decode_report_lines, score_decode

    steps = [
        {
            "name": "bench 0.5b-int8",
            "status": "ok",
            "bench": {"tokens_per_second": 74.0, "tokens_per_second_std": 1.2},
        },
        {"name": "quality 0.5b-int8", "status": "ok", "agreement": 1.0, "cosine": 0.999},
        {
            "name": "bench 0.5b-int4",
            "status": "ok",
            "bench": {"tokens_per_second": 81.0, "tokens_per_second_std": 2.0},
        },
        {"name": "quality 0.5b-int4", "status": "ok", "agreement": 0.56, "cosine": 0.96},
    ]
    scored = score_decode(steps)
    assert scored["pass"]
    text = "\n".join(decode_report_lines(scored))
    assert "B4 PASS" in text
    assert "74.0" in text
    assert "flowllm selftest --decode" in text


def test_decode_score_fails_the_last_recorded_mac_run():
    # mac-20261110-204452. These are the published numbers, not a new measurement.
    from flowllm.selftest import score_decode

    steps = [
        {
            "name": "bench 0.5b-int8",
            "status": "ok",
            "bench": {"tokens_per_second": 60.5, "tokens_per_second_std": 23.3},
        },
        {"name": "quality 0.5b-int8", "status": "ok", "agreement": 1.0, "cosine": 0.999},
        {
            "name": "bench 0.5b-int4",
            "status": "ok",
            "bench": {"tokens_per_second": 53.0, "tokens_per_second_std": 14.3},
        },
        {"name": "quality 0.5b-int4", "status": "ok", "agreement": 0.56, "cosine": 0.959},
    ]
    scored = score_decode(steps)
    assert not scored["pass"]
    assert not scored["rows"]["int8"]["pass"]
    assert not scored["rows"]["int4"]["pass"]


def test_decode_score_fails_when_int8_leaves_the_reference():
    from flowllm.selftest import score_decode

    steps = [
        {
            "name": "bench 0.5b-int8",
            "status": "ok",
            "bench": {"tokens_per_second": 90.0, "tokens_per_second_std": 1.0},
        },
        {"name": "quality 0.5b-int8", "status": "ok", "agreement": 0.1, "cosine": 0.4},
        {
            "name": "bench 0.5b-int4",
            "status": "ok",
            "bench": {"tokens_per_second": 90.0, "tokens_per_second_std": 1.0},
        },
        {"name": "quality 0.5b-int4", "status": "ok", "agreement": 0.5, "cosine": 0.96},
    ]
    scored = score_decode(steps)
    assert not scored["rows"]["int8"]["pass"]
    assert scored["rows"]["int4"]["pass"]
    assert not scored["pass"]


def test_decode_check_skips_without_an_apple_gpu(tmp_path):
    from flowllm.selftest import _mps_available, run_suite

    if _mps_available():
        return
    report = run_suite(decode=True, dest=tmp_path, banner=False)
    assert report["b4_status"] == "skip"
    assert report["b4_pass"] is None
    assert list(tmp_path.iterdir()) == []


def test_read_pressure_returns_a_swap_figure():
    sample = read_pressure()
    assert "swap_used_bytes" in sample
    assert isinstance(sample["swap_used_bytes"], int)


def test_summary_mentions_a_native_error(tmp_path):
    path = write_summary(
        tmp_path,
        {"started": "t", "quick": True, "airllm": False, "environment": {"native_error": "no compiler"}, "steps": []},
    )
    assert "no compiler" in path.read_text(encoding="utf-8")


def test_big_runs_only_the_14b_rows_on_one_gguf():
    from flowllm.selftest import GGUF_ENGINE, HUGE, _kind, build_big_jobs

    jobs = build_big_jobs(tokens=16, compare=True, gguf=True)
    assert [job.name for job in jobs] == ["14b-llamacpp", "llama.cpp-14b", "ollama-14b"]
    assert {job.model_id for job in jobs} == {HUGE}
    assert jobs[0].external == GGUF_ENGINE
    assert all(_kind(job) == "14b" for job in jobs)
    assert [job.name for job in build_big_jobs(tokens=16, compare=False, gguf=False)] == []


def test_the_7b_override_does_not_leak_into_the_14b_rows(monkeypatch, tmp_path):
    from flowllm import selftest

    monkeypatch.setenv("FLOWLLM_LLAMA_GGUF", "/somewhere/7b.gguf")
    monkeypatch.setattr(selftest, "_download_gguf", lambda repo, filename, size: str(tmp_path / filename))
    monkeypatch.setattr("flowllm.backends.gguf_files.ollama_root", lambda: tmp_path / "no-ollama")
    big = selftest.build_big_jobs(tokens=16, compare=False, gguf=True)[0]
    model, _ = selftest.gguf_for(big)
    assert model.endswith("Qwen2.5-14B-Instruct-Q4_K_M.gguf")
    seven = selftest.Job("7b-llamacpp", selftest.LARGE, None, 16, external=selftest.GGUF_ENGINE)
    assert selftest.gguf_for(seven)[0] == "/somewhere/7b.gguf"


def test_big_moe_runs_flowllm_mlx_against_both_tools_on_the_same_chat_prompt():
    from flowllm import selftest

    jobs = selftest.build_big_jobs(tokens=16, compare=True, gguf=True, size="moe")
    assert [job.name for job in jobs] == ["moe-mlx", "llama.cpp-moe", "ollama-moe"]
    assert jobs[0].external == selftest.MLX_ENGINE
    assert all(selftest._kind(job) == "moe" and job.tokens == selftest.MOE_TOKENS for job in jobs)
    assert [job.name for job in selftest.build_big_jobs(tokens=16, compare=False, gguf=True, size="moe")] == ["moe-mlx"]
    # Both tools run on the CPU, without the repacked copy, greedy, on all cores.
    assert selftest._cpu_only(jobs[1])
    options = selftest._ollama_options(jobs[2])
    assert options["num_gpu"] == 0 and options["temperature"] == 0 and options["num_thread"] >= 1
    assert selftest._ollama_prompt(jobs[2]) == {"prompt": selftest.MOE_CHAT, "raw": True, "warm": True}
    assert selftest.MOE_CHAT.endswith("<|im_start|>assistant\n") and selftest.PROMPT in selftest.MOE_CHAT


def test_a_llama_eval_line_must_fit_its_own_run():
    from flowllm import selftest

    line = "common_perf_print:        eval time =    3225.92 ms /    50 runs   (   64.52 ms per token,    15.50 tokens per second)\n"
    prompt = "common_perf_print: prompt eval time =    4188.90 ms /    19 tokens (  220.47 ms per token,     4.54 tokens per second)\n"
    assert selftest.plausible_llama_eval(prompt + line, elapsed=17.0)
    # Longer than the whole run, or one token: not a decode rate.
    assert not selftest.plausible_llama_eval(prompt + line, elapsed=3.0)
    assert not selftest.plausible_llama_eval("eval time =      17.86 ms /     1 runs   (   17.86 ms per token,    56.00 tokens per second)", 17.0)
    assert not selftest.plausible_llama_eval(prompt, elapsed=17.0)


def test_llama_timings_with_decimal_commas_are_read_whole():
    from flowllm import selftest

    # From a self-test in a German terminal.
    log = (
        "common_perf_print: prompt eval time =    4084,24 ms /    20 tokens (  204,21 ms per token,     4,90 tokens per second)\n"
        "common_perf_print:        eval time =    2890,95 ms /    49 runs   (   59,00 ms per token,    16,95 tokens per second)\n"
    )
    tok_s, ttft = selftest.parse_llama_timings(log)
    assert tok_s == 16.95
    assert abs(ttft - 4.08424) < 1e-9
    assert selftest.plausible_llama_eval(log, elapsed=17.15)
    assert selftest.parse_llama_timings(log.replace(",", "."))[0] == 16.95


def test_the_comparison_lists_flowllm_then_llama_then_ollama_with_words_per_second(tmp_path):
    from flowllm import selftest

    steps = [
        {"name": "mps-check", "status": "skipped"},
        {"name": "compare ollama-moe", "status": "skipped", "reason": "not run: Ollama loads ... long", "short": "not run: swaps"},
        {"name": "compare llama.cpp-moe", "status": "ok", "bench": {"tokens_per_second": 15.0, "ttft_seconds": 4.0, "words_per_second": 11.25}},
        {"name": "bench moe-mlx", "status": "ok", "bench": {"tokens_per_second": 30.0, "ttft_seconds": 0.5, "words_per_second": 22.5}},
    ]
    rows = selftest.versus_rows(steps)
    assert [row["engine"] for row in rows] == ["flowllm", "llama.cpp", "Ollama"]
    assert rows[1]["flowllm_faster"] == 2.0
    assert rows[2]["note"].startswith("not run")
    out = Console(file=io.StringIO(), width=120)
    selftest._print_versus(out, steps)
    text = out.file.getvalue()
    assert text.index("flowllm") < text.index("llama.cpp") < text.index("Ollama")
    assert "22.5" in text and "2.0× faster" in text
    summary = selftest.write_summary(tmp_path, {"big": "moe", "steps": steps}).read_text(encoding="utf-8")
    assert "| flowllm | 22.5 | 30.0 | 0.50 s |" in summary


def test_words_per_second_scales_the_token_rate_by_the_answer():
    from flowllm import selftest

    assert selftest.words_per_second(20.0, 30, 40) == 15.0
    assert selftest.words_per_second(None, 30, 40) is None
    assert selftest.llama_eval_tokens("eval time =    3225.92 ms /    50 runs   (   64.52 ms per token,    15.50 tokens per second)") == 50


def test_llama_runs_with_a_decimal_point_locale():
    from flowllm import selftest

    out, _err = selftest._capture_split([sys.executable, "-c", "import os; print(os.environ.get('LC_ALL'))"], timeout=30)
    assert out.strip() == "C"


def test_ollama_skips_the_moe_row_where_it_swapped():
    from flowllm import selftest

    jobs = selftest.build_big_jobs(tokens=16, compare=True, gguf=True, size="moe")
    ollama = jobs[2]
    assert "swap grew" in selftest._ollama_unsafe(ollama, total_ram=16 * 2**30)
    assert selftest._ollama_unsafe(ollama, total_ram=64 * 2**30) is None
    big = selftest.build_big_jobs(tokens=16, compare=True, gguf=True, size="32b")[-1]
    assert selftest._ollama_unsafe(big, total_ram=16 * 2**30) is None


def test_a_compare_row_that_swaps_is_stopped_and_reported():
    import threading

    from flowllm import selftest

    readings = iter([(1 * 2**30, 1), (1 * 2**30, 1), (2 * 2**30, 2), (3 * 2**30, 2)])
    stopped = threading.Event()

    def read():
        return next(readings, (3 * 2**30, 2))

    def work():
        # The row's own work: it ends when the watch stops what it started.
        stopped.wait(5)
        return {"status": "failed", "reason": "ollama /api/generate failed (connection reset)"}

    watch = selftest.MemoryWatch(swap_limit=int(1.5 * 2**30), interval=0.01, read=read, stop=stopped.set)
    result = selftest._watched(work, watch)
    assert stopped.is_set()
    assert result["status"] == "stopped"
    assert "swap +2.0 GB" in result["reason"]


def test_a_quiet_compare_row_keeps_its_result():
    from flowllm import selftest

    watch = selftest.MemoryWatch(interval=0.01, read=lambda: (2**30, 1), stop=lambda: None)
    assert selftest._watched(lambda: {"status": "ok", "bench": {"tokens_per_second": 10.4}}, watch)["status"] == "ok"


def test_capture_split_keeps_stdout_and_stderr_apart_and_forgets_the_child():
    from flowllm import selftest

    out, err = selftest._capture_split([sys.executable, "-c", "import sys; print('answer'); print('log', file=sys.stderr)"], timeout=30)
    assert out.strip() == "answer" and err.strip() == "log"
    assert not selftest._RUNNING


def test_the_moe_mlx_row_uses_the_tuned_settings(tmp_path, monkeypatch):
    from flowllm import selftest
    from flowllm.backends import mlx_stream, mlx_tune

    model = tmp_path / "models--mlx-community--Qwen3-30B-A3B-Instruct-2507-4bit" / "snapshots" / "abc"
    model.mkdir(parents=True)
    monkeypatch.setattr(mlx_stream, "scan_mlx", lambda *a, **k: [model])
    monkeypatch.setattr(mlx_stream, "available_memory", lambda _moe: 10 * 1024**3)
    monkeypatch.setattr(mlx_tune, "load_tuned", lambda _path: {"knobs": {"reserve_gb": 2.0, "workers": 8, "draft": None, "draft_k": 0}})
    seen = {}

    def runner(path, knobs, prompts, tokens, *, available_bytes):
        seen.update(path=path, knobs=knobs, prompts=prompts, tokens=tokens)
        trial = mlx_tune.Trial(knobs, tokens_per_second=24.0, ttft_seconds=1.1, text="A layer ...")
        trial.detail = {"slots": "68 of 128 per layer"}
        return trial

    job = selftest.build_big_jobs(tokens=16, compare=False, gguf=False, size="moe")[0]
    result = selftest._bench_mlx(job, repeats=3, runner=runner)
    assert seen["path"] == model and seen["knobs"] == mlx_tune.Knobs(2.0, 8)
    assert seen["prompts"] == (selftest.PROMPT,) * 3 and seen["tokens"] == selftest.MOE_TOKENS
    assert result["status"] == "ok" and result["bench"]["tokens_per_second"] == 24.0
    assert result["note"].startswith("tuned: reserve 2 GB")


def test_big_32b_uses_its_own_file_and_fewer_tokens():
    from flowllm.selftest import GIANT, _kind, build_big_jobs

    jobs = build_big_jobs(tokens=16, compare=True, gguf=True, size="32b")
    assert [job.name for job in jobs] == ["32b-llamacpp", "32b-llamacpp-draft", "llama.cpp-32b", "ollama-32b"]
    assert [job.draft for job in jobs] == [False, True, False, False]
    assert {job.model_id for job in jobs} == {GIANT}
    assert all(job.tokens == 16 for job in jobs)
    assert all(_kind(job) == "32b" for job in jobs)
