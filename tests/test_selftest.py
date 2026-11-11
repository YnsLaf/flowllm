import io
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
    bridge = _Bridge(None, None, lambda desc, done, total: seen.update(desc=desc, done=done, total=total))
    bridge.open("model.safetensors", 1000, 0)
    bridge.add(400)
    bridge.add(100, total=1000)
    assert seen["desc"] == "model.safetensors"
    assert seen["done"] == 500
    assert seen["total"] == 1000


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


def test_big_32b_uses_its_own_file_and_fewer_tokens():
    from flowllm.selftest import GIANT, _kind, build_big_jobs

    jobs = build_big_jobs(tokens=16, compare=True, gguf=True, size="32b")
    assert [job.name for job in jobs] == ["32b-llamacpp", "32b-llamacpp-draft", "llama.cpp-32b", "ollama-32b"]
    assert [job.draft for job in jobs] == [False, True, False, False]
    assert {job.model_id for job in jobs} == {GIANT}
    assert all(job.tokens == 16 for job in jobs)
    assert all(_kind(job) == "32b" for job in jobs)
