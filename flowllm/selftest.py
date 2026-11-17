"""One command that prepares, times, and packs a Mac report.

The heavy work is the real models. This module keeps going when one of them
fails, and it writes the zip even then. A second run skips any directory
that already has a ``flowllm.json``.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from .hardware import detect
from .manifest import is_prepared
from .ui import ACCENT, WARN, console as make_console, format_bytes, show_banner

PROMPT = "Explain what a transformer layer does in two short sentences."
_LOG: dict = {"path": None, "out": None, "download": None, "shard": None}
SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE = "Qwen/Qwen2.5-7B-Instruct"
# Larger than the pin budget on a 16 GB Mac. Only the GGUF is used: a
# float16 prepare of 14B would download about 28 GB and hold it in RAM.
HUGE = "Qwen/Qwen2.5-14B-Instruct"
GIANT = "Qwen/Qwen2.5-32B-Instruct"
# A mixture-of-experts model larger than RAM: flowllm's MLX expert cache
# against llama.cpp and Ollama on the Q4_K_M GGUF of the same model.
MOE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
MOE_MLX = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
BIG_MODELS = {"14b": HUGE, "32b": GIANT, "moe": MOE}
# Its speed depends on which experts the text needs, so every engine gets
# the same chat prompt, in Qwen's template, and enough tokens to see it.
MOE_TOKENS = 64
MOE_CHAT = "<|im_start|>user\n" + PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
# Download plus prepared copies. These are sizes, not measured runtimes.
QUICK_DISK = 4 * 1024**3
FULL_DISK = 30 * 1024**3


@dataclass(frozen=True)
class Job:
    name: str
    model_id: str
    quant: str | None
    tokens: int
    reference: str | None = None
    airllm: bool = False
    external: str | None = None
    pull: str | None = None
    draft: bool = False


def build_big_jobs(tokens: int, compare: bool, gguf: bool, size: str = "14b") -> list[Job]:
    """The larger-than-RAM rows: one GGUF through flowllm, llama.cpp, and Ollama.

    Capped at 16 tokens: llama.cpp and Ollama need about 25 s per token on
    32B, so 16 tokens is already most of an hour for the whole run.
    """
    model = BIG_MODELS[size]
    if size == "moe":
        count = max(tokens, MOE_TOKENS)
        jobs = [Job("moe-mlx", model, None, count, external=MLX_ENGINE)]
        if compare:
            jobs.append(Job("llama.cpp-moe", model, None, count, external="llama"))
            jobs.append(Job("ollama-moe", model, None, count, external="ollama"))
        return jobs
    count = min(tokens, 16)
    jobs = []
    if gguf:
        jobs.append(Job(f"{size}-llamacpp", model, None, count, external=GGUF_ENGINE))
        # The same file with a small Qwen2.5 guessing ahead. Only the streamed
        # 32B was measured to gain from it.
        if size == "32b":
            jobs.append(Job(f"{size}-llamacpp-draft", model, None, count, external=GGUF_ENGINE, draft=True))
    if compare:
        jobs.append(Job(f"llama.cpp-{size}", model, None, count, external="llama"))
        jobs.append(Job(f"ollama-{size}", model, None, count, external="ollama"))
    return jobs


def build_jobs(quick: bool, airllm: bool, tokens: int, compare: bool = False, gguf: bool = False) -> list[Job]:
    jobs = [
        Job("0.5b-fp16", SMALL, None, tokens),
        Job("0.5b-int8", SMALL, "int8", tokens, reference="0.5b-fp16"),
        Job("0.5b-int4", SMALL, "int4", tokens, reference="0.5b-fp16"),
    ]
    if airllm:
        jobs.append(Job("0.5b-airllm", SMALL, None, tokens, airllm=True))
    if not quick:
        jobs.append(Job("7b-int8", LARGE, "int8", min(tokens, 8)))
        jobs.append(Job("7b-int4", LARGE, "int4", min(tokens, 8), reference="7b-int8"))
        if airllm:
            jobs.append(Job("7b-airllm", LARGE, None, min(tokens, 8), airllm=True))
    if gguf:
        # The same Q4_K_M file the llama.cpp row times, through flowllm.
        which, name = (SMALL, "0.5b-llamacpp") if quick else (LARGE, "7b-llamacpp")
        jobs.append(Job(name, which, None, min(tokens, 16), external=GGUF_ENGINE))
    if compare:
        tag = "qwen2.5:0.5b" if quick else "qwen2.5:7b"
        which = SMALL if quick else LARGE
        jobs.append(Job("ollama", which, None, min(tokens, 16), external="ollama", pull=tag))
        jobs.append(Job("llama.cpp", which, None, min(tokens, 16), external="llama"))
    return jobs


def model_dir(cache: Path, job: Job) -> Path:
    slug = job.model_id.split("/")[-1]
    if job.quant:
        slug = f"{slug}-{job.quant}"
    return cache / slug


def collect_environment() -> dict:
    """Versions and devices. Native-kernel probing compiles on first use."""
    hardware = detect()
    env = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "processor": hardware.processor,
        "ram_total_bytes": hardware.ram_total,
        "ram_free_bytes": hardware.ram_free,
        "backend": hardware.backend,
        "device": hardware.device,
        "unified": hardware.unified,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "compiler": shutil.which("clang++") or shutil.which("g++"),
    }
    if platform.system() == "Darwin":
        env["macos"] = _capture(["sw_vers"])
        env["chip"] = _capture(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        env["macos"] = None
        env["chip"] = hardware.processor
    try:
        from .backends.mlx import status as mlx_status

        env["mlx"] = mlx_status()
    except Exception as exc:
        env["mlx"] = f"unavailable ({type(exc).__name__}: {exc})"
    try:
        from .native import backend, isa

        env["native_backend"] = backend()
        env["native_isa"] = isa()
    except Exception as exc:
        env["native_backend"] = "failed"
        env["native_isa"] = None
        env["native_error"] = f"{type(exc).__name__}: {exc}"
    env["pressure"] = read_pressure()
    return env


def read_pressure() -> dict:
    """Swap and, on macOS, the memory_pressure tool. Missing tools are omitted."""
    if sys.platform == "darwin":
        swap_text = _capture(["sysctl", "-n", "vm.swapusage"])
        return {
            "source": "sysctl",
            "swap": swap_text,
            "swap_used_bytes": _parse_swap_used(swap_text),
            "memory_pressure": _capture(["memory_pressure"], timeout=5),
        }
    info = _meminfo()
    total = info.get("SwapTotal", 0)
    free = info.get("SwapFree", 0)
    payload = {
        "source": "proc",
        "swap_total_bytes": total,
        "swap_free_bytes": free,
        "swap_used_bytes": max(0, total - free),
        "mem_available_bytes": info.get("MemAvailable"),
    }
    psi = Path("/proc/pressure/memory")
    if psi.is_file():
        try:
            payload["psi"] = psi.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    return payload


class PressureMonitor:
    """Sample swap while a prepare or a benchmark is running."""

    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples = [read_pressure()]
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 2)
        self.samples.append(read_pressure())
        used = [sample.get("swap_used_bytes") for sample in self.samples]
        used = [value for value in used if isinstance(value, int)]
        return {
            "samples": len(self.samples),
            "swap_used_start_bytes": used[0] if used else None,
            "swap_used_end_bytes": used[-1] if used else None,
            "swap_used_peak_bytes": max(used) if used else None,
        }

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.samples.append(read_pressure())
            except Exception:
                return


def disk_report(path: Path, quick: bool) -> dict:
    usage = shutil.disk_usage(path)
    need = QUICK_DISK if quick else FULL_DISK
    return {
        "path": str(path),
        "free_bytes": usage.free,
        "need_bytes": need,
        "tight": usage.free < need,
    }


# Last recorded 0.5B int8/int4 on the M5 (mac-20261110-204452) was about
# 60 and 53 tok/s with a spread of 14 to 23. The bar is the rate fp16 was
# already near, and a spread that is no longer that coin flip.
DECODE_MIN_TPS = 70.0
DECODE_MAX_STD = 8.0
DECODE_INT8_MIN_AGREEMENT = 0.9
DECODE_INT4_MIN_COSINE = 0.90


def _mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def score_decode(steps: list[dict]) -> dict:
    """Pass or fail for 0.5B int8 and int4. Uses only numbers in ``steps``."""
    rows = {}
    passed = True
    for quant in ("int8", "int4"):
        bench_step = _step_named(steps, f"bench 0.5b-{quant}")
        quality = _step_named(steps, f"quality 0.5b-{quant}")
        bench = bench_step.get("bench") if isinstance(bench_step.get("bench"), dict) else {}
        if bench_step.get("status") not in (None, "ok"):
            bench = {}
        rate = bench.get("tokens_per_second")
        std = bench.get("tokens_per_second_std")
        agreement = quality.get("agreement")
        cosine = quality.get("cosine")
        reasons = []
        if not isinstance(rate, (int, float)):
            reasons.append("no tok/s")
        elif float(rate) < DECODE_MIN_TPS:
            reasons.append(f"{float(rate):.1f} tok/s is under {DECODE_MIN_TPS:.0f}")
        if not isinstance(std, (int, float)):
            reasons.append("no spread")
        elif float(std) > DECODE_MAX_STD:
            reasons.append(f"spread {float(std):.1f} is over {DECODE_MAX_STD:.0f}")
        if quant == "int8":
            if not isinstance(agreement, (int, float)) or float(agreement) < DECODE_INT8_MIN_AGREEMENT:
                reasons.append(f"agreement with fp16 is under {DECODE_INT8_MIN_AGREEMENT:.1f}")
        elif not isinstance(cosine, (int, float)) or float(cosine) < DECODE_INT4_MIN_COSINE:
            reasons.append(f"cosine vs fp16 is under {DECODE_INT4_MIN_COSINE:.2f}")
        row_pass = not reasons
        passed = passed and row_pass
        rows[quant] = {
            "pass": row_pass,
            "tokens_per_second": rate if isinstance(rate, (int, float)) else None,
            "tokens_per_second_std": std if isinstance(std, (int, float)) else None,
            "agreement": agreement if isinstance(agreement, (int, float)) else None,
            "cosine": cosine if isinstance(cosine, (int, float)) else None,
            "reasons": reasons,
        }
    return {"pass": passed, "rows": rows}


def decode_report_lines(scored: dict) -> list[str]:
    lines = [
        "B4  Qwen2.5-0.5B int8/int4 decode",
        "command  flowllm selftest --decode",
        (
            f"bar  mean >= {DECODE_MIN_TPS:.0f} tok/s, std <= {DECODE_MAX_STD:.0f}, "
            f"int8 agreement >= {DECODE_INT8_MIN_AGREEMENT:.1f}, "
            f"int4 cosine >= {DECODE_INT4_MIN_COSINE:.2f}"
        ),
    ]
    for name in ("int8", "int4"):
        lines.append(_decode_row_line(name, scored["rows"][name]))
    lines.append("B4 PASS" if scored["pass"] else "B4 FAIL")
    return lines


def _decode_row_line(name: str, row: dict) -> str:
    if row.get("tokens_per_second") is None:
        why = "; ".join(row.get("reasons") or [])
        return f"  {name}  no measurement  FAIL  {why}".rstrip()
    rate = float(row["tokens_per_second"])
    std = row.get("tokens_per_second_std")
    spread = f"{float(std):.1f}" if isinstance(std, (int, float)) else "—"
    bits = []
    if isinstance(row.get("agreement"), (int, float)):
        bits.append(f"agreement {float(row['agreement']):.3f}")
    if isinstance(row.get("cosine"), (int, float)):
        bits.append(f"cosine {float(row['cosine']):.3f}")
    flag = "PASS" if row["pass"] else "FAIL"
    why = "" if row["pass"] else "  " + "; ".join(row.get("reasons") or [])
    extra = ("  " + "  ".join(bits)) if bits else ""
    return f"  {name}  {rate:.1f} ± {spread} tok/s{extra}  {flag}{why}"


def _step_named(steps: list[dict], name: str) -> dict:
    for step in steps:
        if step.get("name") == name:
            return step
    return {}


def _print_decode_skip(out) -> None:
    out.print("B4 SKIP  this process has no Apple GPU, so the decode rate was not measured.")
    out.print("On the Mac, from the flowllm environment:")
    out.print("  flowllm selftest --decode")


def run_suite(
    *,
    quick: bool = False,
    big: bool | str = False,
    airllm: bool = False,
    compare: bool | None = None,
    repeats: int = 3,
    tokens: int = 16,
    dest: Path | None = None,
    cache: Path | None = None,
    banner: bool = True,
    wait_for_memory: bool = True,
    out=None,
    jobs: list[Job] | None = None,
    prepare_fn=None,
    bench_fn=None,
    quality_fn=None,
    mps_fn=None,
    env_fn=None,
    decode: bool = False,
) -> dict:
    """Run the suite. Injected callables are how the tests avoid downloads."""
    from .download import quiet_libraries

    quiet_libraries()
    out = out or make_console()
    if decode and jobs is None and not _mps_available():
        if banner:
            show_banner(out, animate=False)
        _print_decode_skip(out)
        return {"decode": True, "b4_status": "skip", "b4_pass": None, "zip": None}
    if decode and jobs is None:
        # The reference is fp16, so the trio is prepared. Three repeats is
        # the smallest sample the spread check means anything on.
        quick = True
        airllm = False
        compare = False
        repeats = max(int(repeats), 3)
    started = datetime.now(timezone.utc)
    stamp = started.astimezone().strftime("%Y%m%d-%H%M%S")
    root = Path(dest) if dest else Path.home() / "flowllm-results"
    folder = root / f"mac-{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    cache = Path(cache) if cache else Path.home() / ".cache" / "flowllm" / "selftest"
    cache.mkdir(parents=True, exist_ok=True)
    log_path = folder / "log.txt"
    _LOG["path"] = log_path
    _LOG["out"] = out
    work = _WorkBar(out)
    _LOG["download"] = work.download
    _LOG["shard"] = work.shard
    memory_stop = threading.Event()
    memory_thread = threading.Thread(target=_memory_line, args=(work, memory_stop), daemon=True)
    memory_thread.start()
    if banner:
        show_banner(out, animate=False)

    tools = external_tools()
    if compare is None and jobs is None:
        compare = bool(tools["ollama"] or tools["llama"])
    compare = bool(compare)
    if jobs is None:
        from .backends.llamacpp import available as llamacpp_available

        if decode:
            jobs = build_jobs(True, False, tokens, compare=False, gguf=False)
        elif big:
            jobs = build_big_jobs(tokens, compare, gguf=llamacpp_available(), size=_big_size(big))
        else:
            jobs = build_jobs(quick, airllm, tokens, compare, gguf=llamacpp_available())
    report_tools = tools
    steps: list[dict] = []

    def log(message: str) -> None:
        out.print(message)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    report = {
        "started": started.isoformat(),
        "quick": quick,
        "decode": decode,
        "big": _big_size(big) if big else None,
        "airllm": airllm,
        "repeats": repeats,
        "tokens": tokens,
        "cache": str(cache),
        "folder": str(folder),
    }
    try:
        report["compare"] = compare
        report["tools"] = tools
        if big:
            size = _big_size(big)
            _repo, _file, weight = _GGUF[size]
            if size == "moe":
                out.print(f"[{ACCENT}]plan[/]  larger than RAM: Qwen3-30B-A3B on flowllm (MLX, expert cache), llama.cpp and Ollama (Q4_K_M, CPU)")
            else:
                out.print(f"[{ACCENT}]plan[/]  larger than RAM: Qwen2.5-{size.upper()} Q4_K_M on flowllm (llama.cpp), llama.cpp, Ollama")
            out.print(f"[dim]{', '.join(job.name for job in jobs)}. {repeats} repeats, greedy. "
                      f"The {weight} GGUF is downloaded once if it is missing. Close large apps first.[/dim]")
        else:
            _print_plan(out, jobs, quick, repeats, tools, compare)
        if decode:
            out.print(
                "[dim]B4  0.5B int8 and int4 must hold at least 70 tok/s with std at most 8, "
                "and stay in agreement with the fp16 reference.[/dim]"
            )
        report["environment"] = (env_fn or collect_environment)()
        (folder / "environment.json").write_text(json.dumps(report["environment"], indent=2) + "\n", encoding="utf-8")
        _print_environment(out, report["environment"])
        report["disk"] = disk_report(root, quick)
        _print_disk(out, report["disk"], quick)
        if big and _big_size(big) == "moe" and wait_for_memory:
            from .memory_prep import prepare_memory

            # flowllm's MoE speed follows the memory free when it loads.
            report["free_at_start_bytes"] = prepare_memory(out)

        if big:
            # The big rows are GGUF files on llama.cpp. The Metal check is for
            # the flowllm engine, and its 152064x3584 test matrices pushed a
            # 16 GB Mac to critical memory pressure before the 32B run began.
            steps.append({"name": "mps-check", "status": "skipped", "reason": "not used by the GGUF rows"})
        else:
            steps.append(_guard("mps-check", lambda: (mps_fn or _mps)(), log))
        _save(folder, report, steps)

        for index, job in enumerate(jobs, start=1):
            if job.model_id == LARGE and (index == 1 or jobs[index - 2].model_id != LARGE):
                out.print(f"[{WARN}]7B prepare loads the float16 weights. Close other large apps. A 16 GB Mac will swap.[/]")
            log(f"\n[{ACCENT}]{job.name}[/]  {job.model_id}  quant {job.quant or 'fp16'}")
            if job.external == GGUF_ENGINE:
                work.idle()
                steps.append(_guard(f"bench {job.name}", lambda job=job: _bench_gguf(job, repeats, folder, bench_fn), log))
                _save(folder, report, steps)
                continue
            if job.external == MLX_ENGINE:
                work.idle()
                steps.append(_guard(f"bench {job.name}", lambda job=job: _bench_mlx(job, repeats), log))
                _save(folder, report, steps)
                continue
            if job.external:
                work.idle()
                steps.append(_guard(f"compare {job.name}", lambda job=job: _watched(lambda: _compare(job)), log))
                _save(folder, report, steps)
                continue
            if job.airllm:
                work.idle()
                steps.append(_guard(f"bench {job.name}", lambda job=job: _bench_air(job, repeats, folder, bench_fn), log))
                _save(folder, report, steps)
                continue
            destination = model_dir(cache, job)
            steps.append(
                _guard(
                    f"prepare {job.name}",
                    lambda job=job, destination=destination: _prepare(job, destination, out, prepare_fn, log),
                    log,
                )
            )
            _save(folder, report, steps)
            if not is_prepared(destination):
                steps.append({"name": f"bench {job.name}", "status": "skipped", "reason": "prepare did not finish"})
                _save(folder, report, steps)
                continue
            work.idle()
            steps.append(
                _guard(
                    f"bench {job.name}",
                    lambda job=job, destination=destination: _bench_flow(job, destination, repeats, folder, bench_fn),
                    log,
                )
            )
            if job.reference:
                work.idle()
                ref_dir = model_dir(cache, _job_named(jobs, job.reference))
                steps.append(
                    _guard(
                        f"quality {job.name}",
                        lambda job=job, destination=destination, ref_dir=ref_dir: _quality(job, destination, ref_dir, quality_fn),
                        log,
                    )
                )
            _save(folder, report, steps)
    except KeyboardInterrupt:
        report["interrupted"] = True
        log("\n[dim]stopped, writing what finished[/dim]")
    finally:
        report["steps"] = steps
        report["finished"] = datetime.now(timezone.utc).isoformat()
        _save(folder, report, steps)
        summary = write_summary(folder, report)
        chart = _chart(folder, report)
        archive = root / f"{folder.name}.zip"
        report["summary"] = str(summary)
        report["chart"] = str(chart) if chart else None
        report["zip"] = str(archive)
        with summary.open("a", encoding="utf-8") as handle:
            handle.write(f"\nZip: {archive}\n")
        _save(folder, report, steps)
        archive = _zip(folder, archive)
        report["zip"] = str(archive) if archive else None
        memory_stop.set()
        memory_thread.join(timeout=3)
        work.close()
        _print_table(out, steps)
        if report.get("big") == "moe":
            _print_versus(out, steps)
        if decode:
            scored = score_decode(steps)
            report["b4"] = scored
            report["b4_pass"] = bool(scored["pass"])
            report["b4_status"] = "pass" if scored["pass"] else "fail"
            for line in decode_report_lines(scored):
                out.print(line)
            _save(folder, report, steps)
        failed = [step for step in steps if step.get("status") == "failed"]
        if archive is not None:
            out.print(f"\n[{ACCENT}]report[/]  {archive}")
        else:
            out.print(f"\n[{WARN}]report folder[/]  {folder}")
        if failed:
            out.print(f"[{WARN}]{len(failed)} step(s) failed[/]  see summary.md")
    return report


def write_summary(folder: Path, report: dict) -> Path:
    lines = [
        "# flowllm Mac report",
        "",
        f"Started {report.get('started', '')}.",
        f"Quick mode: {report.get('quick')}. AirLLM: {report.get('airllm')}.",
        "",
    ]
    if report.get("big") == "moe" and len(versus_rows(report.get("steps") or [])) >= 2:
        lines += ["## flowllm against llama.cpp and Ollama", "", "| engine | words/s | tokens/s | first token | flowllm is |", "|---|---:|---:|---:|---|"]
        for row in versus_rows(report.get("steps") or []):
            cells = [
                f"{row['words_per_second']:.1f}" if row["words_per_second"] else "—",
                f"{row['tokens_per_second']:.1f}" if row["tokens_per_second"] else "—",
                f"{row['ttft_seconds']:.2f} s" if row["ttft_seconds"] else "—",
                f"{row['flowllm_faster']:.1f}× faster" if row.get("flowllm_faster") else row["note"],
            ]
            lines.append(f"| {row['engine']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Environment", ""]
    env = report.get("environment") or {}
    for key in (
        "platform",
        "chip",
        "macos",
        "python",
        "torch",
        "ram_total_bytes",
        "ram_free_bytes",
        "mps_available",
        "compiler",
        "native_backend",
        "native_isa",
        "backend",
        "device",
        "mlx",
    ):
        if key in env:
            lines.append(f"- {key}: {env.get(key)}")
    if env.get("native_error"):
        lines.append(f"- native_error: {env['native_error']}")
    disk = report.get("disk") or {}
    if disk:
        lines += [
            "",
            "## Disk",
            "",
            f"- free: {disk.get('free_bytes')}",
            f"- wanted: {disk.get('need_bytes')}",
            f"- tight: {disk.get('tight')}",
        ]
    lines += ["", "## Steps", ""]
    for step in report.get("steps") or []:
        lines.append(f"### {step.get('name')}")
        lines.append("")
        lines.append(f"status: {step.get('status')}")
        if step.get("reason"):
            lines.append(f"")
            lines.append(step["reason"])
        if step.get("error"):
            lines.append("")
            lines.append("```")
            lines.append(str(step["error"])[:4000])
            lines.append("```")
        bench = step.get("bench")
        if isinstance(bench, dict) and bench.get("status") == "ok":
            lines += [
                "",
                f"- tok/s: {_num(bench.get('tokens_per_second'))} ± {_num(bench.get('tokens_per_second_std'))}",
                f"- ttft: {_num(bench.get('ttft_seconds'))} s",
                f"- peak rss: {bench.get('peak_rss_bytes')}",
                f"- placement: {bench.get('pinned')}",
                f"- text: {bench.get('text')}",
            ]
            per_token = bench.get("profile_per_token") or {}
            if per_token:
                bits = ", ".join(
                    f"{key} {_num(per_token.get(key))}s" for key in ("read", "copy", "dequant", "matmul")
                )
                lines.append(f"- per token: {bits}")
            for label, key in (
                ("pin budget", "pin_budget_bytes"),
                ("weights", "weight_bytes"),
                ("free at plan", "ram_free_bytes"),
                ("reclaimable", "reclaimable_bytes"),
                ("mps allocated", "mps_allocated_bytes"),
            ):
                value = bench.get(key)
                if isinstance(value, int) and (value > 0 or key in {"pin_budget_bytes", "weight_bytes", "ram_free_bytes"}):
                    lines.append(f"- {label}: {format_bytes(value)}")
        if step.get("cosine") is not None:
            lines += [
                "",
                f"- cosine vs {step.get('reference')}: {step.get('cosine')}",
                f"- agreement: {step.get('agreement')}",
                f"- reference text: {step.get('reference_text')}",
                f"- candidate text: {step.get('text')}",
            ]
        pressure = step.get("pressure")
        if isinstance(pressure, dict):
            lines.append(f"- swap peak bytes: {pressure.get('swap_used_peak_bytes')}")
        lines.append("")
    if report.get("interrupted"):
        lines += ["The run was interrupted. Prepared models were kept.", ""]
    path = folder / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _WorkBar:
    """Download bytes only while a download is running. Memory is a text line.

    One shared task with a byte column prints ``0/? bytes`` for the whole
    benchmark, because that task's total stays unknown.
    """

    def __init__(self, out):
        self.out = out
        self.tty = bool(getattr(getattr(out, "file", None), "isatty", lambda: False)())
        self.status = None
        self.status_task = None
        self.dl = None
        self.dl_task = None
        self.download_active = False
        self._last_print = 0.0
        if not self.tty:
            return
        from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

        self.status = Progress(
            SpinnerColumn(style=ACCENT),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=out,
            transient=False,
        )
        self.status_task = self.status.add_task("starting", total=None)
        self.status.start()

    def download(self, desc, done, total) -> None:
        # No total means the column would read "0/? bytes". Stay hidden.
        try:
            total_i = int(total)
        except (TypeError, ValueError):
            return
        if isinstance(total, bool) or total_i <= 0:
            return
        done_i = int(done or 0)
        self.download_active = True
        if not self.tty:
            self._print(desc or "download", done_i, total_i)
            return
        self._ensure_download(total_i)
        self.dl.update(
            self.dl_task,
            description=str(desc or "download")[:48],
            completed=min(done_i, total_i),
            total=total_i,
            visible=True,
        )

    def shard(self, index, total, name) -> None:
        self.idle()
        text = f"{name}  {index}/{total}" if total else str(name)
        self._status(text)

    def memory(self, text: str) -> None:
        # Do not touch the download task. An idle byte column is the "0/?" line.
        self._status(text)

    def idle(self) -> None:
        self.download_active = False
        if self.dl is not None:
            self.dl.stop()
            self.dl = None
            self.dl_task = None

    def _ensure_download(self, total: int) -> None:
        if self.dl is not None:
            return
        from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

        from .download import _KnownBytesColumn

        self.dl = Progress(
            TextColumn("{task.description}"),
            BarColumn(bar_width=28),
            _KnownBytesColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=self.out,
            transient=True,
        )
        self.dl_task = self.dl.add_task("download", total=total, completed=0, visible=False)
        self.dl.start()

    def _status(self, text: str) -> None:
        if self.status is not None and self.status_task is not None:
            self.status.update(self.status_task, description=str(text)[:80])
            return
        self._print(text, None, None)

    def _print(self, desc, done, total) -> None:
        now = time.perf_counter()
        if now - self._last_print < 1.5:
            return
        self._last_print = now
        if total:
            self.out.print(f"[dim]{desc}  {done}/{total}[/dim]")
        elif desc:
            self.out.print(f"[dim]{desc}[/dim]")

    def close(self) -> None:
        if self.dl is not None:
            self.dl.stop()
            self.dl = None
        if self.status is not None:
            self.status.stop()
            self.status = None


def _memory_line(work: _WorkBar, stop: threading.Event) -> None:
    while not stop.wait(2.0):
        try:
            sample = read_pressure()
        except Exception:
            return
        used = sample.get("swap_used_bytes")
        avail = sample.get("mem_available_bytes")
        bits = []
        if isinstance(used, int):
            bits.append(f"swap {format_bytes(used)}")
        if isinstance(avail, int):
            bits.append(f"free {format_bytes(avail)}")
        if bits:
            work.memory("  ".join(bits))


def _print_plan(out, jobs: list[Job], quick: bool, repeats: int, tools: dict | None = None, compare: bool = False) -> None:
    names = ", ".join(job.name for job in jobs)
    scope = "0.5B only" if quick else "0.5B, then 7B int8 and int4"
    out.print(f"[{ACCENT}]plan[/]  {scope}")
    out.print(f"[dim]{names}[/dim]")
    out.print(
        f"[dim]{repeats} repeats, greedy. "
        "The first run is the download and prepare. A later run skips directories that already have flowllm.json.[/dim]"
    )
    if quick:
        out.print("[dim]Disk for the 0.5B trio is on the order of 4 GB. Time is dominated by the first prepare, not the 16-token timings.[/dim]")
    else:
        out.print(
            "[dim]Disk for the full set is on the order of 30 GB: the 7B download is about 15 GB and prepare writes another copy. "
            "The 7B prepare holds the float16 weights in RAM. On 16 GB that means swap, and it is the long part of the run.[/dim]"
        )
    tools = tools or {}
    if compare and tools.get("ollama"):
        tag = "qwen2.5:0.5b" if quick else "qwen2.5:7b"
        out.print(f"[dim]ollama is at {tools['ollama']}. If {tag} is missing it will be pulled (about 0.4 GB or 4.7 GB).[/dim]")
    elif not tools.get("ollama"):
        out.print("[dim]ollama was not found. Install it and rerun to compare.[/dim]")
    if compare and tools.get("llama"):
        out.print("[dim]llama-cli is installed. A Q4_K_M GGUF is downloaded if FLOWLLM_LLAMA_GGUF is unset (0.4 GB for --quick, about 4.7 GB otherwise).[/dim]")
    elif not tools.get("llama"):
        out.print("[dim]llama-cli was not found. Install it and rerun to compare.[/dim]")


def _print_environment(out, env: dict) -> None:
    ram = format_bytes(env.get("ram_total_bytes"))
    out.print(
        f"[{ACCENT}]machine[/]  {env.get('system')}  {env.get('chip') or env.get('processor')}  {ram}"
    )
    out.print(
        f"[dim]python {env.get('python')}  torch {env.get('torch')}  "
        f"mps {env.get('mps_available')}  compiler {env.get('compiler') or 'none'}  "
        f"kernel {env.get('native_backend')} {env.get('native_isa') or ''}[/dim]"
    )


def _print_disk(out, disk: dict, quick: bool) -> None:
    free = format_bytes(disk.get("free_bytes"))
    need = format_bytes(disk.get("need_bytes"))
    if disk.get("tight"):
        out.print(f"[{WARN}]disk[/]  {free} free, this run wants about {need}.")
        if not quick:
            out.print(f"[{WARN}]Free space is tight for 7B. Use --quick, or clear space before the download.[/]")
    else:
        out.print(f"[dim]disk {free} free, wanted about {need}[/dim]")


def _prepare(job: Job, destination: Path, out, prepare_fn, log) -> dict:
    if is_prepared(destination):
        log(f"[dim]already prepared {destination}[/dim]")
        return {"status": "skipped", "path": str(destination), "reason": "flowllm.json already present"}
    log(f"preparing -> {destination}")
    monitor = PressureMonitor()
    monitor.start()
    try:
        fn = prepare_fn or _default_prepare
        fn(job.model_id, destination, job.quant, out)
    finally:
        pressure = monitor.stop()
    if not is_prepared(destination):
        raise RuntimeError(f"prepare finished without {destination / 'flowllm.json'}")
    return {"status": "ok", "path": str(destination), "pressure": pressure}


def _default_prepare(model_id: str, destination: Path, quant: str | None, out) -> None:
    from .prepare import prepare

    prepare(
        model_id,
        destination,
        quant=quant,
        storage_dtype=torch.float16,
        on_shard=_LOG.get("shard"),
        on_download=_LOG.get("download"),
        console=None if _LOG.get("download") else out,
    )


def _bench_flow(job: Job, destination: Path, repeats: int, folder: Path, bench_fn) -> dict:
    fn = bench_fn or _default_bench
    monitor = PressureMonitor()
    monitor.start()
    try:
        bench = fn(job, str(destination), repeats, folder)
    finally:
        pressure = monitor.stop()
    if not isinstance(bench, dict):
        raise RuntimeError("benchmark returned nothing")
    if bench.get("status") not in (None, "ok"):
        raise RuntimeError(bench.get("error") or bench.get("status"))
    return {"status": "ok", "bench": bench, "pressure": pressure, "path": str(destination)}


def _bench_air(job: Job, repeats: int, folder: Path, bench_fn) -> dict:
    try:
        import airllm  # noqa: F401
    except Exception as exc:
        return {"status": "skipped", "reason": f"AirLLM is not importable ({type(exc).__name__}: {exc})"}
    fn = bench_fn or _default_bench
    monitor = PressureMonitor()
    monitor.start()
    try:
        bench = fn(job, job.model_id, repeats, folder)
    finally:
        pressure = monitor.stop()
    if bench.get("status") not in (None, "ok"):
        raise RuntimeError(bench.get("error") or bench.get("status"))
    return {"status": "ok", "bench": bench, "pressure": pressure}


def _default_bench(job: Job, model: str, repeats: int, folder: Path) -> dict:
    from .benchmark import _repeat

    payload = {"backend": "airllm" if job.airllm else "flowllm", "model": model, "attn": "sdpa"}
    if not job.airllm:
        payload["kv_bits"] = "16"
    # auto lets FlowLLM pick bfloat16 on MPS. AirLLM's loader only understands
    # the concrete torch names, and it ignores dtype when the API has none.
    dtype = "float16" if job.airllm else "auto"
    return _repeat(job.name, sys.executable, payload, PROMPT, job.tokens, dtype, repeats, folder, None)


def _quality(job: Job, candidate: Path, reference: Path, quality_fn) -> dict:
    if not is_prepared(reference):
        return {"status": "skipped", "reason": f"reference {reference.name} is not prepared"}
    fn = quality_fn or _default_quality
    # 7B float16 does not fit a 16 GB machine. The reference there is int8.
    low_memory = job.model_id == LARGE
    payload = fn(reference, candidate, PROMPT, low_memory)
    payload["status"] = payload.get("status", "ok")
    payload["reference"] = job.reference
    return payload


def _default_quality(reference: Path, candidate: Path, prompt: str, low_memory: bool) -> dict:
    import torch.nn.functional as F

    from .engine import FlowLLM

    ref = FlowLLM(reference, attn_implementation="sdpa", low_memory=low_memory)
    try:
        ids = ref.encode(prompt)
        with torch.no_grad():
            ref_logits = ref.model(ids.to(ref.device)).logits[0, -1].float().cpu()
        ref_gen = ref.generate(input_ids=ids, max_new_tokens=16, temperature=0.0)
    finally:
        ref.close()
    cand = FlowLLM(candidate, attn_implementation="sdpa", low_memory=low_memory)
    try:
        with torch.no_grad():
            cand_logits = cand.model(ids.to(cand.device)).logits[0, -1].float().cpu()
        cand_gen = cand.generate(input_ids=ids, max_new_tokens=16, temperature=0.0)
    finally:
        cand.close()
    cosine = float(F.cosine_similarity(ref_logits, cand_logits, dim=0))
    n = min(len(ref_gen.new_token_ids), len(cand_gen.new_token_ids))
    agreement = sum(a == b for a, b in zip(ref_gen.new_token_ids, cand_gen.new_token_ids)) / n if n else 0.0
    return {
        "cosine": cosine,
        "agreement": agreement,
        "reference_text": ref_gen.text,
        "text": cand_gen.text,
        "low_memory": low_memory,
    }


# The official Qwen repo splits Q4_K_M into
# qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf and a second shard.
# llama-cli can load the first shard, but only if both files are present.
# bartowski publishes one file, which is what we download.
_GGUF = {
    "14b": ("bartowski/Qwen2.5-14B-Instruct-GGUF", "Qwen2.5-14B-Instruct-Q4_K_M.gguf", "8.99 GB"),
    "32b": ("bartowski/Qwen2.5-32B-Instruct-GGUF", "Qwen2.5-32B-Instruct-Q4_K_M.gguf", "19.85 GB"),
    "0.5b": ("bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "about 0.4 GB"),
    "7b": ("bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "about 4.7 GB"),
    "moe": ("unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", "18.56 GB"),
}
GGUF_ENGINE = "flowllm-llamacpp"
MLX_ENGINE = "flowllm-mlx"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_OLLAMA = {
    "0.5b": ("qwen2.5:0.5b", "about 0.4 GB"),
    "7b": ("qwen2.5:7b", "about 4.7 GB"),
    "14b": ("qwen2.5:14b", "about 9 GB"),
    "32b": ("qwen2.5:32b", "about 20 GB"),
    "moe": ("qwen3:30b-a3b-instruct-2507-q4_K_M", "about 19 GB"),
}


def external_tools() -> dict[str, str | None]:
    return {
        "ollama": shutil.which("ollama"),
        "llama": shutil.which("llama-cli") or shutil.which("llama-completion"),
    }


def _compare(job: Job) -> dict:
    """Time Ollama or llama.cpp. Pull a matching model when it is missing."""
    if job.external == "ollama":
        binary = shutil.which("ollama")
        if not binary:
            return {"status": "skipped", "reason": "ollama is not on PATH"}
        unsafe = _ollama_unsafe(job)
        if unsafe:
            return {"status": "skipped", "reason": unsafe, "short": "not run: swaps on a Mac with this RAM"}
        tag, size = _OLLAMA[_kind(job)]
        if job.pull:
            tag = job.pull
        listed = _capture([binary, "list"], timeout=30) or ""
        if tag in listed:
            return _run_ollama(binary, tag, job.tokens, _ollama_options(job), **_ollama_prompt(job))
        if _kind(job) in BIG_MODELS:
            return _ollama_from_gguf(binary, job)
        return _pull_and_run_ollama(binary, tag, size, job.tokens)
    binary = shutil.which("llama-cli") or shutil.which("llama-completion")
    if not binary:
        return {"status": "skipped", "reason": "llama-cli is not on PATH"}
    model, reason = gguf_for(job)
    if not model:
        return {"status": "failed", "reason": reason}
    started = time.perf_counter()
    # llama-cli opens an interactive chat on current builds and never prints
    # the timing lines. llama-completion is the one-shot tool that does.
    # -no-cnv keeps it from waiting for chat input. The answer is on stdout
    # and the load log plus timings on stderr, so they are read apart.
    oneshot = shutil.which("llama-completion") or binary
    moe = _kind(job) == "moe"
    command = [
        oneshot, "-m", model, "-p", MOE_CHAT if moe else PROMPT, "-n", str(job.tokens),
        "--no-display-prompt", "--temp", "0", "-no-cnv",
    ] + (["-ngl", "0", "--no-repack"] if _cpu_only(job) else [])
    timed = 1
    if moe:
        # All cores: on the M5, llama-bench gave 16.9 tok/s with 10 threads
        # and 10.4 with its default of 4. Its speed then depends on how much
        # of the file is in the page cache: 10.3, 10.4 and 15.2 tok/s in
        # three self-tests. One answer warms the cache, two are timed, and
        # the faster one counts, so llama.cpp is not shown slower than it is.
        command += ["-t", str(os.cpu_count() or 4)]
        _capture_split(command, timeout=2400)
        timed = 2
    best = None
    timings = []
    for _ in range(timed):
        started = time.perf_counter()
        answer, log = _capture_split(command, timeout=2400 if _cpu_only(job) else 600)
        elapsed = time.perf_counter() - started
        clean_log = _strip_ansi(log)
        rate, first = parse_llama_timings(clean_log)
        if moe:
            # Keep the lines, and drop a rate the run's own clock cannot
            # hold, so a misread line shows up instead of a wrong number.
            timings.append([line.split("perf_print:")[-1].strip() for line in clean_log.splitlines() if "time =" in line])
            if not plausible_llama_eval(clean_log, elapsed):
                rate = None
        if best is None or (rate or 0) > (best[2] or 0):
            best = (answer, elapsed, rate, first, llama_eval_tokens(clean_log))
    answer, elapsed, tok_s, ttft, eval_tokens = best
    text = answer.strip() or None
    clean = _strip_ansi(text or "")
    # llama-bench generates from random tokens. An MoE model's speed depends
    # on which experts the text needs, so that row keeps the chat timing.
    bench = None if moe else shutil.which("llama-bench")
    if bench:
        measured = _llama_bench(bench, model, job.tokens, cpu_only=_cpu_only(job))
        tok_s = measured[0] if measured[0] is not None else tok_s
        ttft = measured[1] if measured[1] is not None else ttft
    result = {
        "status": "ok" if text else "failed",
        "seconds": elapsed,
        "text": clean[:400],
        "model": model,
        "reason": None if text else "llama-cli produced no output",
        "bench": {
            "status": "ok" if text else "failed",
            "seconds": elapsed,
            "text": clean[:200],
            "tokens_per_second": tok_s,
            "ttft_seconds": ttft,
            # The eval line counts the tokens after the first.
            "words_per_second": words_per_second(tok_s, _answer_words(clean), (eval_tokens or 0) + 1),
        },
    }
    if timings:
        result["timings"] = timings
        if text and tok_s is None:
            result["note"] = "no timed answer had a timing line its own clock could hold; see timings"
    return result


def plausible_llama_eval(text: str, elapsed: float) -> bool:
    """Whether llama.cpp's eval line fits the run it came from.

    The line must count at least a few tokens, and its time cannot be
    longer than the whole run as measured from outside.
    """
    match = re.search(rf"(?<!prompt )eval time =\s+{_NUMBER}\s+ms\s*/\s*(\d+)\s+(?:runs|tokens)", text or "")
    if not match:
        return False
    milliseconds, runs = _number(match.group(1)), int(match.group(2))
    return runs >= 4 and 0 < milliseconds / 1000.0 <= elapsed


def _kind(job: Job) -> str:
    return {MOE: "moe", GIANT: "32b", HUGE: "14b", LARGE: "7b"}.get(job.model_id, "0.5b")


def _big_size(big: bool | str) -> str:
    return big if isinstance(big, str) and big in BIG_MODELS else "14b"


def _ollama_from_gguf(binary: str, job: Job) -> dict:
    """Time Ollama on the same big file, without a second download.

    ``ollama create`` copies the GGUF into Ollama's store under a temporary
    tag. The tag is removed afterwards, so the copy does not stay on disk.
    """
    model, reason = gguf_for(job)
    if not model:
        return {"status": "failed", "reason": reason}
    tag = f"flowllm-selftest-{_kind(job)}"
    # A run that was killed mid-way never reached its cleanup, and left a
    # 19.9 GB copy of the 32B in Ollama's store. Clear any leftover first.
    _capture([binary, "rm", tag], timeout=120)
    with tempfile.TemporaryDirectory() as scratch:
        modelfile = Path(scratch) / "Modelfile"
        modelfile.write_text(f"FROM {model}\n", encoding="utf-8")
        created = _capture([binary, "create", tag, "-f", str(modelfile)], timeout=1800)
    if created is None:
        return {"status": "failed", "reason": f"ollama create from {model} failed"}
    try:
        result = _run_ollama(binary, tag, job.tokens, _ollama_options(job), **_ollama_prompt(job))
    finally:
        _capture([binary, "rm", tag], timeout=120)
    result["model"] = model
    result["note"] = "Ollama ran the same GGUF through a temporary tag, removed afterwards."
    return result


def gguf_for(job: Job) -> tuple[str | None, str]:
    """The Q4_K_M GGUF both llama.cpp rows use, and why there is none.

    FLOWLLM_LLAMA_GGUF wins. Then a pulled Ollama model of the same size,
    which is a plain GGUF blob, so nothing is downloaded twice. Then the
    single-file bartowski download.
    """
    from .backends.gguf_files import resolve

    kind = _kind(job)
    override = os.environ.get("FLOWLLM_LLAMA_GGUF")
    if override and kind not in BIG_MODELS:
        return override, ""
    pulled = resolve(f"ollama:{_OLLAMA[kind][0]}")
    if pulled is not None:
        return str(pulled), ""
    repo, filename, size = _GGUF[kind]
    model = _download_gguf(repo, filename, size)
    if model:
        return model, ""
    return None, f"could not download {repo}/{filename} ({size})"


def _bench_gguf(job: Job, repeats: int, folder: Path, bench_fn) -> dict:
    model, reason = gguf_for(job)
    if not model:
        return {"status": "failed", "reason": reason}
    from .benchmark import _repeat

    monitor = PressureMonitor()
    monitor.start()
    try:
        if bench_fn is not None:
            bench = bench_fn(job, model, repeats, folder)
        else:
            payload = {"backend": "llamacpp", "model": model}
            if job.draft:
                payload["draft"] = _draft_for(model)
            bench = _repeat(job.name, sys.executable, payload, PROMPT, job.tokens, "auto", repeats, folder, None)
    finally:
        pressure = monitor.stop()
    if bench.get("status") not in (None, "ok"):
        raise RuntimeError(bench.get("error") or bench.get("status"))
    return {"status": "ok", "bench": bench, "pressure": pressure, "path": model}


def _bench_mlx(job: Job, repeats: int, runner=None) -> dict:
    """flowllm's MLX engine on the MoE model, with the settings `flowllm tune` kept.

    It runs in its own process, watched for memory pressure, and answers
    the same chat prompt ``repeats`` times after a warm-up, greedy.
    """
    from .backends import mlx_tune
    from .backends.mlx_stream import available_memory, repo_name, scan_mlx

    path = next((found for found in scan_mlx() if repo_name(found) == MOE_MLX), None)
    if path is None:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(MOE_MLX))
    tuned = mlx_tune.load_tuned(path)
    knobs = mlx_tune.Knobs(**tuned["knobs"]) if tuned else mlx_tune.defaults_for(path)
    trial = (runner or mlx_tune.run_trial)(
        path, knobs, (PROMPT,) * max(1, repeats), job.tokens, available_bytes=available_memory(True)
    )
    pressure = {"worst_level": trial.worst_pressure, "swap_growth_bytes": trial.swap_growth_bytes}
    note = f"{'tuned' if tuned else 'defaults'}: {knobs.label()}"
    if trial.detail.get("slots"):
        note += f", experts {trial.detail['slots']}"
    if trial.killed or trial.error:
        return {"status": "failed", "reason": trial.killed or trial.error, "pressure": pressure, "note": note}
    return {
        "status": "ok",
        "path": str(path),
        "pressure": pressure,
        "note": note,
        "bench": {
            "status": "ok",
            "tokens_per_second": trial.tokens_per_second,
            "ttft_seconds": trial.ttft_seconds,
            "words_per_second": words_per_second(trial.tokens_per_second, trial.detail.get("words"), trial.detail.get("tokens")),
            "text": trial.text[:200],
        },
    }


def _draft_for(model: str) -> str:
    """A small model with the same tokenizer: one on disk, else the 531 MB Qwen2.5-0.5B Q8_0."""
    from .backends.draft import DRAFT_SOURCE, find_draft

    found = find_draft(model)
    if found is not None:
        return str(found)
    repo, filename = DRAFT_SOURCE
    downloaded = _download_gguf(repo, filename, "531 MB")
    if not downloaded:
        raise RuntimeError(f"no draft model on disk and {repo}/{filename} could not be downloaded")
    return downloaded


def _pull_and_run_ollama(binary: str, tag: str, size: str, tokens: int) -> dict:
    pulled = _capture([binary, "pull", tag], timeout=1800)
    if pulled is None:
        return {"status": "failed", "reason": f"ollama pull {tag} failed ({size})"}
    return _run_ollama(binary, tag, tokens)


def _cpu_only(job: Job) -> bool:
    """32B is larger than RAM. The tools' all-GPU default ran a 16 GB Mac out
    of memory (2026-11-10) and grew swap by 3.2 GB until the guard stopped it
    (2026-11-11), so they run on the CPU from the mapped file, without the
    repacked copy: llama.cpp's fastest setting that finished, 0.0529 tok/s.
    The MoE GGUF (18.56 GB) is also above the Metal limit; on the CPU with
    the repacked copy, swap grew by 3 GB in 30 s."""
    return _kind(job) in ("32b", "moe")


def _ollama_options(job: Job) -> dict:
    options = {"num_gpu": 0} if _cpu_only(job) else {}
    if _kind(job) == "moe":
        options.update(temperature=0, num_thread=os.cpu_count() or 4)
    return options


# Ollama loads the MoE GGUF in its own server process, where a memory watch
# cannot stop it in time. On the 16 GB M5 (2026-11-11), num_gpu 0, swap
# grew by 3.2, 3.3 and 4.2 GB within seconds of the load in three runs. The
# row runs only where the file fits in RAM with this much to spare.
OLLAMA_MOE_HEADROOM = 1.5


def _ollama_unsafe(job: Job, total_ram: int | None = None) -> str | None:
    """Why the Ollama row must not run on this machine, or None."""
    if _kind(job) != "moe":
        return None
    import psutil

    total = total_ram if total_ram is not None else psutil.virtual_memory().total
    needed = 18.56e9 * OLLAMA_MOE_HEADROOM
    if total >= needed:
        return None
    return (
        f"not run: Ollama loads the 18.56 GB file in its server, where it cannot be stopped in time; "
        f"on a 16 GB Mac swap grew by 3.2 to 4.2 GB within seconds (needs {needed / 1e9:.0f} GB RAM)"
    )


def _ollama_prompt(job: Job) -> dict:
    """What Ollama is asked. The MoE row sends the chat prompt as is, after a warm-up."""
    if _kind(job) == "moe":
        return {"prompt": MOE_CHAT, "raw": True, "warm": True}
    return {}


def _run_ollama(
    binary: str,
    tag: str,
    tokens: int,
    options: dict | None = None,
    *,
    prompt: str = PROMPT,
    raw: bool = False,
    warm: bool = False,
) -> dict:
    # `ollama run` prints ANSI cursor codes, so tok/s never survived the scrape.
    # /api/generate with stream=false returns eval_count and the two durations.
    _capture([binary, "list"], timeout=60)
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith("http"):
        host = "http://" + host
    fields = {"model": tag, "prompt": prompt, "stream": False, "options": {"num_predict": int(tokens), **(options or {})}}
    if raw:
        fields["raw"] = True
    request = urllib.request.Request(
        host.rstrip("/") + "/api/generate",
        data=json.dumps(fields).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    _OLLAMA_LOADED.add(tag)
    try:
        # A warm-up answer loads the model and fills the page cache, so the
        # timed one is not a cold start; flowllm's rows warm up too.
        for _ in range(2 if warm else 1):
            started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=2400 if options else 600) as response:
                payload = json.loads(response.read().decode())
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        return {"status": "failed", "reason": f"ollama /api/generate failed ({exc})", "tag": tag}
    finally:
        _OLLAMA_LOADED.discard(tag)
    elapsed = time.perf_counter() - started
    tok_s, ttft = ollama_metrics(payload)
    text = _strip_ansi(str(payload.get("response") or ""))
    return {
        "status": "ok",
        "tag": tag,
        "seconds": elapsed,
        "text": text[:400],
        "bench": {
            "status": "ok",
            "seconds": elapsed,
            "text": text[:200],
            "tokens_per_second": tok_s,
            "ttft_seconds": ttft,
            "words_per_second": words_per_second(tok_s, len(text.split()), payload.get("eval_count")),
        },
    }


def ollama_metrics(payload: dict) -> tuple[float | None, float | None]:
    """tok/s and TTFT from an Ollama `/api/generate` JSON body.

    ``eval_duration`` and ``prompt_eval_duration`` are nanoseconds.
    """
    count = payload.get("eval_count")
    duration = payload.get("eval_duration")
    prompt = payload.get("prompt_eval_duration")
    tok_s = None
    ttft = None
    if isinstance(count, (int, float)) and isinstance(duration, (int, float)) and duration > 0:
        tok_s = float(count) / (float(duration) / 1e9)
    if isinstance(prompt, (int, float)) and prompt > 0:
        ttft = float(prompt) / 1e9
    return tok_s, ttft


def parse_llama_timings(text: str) -> tuple[float | None, float | None]:
    """tok/s from the eval line, TTFT from prompt eval time.

    Prompt eval is printed first and also contains "tokens per second" on
    newer llama.cpp builds, so the generation line has to be matched on its own.
    """
    tok_s = None
    ttft = None
    match = re.search(rf"(?<!prompt )eval time =[^\n]*?{_NUMBER}\s+tokens per second", text or "")
    if match:
        tok_s = _number(match.group(1))
    prompt = re.search(rf"prompt eval time =\s+{_NUMBER}\s+ms", text or "")
    if prompt:
        ttft = _number(prompt.group(1)) / 1000.0
    return tok_s, ttft


# llama.cpp's printf follows the locale, so a terminal set to German writes
# "16,95 tokens per second". Read as "[\d.]+" that is 95; one self-test
# reported llama.cpp at 56 tok/s with no prompt time, most likely the same
# way. Rows now run llama.cpp with LC_ALL=C, and this reads both.
_NUMBER = r"(?<![\d.,])(\d+(?:[.,]\d+)?)"


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def llama_eval_tokens(text: str) -> int | None:
    """How many tokens llama.cpp's eval line counted."""
    match = re.search(rf"(?<!prompt )eval time =\s+{_NUMBER}\s+ms\s*/\s*(\d+)\s+(?:runs|tokens)", text or "")
    return int(match.group(2)) if match else None


def words_per_second(tokens_per_second: float | None, words: int | None, tokens: int | None) -> float | None:
    """Words of the answer per second: tok/s times the answer's words per token.

    A token is often part of a word, so this is what a reader sees appear.
    """
    if not tokens_per_second or not words or not tokens:
        return None
    return round(tokens_per_second * words / tokens, 2)


def _answer_words(text: str) -> int:
    return len(text.replace("[end of text]", " ").split())


def _llama_bench(binary: str, model: str, tokens: int, cpu_only: bool = False) -> tuple[float | None, float | None]:
    prompt_tokens = 16
    extra = ["-ngl", "0", "--repack", "0"] if cpu_only else []
    raw = _capture(
        [binary, "-m", model, "-p", str(prompt_tokens), "-n", str(tokens), "-r", "3", "-o", "json", *extra],
        timeout=3600 if cpu_only else 900,
    )
    return parse_llama_bench(raw or "", prompt_tokens)


def parse_llama_bench(text: str, prompt_tokens: int) -> tuple[float | None, float | None]:
    """tok/s from the generation row, TTFT as prompt tokens / prompt tok/s.

    llama-bench prints one JSON row per test: ``n_prompt > 0`` is prompt
    processing, ``n_gen > 0`` is generation. ``avg_ts`` is tokens per second.
    """
    start = (text or "").find("[")
    if start < 0:
        return None, None
    try:
        rows = json.loads(text[start:])
    except json.JSONDecodeError:
        return None, None
    tok_s = None
    ttft = None
    for row in rows if isinstance(rows, list) else []:
        rate = row.get("avg_ts")
        if not isinstance(rate, (int, float)) or rate <= 0:
            continue
        if row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            tok_s = float(rate)
        elif row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            ttft = float(row.get("n_prompt") or prompt_tokens) / float(rate)
    return tok_s, ttft


def _strip_ansi(text: str) -> str:
    return _ANSI.sub("", text or "")


def _download_gguf(repo: str, filename: str, size: str) -> str | None:
    try:
        from huggingface_hub import hf_hub_download

        from .download import download_progress
    except Exception:
        return None
    try:
        with download_progress(_LOG.get("out"), on_progress=_LOG.get("download")):
            return hf_hub_download(repo, filename)
    except Exception:
        return None


def _mps() -> dict:
    from .mps_gemv import check

    return check()


def _chart(folder: Path, report: dict):
    rows = []
    for step in report.get("steps") or []:
        bench = step.get("bench")
        if isinstance(bench, dict) and bench.get("status") == "ok" and bench.get("tokens_per_second") is not None:
            row = dict(bench)
            row["name"] = step["name"].replace("bench ", "")
            rows.append(row)
    if len(rows) < 1:
        return None
    try:
        from .benchmark import _plot
    except Exception:
        return None
    hardware = ""
    env = report.get("environment") or {}
    hardware = " · ".join(
        str(part)
        for part in (env.get("chip") or env.get("processor"), format_bytes(env.get("ram_total_bytes")), env.get("backend"))
        if part
    )
    payload = {"model": "flowllm selftest", "max_new_tokens": report.get("tokens") or 16, "hardware": hardware, "runs": rows}
    try:
        return _plot(payload, folder / "benchmark.png")
    except Exception as exc:
        (folder / "chart_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return None


def _zip(folder: Path, archive: Path) -> Path | None:
    try:
        if archive.exists():
            archive.unlink()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for path in folder.rglob("*"):
                if path.is_file():
                    handle.write(path, arcname=str(Path(folder.name) / path.relative_to(folder)))
        return archive
    except Exception as exc:
        (folder / "zip_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return None


def _save(folder: Path, report: dict, steps: list[dict]) -> None:
    payload = dict(report)
    payload["steps"] = steps
    (folder / "results.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _guard(name: str, fn, log, log_path: Path | None = None, out=None) -> dict:
    import traceback

    log(f"[{ACCENT}]{name}[/]")
    try:
        result = fn() or {}
        if not isinstance(result, dict):
            result = {"value": str(result)}
        result.setdefault("name", name)
        result.setdefault("status", "ok")
        if result.get("status") == "failed":
            _show_failure(out or _LOG.get("out"), log, log_path or _LOG.get("path"), name, result.get("reason") or result.get("error") or "failed", None)
        return result
    except Exception as exc:
        _show_failure(out or _LOG.get("out"), log, log_path or _LOG.get("path"), name, f"{type(exc).__name__}: {exc}", traceback.format_exc())
        return {"name": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _show_failure(out, log, log_path, name, short, tb) -> None:
    from rich.panel import Panel

    if tb and log_path is not None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n{name}\n{tb}\n")
    if out is not None:
        out.print(Panel(str(short), title=name, border_style="red"))
    else:
        log(f"[{WARN}]{short}[/]")


def _print_table(out, steps: list[dict]) -> None:
    from rich.table import Table

    from .ui import MUTED

    table = Table(title="selftest", header_style=f"bold {ACCENT}", border_style=ACCENT)
    table.add_column("step")
    table.add_column("status")
    table.add_column("tok/s", justify="right")
    table.add_column("ttft", justify="right")
    table.add_column("peak", justify="right")
    table.add_column("note", style=MUTED)
    for step in steps:
        bench = step.get("bench") if isinstance(step.get("bench"), dict) else {}
        rate = bench.get("tokens_per_second")
        ttft = bench.get("ttft_seconds")
        rss = bench.get("peak_rss_bytes")
        note = ""
        if step.get("cosine") is not None:
            note = f"cos {step['cosine']:.3f}  agree {step.get('agreement')}"
        elif step.get("reason"):
            note = str(step["reason"])[:60]
        elif step.get("error"):
            note = str(step["error"])[:60]
        elif step.get("note") and step.get("bench"):
            note = str(step["note"])[:80]
        elif isinstance(bench.get("pinned"), dict):
            place = bench["pinned"]
            note = f"vram {place.get('vram', 0)}  ram {place.get('ram', 0)}  disk {place.get('disk', 0)}"
            if isinstance(bench.get("pin_budget_bytes"), int) and isinstance(bench.get("weight_bytes"), int):
                note += f"  budget {format_bytes(bench['pin_budget_bytes'])}  weights {format_bytes(bench['weight_bytes'])}"
        per = bench.get("profile_per_token") or {}
        if per:
            shown = []
            for key in ("read", "copy", "dequant", "matmul"):
                try:
                    shown.append(f"{key} {float(per[key]):.3f}s")
                except (TypeError, ValueError, KeyError):
                    continue
            if shown:
                note = (note + "  " if note else "") + " ".join(shown)
        table.add_row(
            str(step.get("name")),
            str(step.get("status")),
            f"{rate:.2f}" if isinstance(rate, float) else "—",
            f"{ttft:.3f}" if isinstance(ttft, float) else "—",
            format_bytes(rss) if isinstance(rss, (int, float)) else "—",
            note,
        )
    out.print(table)


_ENGINES = (("flowllm", "moe-mlx"), ("llama.cpp", "llama.cpp-"), ("Ollama", "ollama-"))


def versus_rows(steps: list[dict]) -> list[dict]:
    """One row per engine, flowllm first, for the big comparison at the end."""
    rows = []
    reference = None
    for engine, marker in _ENGINES:
        step = next((s for s in steps if marker in str(s.get("name"))), None)
        if step is None:
            continue
        bench = step.get("bench") if isinstance(step.get("bench"), dict) else {}
        rate = bench.get("tokens_per_second")
        row = {
            "engine": engine,
            "tokens_per_second": rate,
            "words_per_second": bench.get("words_per_second"),
            "ttft_seconds": bench.get("ttft_seconds"),
            "note": "" if rate else str(step.get("short") or step.get("reason") or step.get("note") or step.get("status") or "")[:70],
        }
        if engine == "flowllm":
            reference = rate
        elif reference and rate:
            row["flowllm_faster"] = round(reference / rate, 2)
        rows.append(row)
    return rows


def _print_versus(out, steps: list[dict]) -> None:
    from rich.table import Table

    rows = versus_rows(steps)
    if len(rows) < 2:
        return
    table = Table(title="flowllm against llama.cpp and Ollama", header_style=f"bold {ACCENT}", border_style=ACCENT)
    table.add_column("engine")
    table.add_column("words/s", justify="right")
    table.add_column("tokens/s", justify="right")
    table.add_column("first token", justify="right")
    table.add_column("flowllm is", justify="right")
    for row in rows:
        words = row["words_per_second"]
        rate = row["tokens_per_second"]
        ttft = row["ttft_seconds"]
        table.add_row(
            f"[bold]{row['engine']}[/]" if row["engine"] == "flowllm" else row["engine"],
            f"{words:.1f}" if isinstance(words, (int, float)) else "—",
            f"{rate:.1f}" if isinstance(rate, (int, float)) else "—",
            f"{ttft:.2f} s" if isinstance(ttft, (int, float)) else "—",
            f"{row['flowllm_faster']:.1f}× faster" if row.get("flowllm_faster") else (row["note"] if row["engine"] != "flowllm" else ""),
        )
    out.print(table)
    out.print("[dim]words/s: the words of each answer, at its token rate. A token is often part of a word.[/dim]")


def _job_named(jobs: list[Job], name: str) -> Job:
    for job in jobs:
        if job.name == name:
            return job
    raise KeyError(name)


def _capture(cmd: list[str], timeout: float = 3) -> str | None:
    try:
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
    return text or None


def _capture_split(cmd: list[str], timeout: float = 3) -> tuple[str, str]:
    """stdout and stderr apart. Stdin is closed so nothing waits for a reply.

    The child runs with the C locale, so numbers in its log use a decimal
    point, and it is registered while it runs, so ``MemoryWatch`` can stop it.
    """
    try:
        child = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
            env={**os.environ, "LC_ALL": "C"},
        )
    except OSError:
        return "", ""
    _RUNNING.add(child)
    try:
        out, err = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop_child(child)
        child.communicate()
        return "", ""
    finally:
        _RUNNING.discard(child)
    return out or "", err or ""


def _stop_child(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


# Children of compare rows, and Ollama models they loaded, that a memory
# breach has to stop.
_RUNNING: set = set()
_OLLAMA_LOADED: set = set()
# A compare row is stopped when swap grows by this much or pressure turns
# critical. Ollama on the CPU with the 18.56 GB MoE GGUF grew swap by 3.3 GB.
WATCH_SWAP_BYTES = int(1.5 * 1024**3)


class MemoryWatch:
    """Stops what a compare row started before macOS runs out of memory."""

    def __init__(self, swap_limit: int = WATCH_SWAP_BYTES, interval: float = 0.5, read=None, stop=None):
        self.swap_limit = swap_limit
        self.interval = interval
        self._read = read or _swap_and_pressure
        self._stop_all = stop or _stop_compare_children
        self.breach: str | None = None
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self._start_swap, _ = self._read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 2)
        return False

    def _loop(self) -> None:
        while not self._done.wait(self.interval):
            swap, level = self._read()
            grown = max(0, swap - self._start_swap)
            if grown > self.swap_limit or level >= 4:
                self.breach = f"swap +{grown / 2**30:.1f} GB, memory pressure {level}"
                self._stop_all()
                return


def _swap_and_pressure() -> tuple[int, int]:
    import psutil

    try:
        level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2))
    except (OSError, ValueError, subprocess.SubprocessError):
        level = 1
    return int(psutil.swap_memory().used), level


def _stop_compare_children() -> None:
    for child in list(_RUNNING):
        _stop_child(child)
    binary = shutil.which("ollama")
    for tag in list(_OLLAMA_LOADED):
        if binary:
            _capture([binary, "stop", tag], timeout=60)


def _watched(fn, watch: MemoryWatch | None = None) -> dict:
    """Run a compare row under a ``MemoryWatch``; a breach becomes the row's result."""
    with (watch or MemoryWatch()) as guard:
        result = fn()
    if guard.breach:
        return {"status": "stopped", "reason": f"stopped to protect the Mac: {guard.breach}"}
    return result


def _parse_swap_used(text: str | None) -> int | None:
    if not text:
        return None
    # vm.swapusage: total = 1024.00M  used = 12.50M  free = 1011.50M
    marker = "used ="
    if marker not in text:
        return None
    token = text.split(marker, 1)[1].strip().split()[0]
    return _size_token(token)


def _size_token(token: str) -> int | None:
    number = ""
    unit = ""
    for char in token:
        if char.isdigit() or char == ".":
            number += char
        else:
            unit += char
    if not number:
        return None
    value = float(number)
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}.get(unit[:1].upper(), 1)
    return int(value * scale)


def _meminfo() -> dict[str, int]:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {}
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        if len(parts) > 1 and parts[1].lower() == "kb":
            value *= 1024
        found[key] = value
    return found


def _num(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)
