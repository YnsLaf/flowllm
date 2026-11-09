"""Reproducible comparison of flowllm, transformers, and AirLLM.

Each backend runs in its own process so peak RSS is that process alone.
Numbers written here are whatever that process measured. Nothing is filled in
when a backend cannot run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .hardware import detect
from .manifest import Manifest, is_prepared

PROMPT = "Explain what a transformer layer does in two short sentences."


def run_benchmark(
    model_id: str,
    tokens: int,
    out_dir: Path,
    prepared: str | None = None,
    dtype: str = "float16",
    skip_airllm: bool = False,
    airllm_python: str | None = None,
    stream_ram_bytes: int | None = None,
    console=None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hardware = detect()
    source, prepared_dir = _ensure_prepared(model_id, prepared, dtype, console)
    manifest = Manifest.load(prepared_dir)
    weight_bytes = sum(shard.numel for shard in manifest.shards) * (2 if "16" in dtype else 4)
    if stream_ram_bytes is None:
        # Enough for the embedding and a handful of layers, not the whole model.
        stream_ram_bytes = max(int(weight_bytes * 0.45), 64 * 1024 * 1024)

    jobs = [
        ("transformers", sys.executable, {"backend": "transformers", "model": str(source)}),
        ("flowllm", sys.executable, {"backend": "flowllm", "model": str(prepared_dir)}),
        (
            "flowllm-stream",
            sys.executable,
            {
                "backend": "flowllm",
                "model": str(prepared_dir),
                "max_ram": str(stream_ram_bytes),
            },
        ),
    ]
    if not skip_airllm:
        python = airllm_python or sys.executable
        jobs.append(("airllm", python, {"backend": "airllm", "model": str(source)}))

    runs = []
    for name, python, payload in jobs:
        if console is not None:
            console.print(f"[dim]running {name}[/dim]")
        runs.append(
            _run_worker(
                name,
                python,
                model=payload["model"],
                backend=payload["backend"],
                prompt=PROMPT,
                tokens=tokens,
                dtype=dtype,
                max_ram=payload.get("max_ram"),
                out_dir=out_dir,
            )
        )

    hardware_line = hardware.describe()
    versions = _versions()
    payload = {
        "model": model_id,
        "source": str(source),
        "prepared": str(prepared_dir),
        "prompt": PROMPT,
        "max_new_tokens": tokens,
        "decoding": "greedy",
        "dtype": dtype,
        "warmup_new_tokens": 1,
        "stream_ram_bytes": stream_ram_bytes,
        "hardware": hardware_line,
        "processor": hardware.processor,
        "ram_total_bytes": hardware.ram_total,
        "backend": hardware.backend,
        "versions": versions,
        "runs": runs,
    }
    json_path = out_dir / "benchmark_qwen25_0.5b.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    chart = _plot(payload, out_dir / "benchmark_qwen25_0.5b.png")
    payload["json"] = str(json_path)
    payload["chart"] = str(chart) if chart else None
    return payload


def _ensure_prepared(model_id: str, prepared: str | None, dtype: str, console):
    from .hardware import parse_dtype
    from .prepare import prepare

    if prepared:
        prepared_path = Path(prepared)
        if not is_prepared(prepared_path):
            raise FileNotFoundError(prepared_path)
        source = _hf_source(prepared_path, model_id)
        return source, prepared_path

    source = _materialize_source(model_id)
    dest = Path(model_id) if Path(model_id).is_dir() else Path(".cache") / "flowllm-bench" / _slug(model_id)
    # Keep the prepared tree next to the checkout when model_id is a repo id,
    # so the benchmark can be re-run without guessing the HF cache layout.
    if not Path(model_id).is_dir():
        dest = Path(".cache") / "flowllm-bench" / _slug(model_id)
    else:
        dest = Path(".cache") / "flowllm-bench" / Path(model_id).name
    if not is_prepared(dest):
        if console is not None:
            console.print(f"[dim]preparing {source} -> {dest}[/dim]")
        dest.parent.mkdir(parents=True, exist_ok=True)
        prepare(str(source), dest, storage_dtype=parse_dtype(dtype))
    return source, dest


def _materialize_source(model_id: str) -> Path:
    path = Path(model_id)
    if path.is_dir() and (path / "config.json").is_file():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id))


def _hf_source(prepared_dir: Path, model_id: str) -> Path:
    if Path(model_id).is_dir():
        return Path(model_id)
    return _materialize_source(model_id)


def _run_worker(name, python, model, backend, prompt, tokens, dtype, max_ram, out_dir: Path) -> dict:
    out_path = out_dir / f".{name}.json"
    if out_path.exists():
        out_path.unlink()
    cmd = [
        python,
        "-m",
        "flowllm.bench_worker",
        "--backend",
        backend,
        "--model",
        model,
        "--prompt",
        prompt,
        "--tokens",
        str(tokens),
        "--dtype",
        dtype,
        "--out",
        str(out_path),
    ]
    if max_ram is not None:
        cmd.extend(["--max-ram", str(max_ram)])
    env = os.environ.copy()
    env["FLOWLLM_NO_BANNER"] = "1"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
            env=env,
            cwd=str(Path.cwd()),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "status": "timeout",
            "error": f"timed out after 1800s\n{(exc.stderr or '')[-1500:]}",
        }
    if out_path.is_file():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["name"] = name
        out_path.unlink()
        return data
    tail = (proc.stderr or proc.stdout or "")[-2000:]
    return {
        "name": name,
        "status": "failed",
        "returncode": proc.returncode,
        "error": tail.strip() or f"worker exited {proc.returncode} without a result",
    }


def _plot(payload: dict, path: Path):
    rows = [row for row in payload["runs"] if row.get("status") == "ok"]
    if not rows:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["name"] for row in rows]
    colors = {
        "transformers": "#5C6B73",
        "flowllm": "#0E7C7B",
        "flowllm-stream": "#1A936F",
        "airllm": "#C44536",
    }
    bar_colors = [colors.get(label, "#44515A") for label in labels]
    metrics = (
        ("tokens_per_second", "decode tokens / s", False),
        ("ttft_seconds", "time to first token (s)", False),
        ("peak_rss_bytes", "peak RSS (GB)", True),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    for axis, (key, title, scale) in zip(axes, metrics):
        values = [row[key] / (1024**3) if scale else row[key] for row in rows]
        bars = axis.bar(labels, values, color=bar_colors, width=0.72)
        axis.set_title(title, fontsize=10, color="#1d2a30")
        axis.tick_params(axis="x", labelrotation=15, labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1d2a30",
            )
        ymax = max(values) if values else 1
        axis.set_ylim(0, ymax * 1.18 if ymax else 1)
    fig.suptitle(
        f"{payload['model']}   ·   greedy   ·   {payload['max_new_tokens']} new tokens",
        fontsize=11,
        color="#102126",
    )
    fig.text(0.01, 0.01, payload["hardware"], fontsize=7.5, color="#5C6B73")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _versions() -> dict:
    import torch
    import transformers

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    try:
        from importlib.metadata import version as pkg_version

        versions["airllm"] = pkg_version("airllm")
    except Exception:
        versions["airllm"] = None
    return versions


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"
