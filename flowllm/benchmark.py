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
    repeats: int = 3,
    long_tokens: int = 256,
    console=None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hardware = detect()
    source, prepared_fp16 = _ensure_prepared(model_id, prepared, dtype, console)
    prepared_int4 = _ensure_quantized(source, prepared_fp16, "int4", console)
    _ensure_predictor(prepared_int4, console)

    jobs = [
        ("transformers", sys.executable, {"backend": "transformers", "model": str(source)}),
        ("flowllm-fp16", sys.executable, {"backend": "flowllm", "model": str(prepared_fp16)}),
        (
            "flowllm-int4",
            sys.executable,
            {"backend": "flowllm", "model": str(prepared_int4), "kv_bits": "16"},
        ),
        (
            "flowllm-int4-low",
            sys.executable,
            {"backend": "flowllm", "model": str(prepared_int4), "low_memory": True, "kv_bits": "8"},
        ),
        (
            "flowllm-int4-predict",
            sys.executable,
            {
                "backend": "flowllm",
                "model": str(prepared_int4),
                "low_memory": True,
                "kv_bits": "8",
                "predictor": True,
                "auto_predictor": True,
                "budget": "0.5",
            },
        ),
    ]
    if not skip_airllm:
        jobs.append(("airllm", airllm_python or sys.executable, {"backend": "airllm", "model": str(source)}))

    runs = []
    for name, python, payload in jobs:
        runs.append(
            _repeat(
                name, python, payload, PROMPT, tokens, dtype, repeats, out_dir, console,
            )
        )

    sweep = []
    for layers in (0, 1, 2, 4, 8, None):
        label = "int4-all" if layers is None else f"int4-layers-{layers}"
        payload = {
            "backend": "flowllm",
            "model": str(prepared_int4),
            "kv_bits": "8",
        }
        if layers is not None:
            payload["max_layers"] = str(layers)
            if layers == 0:
                payload["low_memory"] = True
        sweep.append(
            _repeat(label, sys.executable, payload, PROMPT, tokens, dtype, repeats, out_dir, console)
        )

    long_prompt = _long_prompt(long_tokens)
    long_runs = []
    for name, python, payload in (
        ("transformers", sys.executable, {"backend": "transformers", "model": str(source)}),
        (
            "flowllm-int4-low",
            sys.executable,
            {"backend": "flowllm", "model": str(prepared_int4), "low_memory": True, "kv_bits": "8"},
        ),
    ):
        long_runs.append(
            _repeat(name, python, payload, long_prompt, 1, dtype, repeats, out_dir, console, tag="long")
        )
    if not skip_airllm:
        long_runs.append(
            _repeat(
                "airllm",
                airllm_python or sys.executable,
                {"backend": "airllm", "model": str(source)},
                long_prompt,
                1,
                dtype,
                min(repeats, 2),
                out_dir,
                console,
                tag="long",
            )
        )

    quality = _quality(prepared_fp16, prepared_int4, PROMPT, console)

    hardware_line = hardware.describe()
    versions = _versions()
    payload = {
        "model": model_id,
        "source": str(source),
        "prepared_fp16": str(prepared_fp16),
        "prepared_int4": str(prepared_int4),
        "prompt": PROMPT,
        "max_new_tokens": tokens,
        "long_prompt_tokens": long_tokens,
        "repeats": repeats,
        "decoding": "greedy",
        "dtype": dtype,
        "warmup_new_tokens": 1,
        "hardware": hardware_line,
        "processor": hardware.processor,
        "ram_total_bytes": hardware.ram_total,
        "backend": hardware.backend,
        "versions": versions,
        "runs": runs,
        "sweep": sweep,
        "long_prompt": long_runs,
        "quality": quality,
        "notes": [
            "Each headline number is the mean of the successful repeats; std is the sample standard deviation.",
            "Quantized CPU runs keep weights packed. Decode is an int4/int8 GEMV, including layers that stay resident, so a pinned int4 model does not expand to float16. Prefill longer than 48 tokens dequantizes once per call and uses a GEMM. KV cache is int8 in the low-memory runs.",
            "flowllm-int4-predict probes one sparse token against dense. If the probe is not faster, the predictor is turned off for the measured tokens and predictor_disabled is true.",
            "transformers and flowllm-fp16 use float16. AirLLM 4.0.0 from_pretrained takes device and prefetching, not dtype, so it keeps the checkpoint default (bfloat16 for this Qwen).",
            "Page cache is warm after the warmup token. A single run can still move; that is what the spread is for.",
        ],
    }
    if "0.5B" in model_id:
        slug = "qwen25_0.5b"
    elif "1.5B" in model_id:
        slug = "qwen25_1.5b"
    else:
        slug = _slug(model_id.split("/")[-1]).lower()
    json_path = out_dir / f"benchmark_{slug}.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    chart = _plot(payload, out_dir / f"benchmark_{slug}.png")
    sweep_chart = _plot_sweep(sweep, payload["hardware"], out_dir / f"benchmark_{slug}_sweep.png")
    long_chart = _plot( {"model": model_id, "max_new_tokens": 1, "hardware": hardware_line, "runs": long_runs}, out_dir / f"benchmark_{slug}_long.png")
    _publish_charts(chart, sweep_chart, long_chart)
    payload["json"] = str(json_path)
    payload["chart"] = str(chart) if chart else None
    payload["sweep_chart"] = str(sweep_chart) if sweep_chart else None
    payload["long_chart"] = str(long_chart) if long_chart else None
    return payload


def _repeat(name, python, payload, prompt, tokens, dtype, repeats, out_dir, console, tag=""):
    samples = []
    for index in range(max(1, repeats)):
        if console is not None:
            console.print(f"[dim]{name}  {index + 1}/{repeats}[/dim]")
        samples.append(
            _run_worker(
                f"{tag}{name}-{index}",
                python,
                payload,
                prompt=prompt,
                tokens=tokens,
                dtype=dtype,
                out_dir=out_dir,
            )
        )
    return _aggregate(name, samples)


def _aggregate(name: str, samples: list[dict]) -> dict:
    ok = [sample for sample in samples if sample.get("status") == "ok"]
    if not ok:
        failed = samples[-1] if samples else {"error": "no runs"}
        return {"name": name, "status": failed.get("status", "failed"), "error": failed.get("error"), "n": 0}
    summary = {"name": name, "status": "ok", "n": len(ok)}
    for key in ("tokens_per_second", "ttft_seconds", "peak_rss_bytes", "seconds"):
        values = [float(sample[key]) for sample in ok if sample.get(key) is not None]
        if not values:
            continue
        summary[key] = sum(values) / len(values)
        summary[key + "_std"] = _stdev(values)
    summary["text"] = ok[-1].get("text")
    summary["new_token_ids"] = ok[-1].get("new_token_ids")
    summary["dtype"] = ok[-1].get("dtype")
    summary["quant"] = ok[-1].get("quant")
    summary["kv_bits"] = ok[-1].get("kv_bits")
    summary["pinned"] = ok[-1].get("pinned")
    summary["neuron_fraction"] = ok[-1].get("neuron_fraction")
    summary["disk_loads"] = ok[-1].get("disk_loads")
    summary["predictor_disabled"] = ok[-1].get("predictor_disabled")
    summary["profile_seconds"] = ok[-1].get("profile_seconds")
    summary["profile_per_token"] = ok[-1].get("profile_per_token")
    for key in ("pin_budget_bytes", "weight_bytes", "ram_free_bytes", "reclaimable_bytes", "mps_allocated_bytes"):
        if ok[-1].get(key) is not None:
            summary[key] = ok[-1].get(key)
    return summary


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def _long_prompt(n_tokens: int) -> str:
    sentence = "A transformer layer mixes tokens with attention and then applies a feed-forward network. "
    # Over-generate words; the worker tokenizes and we only need a long string.
    return (sentence * ((n_tokens // 8) + 2))[: n_tokens * 8]


def _ensure_quantized(source: Path, fp16_dir: Path, quant: str, console):
    dest = fp16_dir.parent / f"{fp16_dir.name}-{quant}"
    if not is_prepared(dest):
        from .hardware import parse_dtype
        from .prepare import prepare

        if console is not None:
            console.print(f"[dim]preparing {quant} -> {dest}[/dim]")
        prepare(str(source), dest, quant=quant, storage_dtype=parse_dtype("float16"), console=console)
    return dest


def _ensure_predictor(directory: Path, console):
    spec = directory / "predictor" / "spec.json"
    if spec.is_file():
        return
    from .predictor import fit_predictor

    if console is not None:
        console.print(f"[dim]fitting predictor on {directory.name}[/dim]")
    fit_predictor(directory, bundle_size=64, epochs=4, budget_hint=0.5, max_tokens=48)


def _quality(fp16_dir: Path, int4_dir: Path, prompt: str, console) -> dict:
    """Logit cosine and greedy-token agreement of int4 low-memory against fp16."""
    if console is not None:
        console.print("[dim]quality  fp16 vs int4 low-memory[/dim]")
    import torch
    import torch.nn.functional as F

    from .engine import FlowLLM

    fp16 = FlowLLM(fp16_dir, dtype="float16", attn_implementation="eager")
    try:
        ids = fp16.encode(prompt)
        with torch.no_grad():
            reference = fp16.model(input_ids=ids.to(fp16.device)).logits[0, -1].float().cpu()
        greedy = fp16.generate(input_ids=ids, max_new_tokens=16, temperature=0.0)
    finally:
        fp16.close()
    low = FlowLLM(int4_dir, dtype="float16", low_memory=True, attn_implementation="eager")
    try:
        with torch.no_grad():
            candidate = low.model(
                input_ids=ids.to(low.device),
                past_key_values=__import__("flowllm.kv", fromlist=["make_int8_cache"]).make_int8_cache(low.model.config),
            ).logits[0, -1].float().cpu()
        other = low.generate(input_ids=ids, max_new_tokens=16, temperature=0.0)
        predicted = FlowLLM(
            int4_dir,
            dtype="float16",
            low_memory=True,
            predictor=True,
            predict_budget=0.5,
            measure_sparsity=True,
            attn_implementation="eager",
        )
        try:
            sparse = predicted.generate(input_ids=ids, max_new_tokens=16, temperature=0.0)
            fraction = (
                sum(predicted.stats.neuron_fraction) / len(predicted.stats.neuron_fraction)
                if predicted.stats.neuron_fraction
                else None
            )
        finally:
            predicted.close()
    finally:
        low.close()
    cosine = float(F.cosine_similarity(reference, candidate, dim=0))
    agree = _agreement(greedy.new_token_ids, other.new_token_ids)
    sparse_agree = _agreement(greedy.new_token_ids, sparse.new_token_ids)
    return {
        "int4_logit_cosine_vs_fp16": cosine,
        "int4_token_agreement": agree,
        "int4_predictor_token_agreement": sparse_agree,
        "predictor_neuron_fraction": fraction,
        "fp16_text": greedy.text,
        "int4_text": other.text,
        "predictor_text": sparse.text,
    }


def _agreement(left: list[int], right: list[int]) -> float:
    if not left or not right:
        return 0.0
    n = min(len(left), len(right))
    return sum(1 for a, b in zip(left[:n], right[:n]) if a == b) / n


def _plot_sweep(rows: list[dict], hardware: str, path: Path):
    ok = [row for row in rows if row.get("status") == "ok" and row.get("peak_rss_bytes")]
    if len(ok) < 2:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [row["peak_rss_bytes"] / (1024**3) for row in ok]
    ys = [row["tokens_per_second"] for row in ok]
    yerr = [row.get("tokens_per_second_std") or 0 for row in ok]
    xerr = [(row.get("peak_rss_bytes_std") or 0) / (1024**3) for row in ok]
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt="o", color="#0E7C7B", ecolor="#8AA0A6", capsize=3)
    for index, (row, x, y) in enumerate(zip(ok, xs, ys)):
        lift = 8 if index % 2 == 0 else -14
        axis.annotate(
            row["name"].replace("int4-", ""),
            (x, y),
            textcoords="offset points",
            xytext=(6, lift),
            fontsize=8,
        )
    axis.set_xlabel("peak RSS (GB)")
    axis.set_ylabel("decode tokens / s")
    axis.set_title("int4 FlowLLM, memory against speed")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(alpha=0.25)
    fig.text(0.01, 0.01, hardware, fontsize=7.5, color="#5C6B73")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _publish_charts(*paths) -> None:
    import shutil

    dest = Path("/opt/cursor/artifacts")
    if not dest.is_dir():
        return
    for path in paths:
        if path is not None and Path(path).is_file():
            shutil.copy2(path, dest / Path(path).name)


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


def _run_worker(name, python, payload: dict, prompt, tokens, dtype, out_dir: Path) -> dict:
    out_path = out_dir / f".{name}.json"
    if out_path.exists():
        out_path.unlink()
    cmd = [
        python,
        "-m",
        "flowllm.bench_worker",
        "--backend",
        payload["backend"],
        "--model",
        payload["model"],
        "--prompt",
        prompt,
        "--tokens",
        str(tokens),
        "--dtype",
        dtype,
        "--out",
        str(out_path),
    ]
    if payload.get("max_ram") is not None:
        cmd.extend(["--max-ram", str(payload["max_ram"])])
    if payload.get("max_layers") is not None:
        cmd.extend(["--max-layers", str(payload["max_layers"])])
    if payload.get("low_memory"):
        cmd.append("--low-memory")
    if payload.get("kv_bits") is not None:
        cmd.extend(["--kv-bits", str(payload["kv_bits"])])
    if payload.get("attn"):
        cmd.extend(["--attn", str(payload["attn"])])
    if payload.get("draft"):
        cmd.extend(["--draft", str(payload["draft"])])
    if payload.get("predictor"):
        cmd.append("--predictor")
        cmd.extend(["--budget", str(payload.get("budget", 0.5))])
    if payload.get("auto_predictor"):
        cmd.append("--auto-predictor")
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
        "flowllm-fp16": "#0E7C7B",
        "flowllm-int8": "#3D5A80",
        "flowllm-int4": "#14919B",
        "flowllm-int4-low": "#1A936F",
        "flowllm-int8-low": "#3D5A80",
        "flowllm-int4-predict": "#7A6C5D",
        "flowllm-stream": "#1A936F",
        "airllm": "#C44536",
    }
    bar_colors = [colors.get(label, "#44515A") for label in labels]
    metrics = (
        ("tokens_per_second", "decode tokens / s", False),
        ("ttft_seconds", "time to first token (s)", False),
        ("peak_rss_bytes", "peak RSS (GB)", True),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15))
    for axis, (key, title, scale) in zip(axes, metrics):
        # A row without a value (no peak RSS from llama.cpp or the MLX
        # child process) gets no bar, not a bar at zero.
        values = [
            float("nan") if row.get(key) is None else row[key] / (1024**3) if scale else row[key] for row in rows
        ]
        yerr = None
        std_key = "peak_rss_bytes_std" if scale else key + "_std"
        if any(row.get(std_key) for row in rows):
            yerr = [
                (row.get(std_key) or 0) / (1024**3) if scale else (row.get(std_key) or 0)
                for row in rows
            ]
        bars = axis.bar(labels, values, color=bar_colors, width=0.72, yerr=yerr, capsize=3, ecolor="#8AA0A6")
        axis.set_title(title, fontsize=10, color="#1d2a30")
        axis.tick_params(axis="x", labelrotation=22, labelsize=7.5)
        axis.tick_params(axis="y", labelsize=8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            if value != value:  # nan: no value for this row
                continue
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
        known = [value for value in values if value == value]
        ymax = max(known) if known else 1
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
