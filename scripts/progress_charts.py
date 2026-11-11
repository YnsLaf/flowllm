"""Charts for docs/progress.md: how flowllm changed run by run, and the competition.

    python scripts/progress_charts.py collect   # read ~/flowllm-results into docs/progress/measurements.json
    python scripts/progress_charts.py draw      # write the PNGs and docs/progress.md

``collect`` only copies numbers out of self-test reports listed in
docs/progress/runs.json. ``draw`` only reads committed JSON, so the charts
can be rebuilt on any machine without the reports.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "docs" / "progress" / "runs.json"
MEASURED = ROOT / "docs" / "progress" / "measurements.json"
MOE_CHECKS = ROOT / "docs" / "progress" / "moe_checks.json"
CPU_BENCH = ROOT / "assets" / "benchmark_qwen25_0.5b.json"
OUT = ROOT / "assets" / "progress"
PAGE = ROOT / "docs" / "progress.md"

# Reference palette, validated for adjacent and all-pairs use in both modes
# for the first three slots. Competitors are drawn in a neutral gray, so
# color says "flowllm or not" and the label says which one.
THEMES = {
    "light": {
        "surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e6e5e0",
        "series": ["#2a78d6", "#eb6834", "#1baf7a"], "other": "#8d8b85", "band": "#f0efea",
    },
    "dark": {
        "surface": "#1a1a19", "text": "#f0efec", "muted": "#c3c2b7", "grid": "#2e2e2b",
        "series": ["#3987e5", "#d95926", "#199e70"], "other": "#8f8e88", "band": "#242422",
    },
}

# Ollama first, so the flowllm points sit on top where they overlap.
SEVEN_B = [
    ("compare ollama", "Ollama", None),
    ("bench 7b-int8", "flowllm engine, int8", 0),
    ("bench 7b-int4", "flowllm engine, int4", 1),
    ("bench 7b-llamacpp", "flowllm on llama.cpp", 2),
]
HALF_B = [
    ("bench 0.5b-fp16", "float16", 0),
    ("bench 0.5b-int8", "int8", 1),
    ("bench 0.5b-int4", "int4", 2),
]


# -- collect ------------------------------------------------------------------
def collect(results: Path) -> None:
    spec = json.loads(RUNS.read_text(encoding="utf-8"))
    marker = spec["valid_text"].lower()
    payload = {key: spec[key] for key in ("machine", "settings")}
    payload["runs"] = [_read_run(results, entry, marker) for entry in spec["runs"]]
    payload["comparisons"] = [_read_merged(results, entry, marker) for entry in spec.get("comparisons") or []]
    payload["milestones"] = [_milestone(results, point, marker) for point in (spec.get("milestones") or {}).get("points", [])]
    MEASURED.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MEASURED.relative_to(ROOT)} ({len(payload['runs'])} runs)")


def _milestone(results: Path, point: dict, marker: str) -> dict:
    """A milestone only counts if that report's step finished with correct text."""
    run = _read_run(results, point, marker)
    row = run["rows"].get(point["step"]) or {}
    if not row.get("correct_text"):
        raise SystemExit(f"{point['report']} {point['step']} did not produce correct text")
    return {**point, "started": run["started"], "tokens_per_second": row.get("tokens_per_second")}


def _read_merged(results: Path, entry: dict, marker: str) -> dict:
    """Rows from several reports, later reports winning, for one comparison chart."""
    rows: dict = {}
    for report in entry["reports"]:
        rows.update(_read_run(results, {"report": report}, marker)["rows"])
    return {**entry, "rows": rows}


def _read_run(results: Path, entry: dict, marker: str) -> dict:
    report = json.loads((results / entry["report"] / "results.json").read_text(encoding="utf-8"))
    rows = {}
    for step in report.get("steps") or []:
        name = str(step.get("name") or "")
        if not name.startswith(("bench ", "compare ")):
            continue
        bench = step.get("bench") or {}
        text = str(bench.get("text") or "")
        rows[name] = {
            "status": step.get("status"),
            "tokens_per_second": bench.get("tokens_per_second"),
            "tokens_per_second_std": bench.get("tokens_per_second_std"),
            "ttft_seconds": bench.get("ttft_seconds"),
            "words_per_second": bench.get("words_per_second"),
            "peak_rss_bytes": bench.get("peak_rss_bytes"),
            "reason": step.get("short") or step.get("reason"),
            # Every benchmark prompt asks what a transformer layer does.
            # "!!!!!!!!" or random tokens is a broken run, not a slow one.
            "correct_text": step.get("status") == "ok" and marker in text.lower(),
            "text": text.strip()[:120],
        }
    return {**entry, "started": report.get("started"), "rows": rows}


# -- draw ---------------------------------------------------------------------
def draw() -> None:
    import matplotlib

    matplotlib.use("Agg")
    data = json.loads(MEASURED.read_text(encoding="utf-8"))
    cpu = json.loads(CPU_BENCH.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        _progress_7b(data, theme, OUT / f"progress_7b_{mode}.png")
        _progress_05b(data, theme, OUT / f"progress_05b_{mode}.png")
        _versus_7b(data, theme, OUT / f"versus_7b_{mode}.png")
        _versus_cpu(cpu, theme, OUT / f"versus_cpu_{mode}.png")
        if data.get("milestones"):
            _hero(data["milestones"], theme, mode, OUT / f"hero_{mode}.png")
        if MOE_CHECKS.exists():
            _sustained_moe(json.loads(MOE_CHECKS.read_text(encoding="utf-8")), theme, OUT / f"sustained_moe_{mode}.png")
        for comparison in data.get("comparisons") or []:
            draw_one = _versus_moe if comparison["size"] == "moe" else _versus_big
            draw_one(comparison, theme, OUT / f"versus_{comparison['size']}_{mode}.png")
    PAGE.write_text(_page(data, cpu), encoding="utf-8")
    print(f"wrote {PAGE.relative_to(ROOT)} and {len(list(OUT.glob('*.png')))} charts")


def _figure(theme, width=10.0, height=4.6):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    _style(fig, ax, theme)
    return fig, ax


def _style(fig, ax, theme) -> None:
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _title(ax, theme, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=theme["text"], pad=26)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9, color=theme["muted"], va="bottom")


def _x_labels(data) -> list[str]:
    labels = []
    for run in data["runs"]:
        when = run.get("started") or ""
        try:
            stamp = datetime.fromisoformat(when).strftime("%b %d")
        except ValueError:
            stamp = ""
        labels.append(f"{run['label']}\n{stamp}")
    return labels


def _value(run, step) -> float | None:
    row = run["rows"].get(step) or {}
    value = row.get("tokens_per_second")
    if not row.get("correct_text") or not isinstance(value, (int, float)):
        return None
    return float(value)


def _progress_7b(data, theme, path: Path) -> None:
    fig, ax = _figure(theme)
    runs = data["runs"]
    xs = list(range(len(runs)))
    # Runs where the flowllm engine produced no correct 7B text.
    for x, run in zip(xs, runs):
        if _value(run, "bench 7b-int8") is None and _value(run, "bench 7b-int4") is None and _value(run, "bench 7b-llamacpp") is None:
            ax.axvspan(x - 0.4, x + 0.4, color=theme["band"], zorder=0, linewidth=0)
            ax.text(x, 0.055, "no correct\noutput", ha="center", va="bottom", fontsize=7.5, color=theme["muted"])
    ends = []
    for step, label, slot in SEVEN_B:
        values = [_value(run, step) for run in runs]
        color = theme["other"] if slot is None else theme["series"][slot]
        style = "--" if slot is None else "-"
        ys = [math.nan if v is None else v for v in values]
        ax.plot(xs, ys, style, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=theme["surface"], markeredgewidth=1.5, label=label, zorder=3 if slot is None else 4)
        last = max((i for i, v in enumerate(values) if v is not None), default=None)
        if last is not None:
            ends.append((values[last], last, f"{label}  {values[last]:.1f}"))
    _end_labels(ax, theme, ends, log=True)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_ylim(0.05, 60)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    ax.set_ylabel("tokens per second (log scale)", color=theme["muted"], fontsize=9)
    ax.set_xticks(xs, _x_labels(data))
    ax.set_xlim(-0.5, len(runs) - 1 + 1.9)
    legend = ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    for text in legend.get_texts():
        text.set_color(theme["text"])
    _title(ax, theme, "Qwen2.5-7B on a 16 GB MacBook Air, run by run",
           "flowllm self-test on Apple M5. Only runs whose text was correct are plotted. Higher is faster.")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


def _end_labels(ax, theme, ends, log: bool, span: float = 0.0) -> None:
    """Direct labels at each line's last point, pushed apart so none overlap."""
    gap = 0.12 if log else span * 0.06
    placed: list[float] = []
    for value, x, text in sorted(ends):
        position = math.log10(value) if log else value
        if placed and position - placed[-1] < gap:
            position = placed[-1] + gap
        placed.append(position)
        y = 10 ** position if log else position
        ax.annotate(text, (x, value), xytext=(x + 0.12, y), textcoords="data", va="center",
                    fontsize=8.5, color=theme["text"], annotation_clip=False)


# The README chart borrows the look of a star-history chart: one red line
# with dots over a filled area, a centered title, dates on the x axis.
HERO_LINE = {"light": "#e34948", "dark": "#e66767"}
RAM_BYTES = 16 * 1024**3


def _hero(points, theme, mode: str, path: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    _style(fig, ax, theme)
    ax.grid(axis="both", color=theme["grid"], linewidth=0.8)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(theme["grid"])
    line = HERO_LINE[mode]
    xs = [datetime.fromisoformat(p["started"]).astimezone() for p in points]
    ys = [p["bytes"] / 1e9 for p in points]
    ax.fill_between(xs, ys, color=line, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(xs, ys, color=line, linewidth=2.4, marker="o", markersize=6, zorder=3)
    ram = RAM_BYTES / 1e9
    ax.axhline(ram, color=theme["muted"], linewidth=1.2, linestyle="--", zorder=2)
    ax.text(xs[0], ram + 0.4, "RAM of the MacBook Air: 16 GiB = 17.2 GB", color=theme["muted"], fontsize=9, va="bottom")
    middle = xs[0] + (xs[-1] - xs[0]) / 2
    for x, y, p in zip(xs, ys, points):
        speed = p.get("tokens_per_second")
        note = f"{p['model']}  {y:.1f} GB" + (f"\n{speed:.2f} tok/s" if speed is not None and speed < 1 else "")
        # Early points are labelled to the right, late ones to the left, so
        # no label leaves the plot or sits on the axis.
        left = x > middle
        ax.annotate(note, (x, y), xytext=(-10 if left else 10, 6), textcoords="offset points",
                    ha="right" if left else "left", va="bottom", fontsize=9, color=theme["text"], fontweight="bold")
    ax.set_ylim(0, 23)
    ax.set_ylabel("model size on disk (GB)", color=theme["muted"], fontsize=10)
    ax.set_xlabel("Date", color=theme["muted"], fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d, %H:%M"))
    ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * 0.04, xs[-1] + (xs[-1] - xs[0]) * 0.04)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("Largest model flowllm runs on a 16 GB MacBook Air", color=theme["text"], fontsize=14, pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


def _progress_05b(data, theme, path: Path) -> None:
    fig, ax = _figure(theme, height=4.0)
    runs = data["runs"]
    xs = list(range(len(runs)))
    for step, label, slot in HALF_B:
        values = [_value(run, step) for run in runs]
        ys = [math.nan if v is None else v for v in values]
        ax.plot(xs, ys, "-", color=theme["series"][slot], linewidth=2, marker="o", markersize=6,
                markeredgecolor=theme["surface"], markeredgewidth=1.5, label=label, zorder=3)
    ends = [(_value(runs[-1], step), xs[-1], f"{label}  {_value(runs[-1], step):.0f}") for step, label, _ in HALF_B]
    _end_labels(ax, theme, ends, log=False, span=90)
    ax.set_ylim(0, 90)
    ax.set_ylabel("tokens per second", color=theme["muted"], fontsize=9)
    ax.set_xticks(xs, _x_labels(data))
    ax.set_xlim(-0.5, len(runs) - 1 + 1.2)
    legend = ax.legend(loc="lower left", frameon=False, fontsize=8.5, ncol=3)
    for text in legend.get_texts():
        text.set_color(theme["text"])
    _title(ax, theme, "Qwen2.5-0.5B on the same Mac, flowllm engine",
           "Fully resident. The int8 / int4 drop at PR #6 came from the Metal kernel on small shapes.")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


def _bars(ax, theme, names, values, flowllm, unit: str, digits: int) -> None:
    ys = list(range(len(names)))[::-1]
    colors = [theme["series"][0] if mine else theme["other"] for mine in flowllm]
    ax.barh(ys, values, color=colors, height=0.62, zorder=3)
    top = max(values)
    for y, value in zip(ys, values):
        ax.text(value + top * 0.015, y, f"{value:.{digits}f}{unit}", va="center", fontsize=9, color=theme["text"])
    ax.set_yticks(ys, names)
    ax.tick_params(axis="y", labelcolor=theme["text"], labelsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=theme["grid"], linewidth=0.8)
    ax.set_xlim(0, top * 1.18)


def _legend_groups(ax, theme) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(color=theme["series"][0], label="flowllm"), Patch(color=theme["other"], label="other tools")]
    # Outside the plot, so it never sits on top of a bar's value label.
    legend = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(theme["text"])


def _versus_7b(data, theme, path: Path) -> None:
    run = data["runs"][-1]
    entries = [
        ("compare ollama", "Ollama", False),
        ("compare llama.cpp", "llama.cpp (llama-bench)", False),
        ("bench 7b-llamacpp", "flowllm on llama.cpp", True),
        ("bench 7b-int8", "flowllm engine, int8", True),
        ("bench 7b-int4", "flowllm engine, int4", True),
    ]
    rows = [(label, _value(run, step) if step.startswith("bench") else _plain(run, step), mine) for step, label, mine in entries]
    rows = [row for row in rows if row[1] is not None]
    fig, ax = _figure(theme, height=3.6)
    _bars(ax, theme, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], " tok/s", 1)
    _legend_groups(ax, theme)
    _title(ax, theme, "Qwen2.5-7B Q4_K_M on Apple M5, 16 GB",
           f"Same prompt, greedy, report {run['report']}. The model fits in memory, so llama.cpp sets the pace.")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


_BIG_TITLES = {
    "14b": ("Qwen2.5-14B Q4_K_M (8.99 GB) on Apple M5, 16 GB",
            "One GGUF for all three, greedy. About 9 GB was free, so it still fit: same kernels, same speed."),
    "32b": ("Qwen2.5-32B Q4_K_M (19.85 GB) on Apple M5, 16 GB: larger than RAM",
            "flowllm and llama.cpp in one run, 16 tokens. Ollama: defaults, one run the day before, 8 tokens."),
    "moe": ("Qwen3-30B-A3B on Apple M5, 16 GB: larger than RAM",
            "flowllm selftest --big moe: same chat prompt, greedy, 64 tokens, 11.6 GB free at the start."),
}

# The rows of each comparison: report step, label, whether it is flowllm.
_BIG_STEPS = {
    "moe": [
        ("bench moe-mlx", "flowllm (MLX, expert cache)", True),
        ("compare llama.cpp-moe", "llama.cpp (CPU, Q4_K_M)", False),
        ("compare ollama-moe", "Ollama", False),
    ],
}


def _big_steps(size: str) -> list[tuple[str, str, bool]]:
    return _BIG_STEPS.get(size) or [
        (f"bench {size}-llamacpp", "flowllm on llama.cpp", True),
        (f"compare llama.cpp-{size}", "llama.cpp", False),
        (f"compare ollama-{size}", "Ollama", False),
    ]


def _versus_moe(run, theme, path: Path) -> None:
    """Words per second and time to the first token, side by side: two scales, two panels."""
    import matplotlib.pyplot as plt

    rows = [(label, run["rows"].get(step) or {}, mine) for step, label, mine in _big_steps("moe")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.1), dpi=160, gridspec_kw={"wspace": 0.08})
    panels = (
        (left, "words per second (higher is better)", "words_per_second", "", 1),
        (right, "first token after (lower is better)", "ttft_seconds", " s", 2),
    )
    for ax, heading, key, unit, digits in panels:
        _style(fig, ax, theme)
        ys = list(range(len(rows)))[::-1]
        values = [row.get(key) if row.get("status") == "ok" else None for _label, row, _mine in rows]
        top = max(value for value in values if value is not None)
        for y, value, (_label, row, mine) in zip(ys, values, rows):
            if value is None:
                ax.text(top * 0.02, y, str(row.get("reason") or "not run"), va="center", fontsize=8.5, color=theme["muted"])
                continue
            ax.barh(y, value, color=theme["series"][0] if mine else theme["other"], height=0.62, zorder=3)
            ax.text(value + top * 0.02, y, f"{value:.{digits}f}{unit}", va="center", fontsize=9, color=theme["text"])
        ax.set_xlim(0, top * 1.25)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=theme["grid"], linewidth=0.8)
        ax.set_title(heading, loc="left", fontsize=9.5, color=theme["muted"])
        ax.set_yticks(ys, [label for label, _row, _mine in rows] if ax is left else [])
        ax.tick_params(axis="y", labelcolor=theme["text"], labelsize=9.5)
    title, subtitle = _BIG_TITLES["moe"]
    fig.suptitle(title, x=0.012, y=1.06, ha="left", fontsize=13, fontweight="bold", color=theme["text"])
    fig.text(0.012, 0.965, subtitle, ha="left", fontsize=9, color=theme["muted"])
    fig.savefig(path, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def _versus_big(run, theme, path: Path) -> None:
    size = run["size"]
    entries = [
        (f"compare ollama-{size}", "Ollama", False),
        (f"compare llama.cpp-{size}", "llama.cpp (llama-bench)", False),
        (f"bench {size}-llamacpp", "flowllm on llama.cpp", True),
    ]
    rows = [(label, _plain(run, step), mine) for step, label, mine in entries]
    rows = [row for row in rows if row[1] is not None]
    digits = 3 if max(r[1] for r in rows) < 1 else 1
    fig, ax = _figure(theme, height=2.9)
    _bars(ax, theme, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], " tok/s", digits)
    _legend_groups(ax, theme)
    title, subtitle = _BIG_TITLES[size]
    _title(ax, theme, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


def _sustained_moe(checks, theme, path: Path) -> None:
    """Words per second over five minutes of non-stop generation, both engines."""
    import matplotlib.pyplot as plt

    run = checks["sustained"]
    window = run["window_seconds"]
    series = (
        ("flowllm", run["flowllm"]["words_per_second"], theme["series"][0]),
        ("llama.cpp (CPU, Q4_0)", run["llama_cpp_q4_0"]["words_per_second"], theme["other"]),
    )
    fig, ax = _figure(theme, height=3.6)
    top = 0.0
    for label, values, color in series:
        minutes = [(index + 0.5) * window / 60 for index in range(len(values))]
        ax.plot(minutes, values, color=color, linewidth=2, marker="o", markersize=4, zorder=3, label=label)
        ax.text(minutes[-1] + 0.08, values[-1], f"{label}  {values[-1]:.1f}", va="center", fontsize=9, color=theme["text"])
        top = max(top, max(values))
    span = len(run["flowllm"]["words_per_second"]) * window / 60
    ax.set_xlim(0, span + 1.6)
    ax.set_xticks(range(0, int(span) + 1))
    ax.set_ylim(0, top * 1.15)
    ax.set_xlabel("minutes of non-stop generation", color=theme["muted"], fontsize=9)
    ax.set_ylabel("words per second", color=theme["muted"], fontsize=9)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(theme["text"])
    _title(ax, theme, "Qwen3-30B-A3B for five minutes on a 16 GB MacBook Air M5",
           "One long essay each, greedy, end token ignored, words per 30 s. 180 s idle between the two runs.")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


def _plain(run, step) -> float | None:
    row = run["rows"].get(step) or {}
    value = row.get("tokens_per_second")
    return float(value) if row.get("status") == "ok" and isinstance(value, (int, float)) else None


def _cpu_rows(cpu) -> list[tuple[str, dict, bool]]:
    names = {
        "transformers": "transformers",
        "flowllm-fp16": "flowllm float16",
        "flowllm-int8": "flowllm int8",
        "flowllm-int4": "flowllm int4",
        "flowllm-int4-low": "flowllm int4, all layers streamed",
        "airllm": "AirLLM",
    }
    return [(names[run["name"]], run, run["name"].startswith("flowllm")) for run in cpu["runs"]
            if run.get("status") == "ok" and run["name"] in names]


def _versus_cpu(cpu, theme, path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = _cpu_rows(cpu)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160, sharey=True)
    for ax in (left, right):
        _style(fig, ax, theme)
    names = [r[0] for r in rows]
    mine = [r[2] for r in rows]
    _bars(left, theme, names, [r[1]["tokens_per_second"] for r in rows], mine, "", 1)
    _bars(right, theme, names, [r[1]["peak_rss_bytes"] / 1024**3 for r in rows], mine, " GB", 2)
    left.set_title("tokens per second (higher is better)", loc="left", fontsize=9.5, color=theme["muted"])
    right.set_title("peak memory (lower is better)", loc="left", fontsize=9.5, color=theme["muted"])
    _legend_groups(right, theme)
    fig.suptitle("Qwen2.5-0.5B on a 4-vCPU Intel Xeon, no GPU", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=theme["text"])
    fig.tight_layout()
    fig.savefig(path, facecolor=theme["surface"])


# -- page ---------------------------------------------------------------------
def _picture(name: str, alt: str) -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="../assets/progress/{name}_dark.png">\n'
        f'  <img src="../assets/progress/{name}_light.png" alt="{alt}" width="920">\n'
        "</picture>"
    )


def _fmt(row: dict | None) -> str:
    if not row:
        return ""
    if row.get("status") == "skipped":
        return str(row.get("reason") or "not run")
    if row.get("status") != "ok":
        return "failed"
    value = row.get("tokens_per_second")
    if not isinstance(value, (int, float)):
        return "ran, not timed"
    text = f"{value:.2f}" if value < 10 else f"{value:.1f}"
    std = row.get("tokens_per_second_std")
    if isinstance(std, (int, float)) and std:
        text += f" ± {std:.2f}" if value < 10 else f" ± {std:.1f}"
    if row.get("status") == "ok" and str(row.get("text", "")) and not row.get("correct_text"):
        text += " (wrong text)"
    return text


def _big_section(data) -> list[str]:
    lines: list[str] = []
    for run in data.get("comparisons") or []:
        size = run["size"]
        table = ["| backend | tok/s | words/s | time to first token |", "|---|---|---|---|"]
        for step, label, _mine in _big_steps(size):
            row = run["rows"].get(step) or {}
            ttft = row.get("ttft_seconds")
            words = row.get("words_per_second")
            table.append(
                f"| {label} | {_fmt(row)} | {'' if words is None else f'{words:.1f}'} | {'' if ttft is None else f'{ttft:.2f} s'} |"
            )
        lines += [f"### {size.upper()}", "", _picture(f"versus_{size}", _BIG_TITLES[size][0]), "", *_BIG_TEXT[size], "",
                  f"Reports: {', '.join('`' + r + '`' for r in run['reports'])}.", "", *table, ""]
    return lines


_BIG_TEXT = {
    "moe": [
        "A mixture-of-experts model: each token runs 8 of 128 experts per layer, about 3B of its 30B parameters.",
        "flowllm keeps everything but the experts in memory and caches the experts that get used on the GPU (73 of",
        "128 per layer in this run). llama.cpp maps the 18.56 GB GGUF and runs on all CPU cores; it gets a warm-up",
        "answer and the faster of two timed ones. Ollama swapped by 3.2 to 4.2 GB within seconds of loading the file",
        "in three earlier runs, so it is not run on a 16 GB Mac. With less free memory flowllm's cache is smaller:",
        "with 34 experts per layer it ran at 13.5 tok/s against llama.cpp's 17.8 (see docs/moe-experts.md).",
    ],
    "14b": [
        "The 14B file is 8.99 GB. About 9 GB of the 16 GB was free, so it still fit, and all three ran the same",
        "Metal kernels at the same speed. This is not the case flowllm is built for.",
    ],
    "32b": [
        "llama.cpp ran with its fastest setting that finished (CPU from the mapped file, no repack). Its direct-I/O",
        "mode and its all-GPU default both ran out of memory. Ollama could not be run safely the second day, so its",
        "number is from the day before. The 32B file is 19.85 GB, more than the whole 16 GB of RAM. They fault the file in on",
        "demand, 16 KB at a time, which measured about 0.8 GB/s on an SSD that reads 7 GB/s sequentially.",
        "flowllm runs the blocks on the CPU from file-backed pages and reads the file ahead of the compute in",
        "32 MB requests. Memory pressure stayed normal for the whole flowllm run. Running all blocks on the GPU",
        "instead ran macOS out of memory, so flowllm does not do that above Metal's working-set limit.",
    ],
}


def _page(data, cpu) -> str:
    steps = [
        ("bench 7b-int8", "7B int8"), ("bench 7b-int4", "7B int4"), ("bench 7b-llamacpp", "7B on llama.cpp"),
        ("compare ollama", "Ollama 7B"), ("compare llama.cpp", "llama.cpp 7B"),
        ("bench 0.5b-fp16", "0.5B fp16"), ("bench 0.5b-int8", "0.5B int8"), ("bench 0.5b-int4", "0.5B int4"),
    ]
    header = "| run | what changed | " + " | ".join(label for _, label in steps) + " |"
    rule = "|" + "---|" * (len(steps) + 2)
    lines = [header, rule]
    for run in data["runs"]:
        cells = [_fmt(run["rows"].get(step)) for step, _ in steps]
        lines.append(f"| {run['label']} (`{run['report']}`) | {run['note']} | " + " | ".join(cells) + " |")
    cpu_lines = ["| backend | tok/s | time to first token | peak memory |", "|---|---|---|---|"]
    for name, run, _mine in _cpu_rows(cpu):
        cpu_lines.append(
            f"| {name} | {run['tokens_per_second']:.2f} | {run['ttft_seconds']:.3f} s | {run['peak_rss_bytes'] / 1024**3:.2f} GB |"
        )
    return "\n".join([
        "<!-- Generated by scripts/progress_charts.py. Edit runs.json or the script, then run it. -->",
        "",
        "# How flowllm got here",
        "",
        "Every number on this page comes from a real run. The charts are rebuilt from",
        "[`docs/progress/measurements.json`](progress/measurements.json), which is copied out of the",
        "self-test reports by `python scripts/progress_charts.py collect`.",
        "",
        f"Machine: {data['machine']}. Settings: {data['settings']}.",
        "",
        *([_picture("hero", "Largest model flowllm runs on a 16 GB MacBook Air over time"), ""] if data.get("milestones") else []),
        "## Qwen2.5-7B, run by run",
        "",
        _picture("progress_7b", "Qwen2.5-7B tokens per second for each flowllm version, with Ollama for reference"),
        "",
        "The early 7B runs were either wrong or very slow. PR #4 and PR #6 produced garbage text, and PR #7",
        "produced NaN logits. The cause turned out to be an output layer that was never loaded (fixed in PR #8).",
        "From there the flowllm engine runs 7B at about 4 tok/s. PR #10 runs the same model through llama.cpp",
        "at Ollama's speed. A point is plotted only when the generated text was correct.",
        "",
        _picture("progress_05b", "Qwen2.5-0.5B tokens per second for each flowllm version"),
        "",
        "## Against the competition",
        "",
        _picture("versus_7b", "Qwen2.5-7B on the M5: Ollama, llama.cpp, flowllm on llama.cpp, and the flowllm engine"),
        "",
        "For a model that fits in memory, llama.cpp does the math, so matching Ollama is the goal here.",
        "",
        *_big_section(data),
        _picture("versus_cpu", "Qwen2.5-0.5B on a CPU-only Xeon: flowllm against transformers and AirLLM"),
        "",
        f"CPU run: {cpu.get('hardware')}, Qwen2.5-0.5B-Instruct, {cpu.get('max_new_tokens')} new tokens,"
        " 3 repeats, from [`assets/benchmark_qwen25_0.5b.json`](../assets/benchmark_qwen25_0.5b.json).",
        "",
        "## All numbers",
        "",
        "Tokens per second, mean ± standard deviation over the repeats. \"failed\" means the run raised an error",
        "(NaN logits, a missing file). \"wrong text\" means it finished but the answer was not about transformer layers.",
        "",
        *lines,
        "",
        *cpu_lines,
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    grab = sub.add_parser("collect")
    grab.add_argument("--results", default=str(Path.home() / "flowllm-results"))
    sub.add_parser("draw")
    args = parser.parse_args(argv)
    if args.command == "collect":
        collect(Path(args.results).expanduser())
    else:
        draw()
    return 0


if __name__ == "__main__":
    sys.exit(main())
