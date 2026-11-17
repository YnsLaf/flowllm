"""Draw the benchmark charts from docs/benchmarks/results.json.

    python scripts/make_charts.py

The JSON is the only place a number lives. This file reads it and writes
assets/benchmarks/<id>.png. It does not measure anything, and it will not
draw a chart that forgets the machine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "benchmarks" / "results.json"
OUT = ROOT / "assets" / "benchmarks"

# Same dark palette as scripts/progress_charts.py, so the two pages match.
THEME = {
    "surface": "#1a1a19",
    "text": "#f0efec",
    "muted": "#c3c2b7",
    "grid": "#2e2e2b",
    "flow": "#3987e5",
    "other": "#8f8e88",
    "draft": "#d95926",
    "band": "#242422",
}


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

    payload = json.loads(DATA.read_text(encoding="utf-8"))
    charts = payload["charts"]
    ids = [chart["id"] for chart in charts]
    if len(ids) != len(set(ids)):
        raise SystemExit("two charts share an id")
    OUT.mkdir(parents=True, exist_ok=True)
    for chart in charts:
        _require_citation(chart)
        path = OUT / f"{chart['id']}.png"
        if chart["kind"] == "bars":
            _bars(chart, path)
        elif chart["kind"] == "paired":
            _paired(chart, path)
        elif chart["kind"] == "lines":
            _lines(chart, path)
        else:
            raise SystemExit(f"{chart['id']}: unknown kind {chart['kind']}")
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


def _require_citation(chart: dict) -> None:
    if not str(chart.get("hardware") or "").strip():
        raise SystemExit(f"{chart.get('id')}: hardware is required")
    if not chart.get("reports") and not str(chart.get("source") or "").strip():
        raise SystemExit(f"{chart['id']}: needs a report id or a source line")


def _num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _style(fig, ax) -> None:
    fig.patch.set_facecolor(THEME["surface"])
    ax.set_facecolor(THEME["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(THEME["grid"])
    ax.tick_params(colors=THEME["muted"], labelsize=9, length=0)
    ax.grid(axis="y", color=THEME["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _citation(chart: dict) -> str:
    reports = chart.get("reports") or []
    report = ", ".join(reports) if reports else "no self-test report id"
    source = chart.get("source") or ""
    line = f"{chart['hardware']}   ·   {report}"
    if source:
        line += f"   ·   {source}"
    return line


def _finish(fig, chart: dict, path: Path, bottom: float = 0.12) -> None:
    """Title, subtitle, and the machine line sit in the margin, not on the bars.

    tight_layout fights a suptitle, so the margins are set by hand and the
    save crops to whatever actually got drawn, including the y labels.
    """
    import matplotlib.pyplot as plt

    subtitle = chart["subtitle"]
    lines = subtitle.count("\n") + 1
    fig.suptitle(chart["title"], x=0.0, y=1.0, ha="left", va="bottom", fontsize=14,
                 fontweight="bold", color=THEME["text"])
    fig.text(0.0, 0.985, subtitle, ha="left", va="top", fontsize=9, color=THEME["muted"])
    fig.text(0.0, 0.0, _citation(chart), ha="left", va="bottom", fontsize=8, color=THEME["muted"])
    # Room for a one- or two-line subtitle above the panels, and the source under them.
    top = 0.82 - 0.06 * (lines - 1)
    fig.subplots_adjust(left=0.01, right=0.99, top=top, bottom=bottom, wspace=0.20)
    if chart.get("legend"):
        _fig_legend(fig, chart["rows"])
    fig.savefig(path, facecolor=THEME["surface"], bbox_inches="tight", pad_inches=0.32)
    plt.close(fig)


def _fig_legend(fig, rows: list[dict]) -> None:
    from matplotlib.patches import Patch

    if any(row.get("swatch") == "draft" for row in rows):
        handles = [Patch(color=THEME["flow"], label="no draft"), Patch(color=THEME["draft"], label="draft")]
    else:
        handles = []
        if any(row.get("flowllm") for row in rows):
            handles.append(Patch(color=THEME["flow"], label="flowllm"))
        if any(not row.get("flowllm") and not row.get("section") for row in rows):
            handles.append(Patch(color=THEME["other"], label="other tools"))
    if not handles:
        return
    # Under the title, clear of a one-line subtitle. The bars start lower.
    legend = fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.90),
                        frameon=False, fontsize=8.5, ncol=2, borderaxespad=0.0)
    for text in legend.get_texts():
        text.set_color(THEME["text"])


def _swatch(row: dict) -> str:
    if row.get("swatch") == "draft":
        return THEME["draft"]
    if row.get("flowllm"):
        return THEME["flow"]
    return THEME["other"]


def _slots(rows: list[dict]) -> list[float]:
    """First row at the top. A section gets its own band, with a gap above it."""
    cursor = 0.0
    raw = []
    for index, row in enumerate(rows):
        if row.get("section") and index:
            cursor += 0.28
        raw.append(cursor)
        cursor += 0.78 if row.get("section") else 1.0
    top = raw[-1] if raw else 0.0
    return [top - y for y in raw]


def _panel(ax, rows: list[dict], panel: dict, show_names: bool) -> None:
    """Horizontal bars. A missing value is a sentence, not a bar at zero."""
    key = panel["key"]
    digits = panel["digits"]
    unit = panel.get("unit") or ""
    ys = _slots(rows)
    numeric = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    top = max(numeric) if numeric else 1.0

    tick_y = []
    tick_label = []
    for y, row in zip(ys, rows):
        if row.get("section"):
            ax.text(0, y, row["section"], va="center", ha="left", fontsize=8, color=THEME["muted"], clip_on=False)
            continue
        tick_y.append(y)
        tick_label.append(row["label"])
        value = row.get(key)
        if not isinstance(value, (int, float)):
            ax.text(top * 0.015, y, str(row.get("note") or "not measured"), va="center", fontsize=8.5, color=THEME["muted"])
            continue
        std = row.get(key + "_std")
        std = float(std) if isinstance(std, (int, float)) else 0.0
        ax.barh(y, value, color=_swatch(row), height=0.58, zorder=3)
        # A whisker thinner than a couple of pixels reads as a stray tick.
        # The ± stays in the label either way.
        whisker = std if std and std / top >= 0.025 else 0.0
        if whisker:
            ax.errorbar(
                value, y, xerr=whisker, fmt="none", ecolor=THEME["muted"],
                capsize=3, elinewidth=0.8, capthick=0.8, zorder=4,
            )
        label = _num(value, digits) + unit
        if std:
            label += " ± " + _num(std, digits)
        ax.text(value + whisker + top * 0.03, y, label, va="center", fontsize=9, color=THEME["text"], clip_on=False)

    ax.set_yticks(tick_y, tick_label)
    ax.tick_params(axis="y", labelcolor=THEME["text"], labelsize=9.5, pad=3)
    if not show_names:
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=THEME["grid"], linewidth=0.8)
    ax.set_xlim(0, top * 1.46)
    low = min(ys) - 0.55
    high = max(ys) + 0.55
    ax.set_ylim(low, high)
    ax.set_title(panel["heading"], loc="left", fontsize=9.5, color=THEME["muted"], pad=6)


def _bars(chart: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(chart["width"], chart["height"]), dpi=160)
    _style(fig, ax)
    _panel(ax, chart["rows"], chart["panels"][0], show_names=True)
    _finish(fig, chart, path)


def _paired(chart: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(chart["width"], chart["height"]), dpi=160)
    for ax, panel, show_names in zip(axes, chart["panels"], (True, False)):
        _style(fig, ax)
        _panel(ax, chart["rows"], panel, show_names=show_names)
    _finish(fig, chart, path)


def _lines(chart: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(chart["width"], chart["height"]), dpi=160)
    _style(fig, ax)
    ax.grid(axis="both", color=THEME["grid"], linewidth=0.8)

    window = chart.get("window_seconds")
    if window:
        count = len(chart["series"][0]["y"])
        xs = [(index + 0.5) * window / 60 for index in range(count)]
    else:
        xs = list(chart["x"])

    top = 0.0
    drawn = []
    for series in chart["series"]:
        color = THEME["flow"] if series.get("flowllm") else THEME["other"]
        points = [(x, y) for x, y in zip(xs, series["y"]) if isinstance(y, (int, float))]
        if not points:
            continue
        px, py = zip(*points)
        top = max(top, max(py))
        ax.plot(px, py, color=color, linewidth=2.1, marker="o", markersize=5.5,
                markeredgecolor=THEME["surface"], markeredgewidth=1.2, zorder=3)
        drawn.append((px, py, series["label"], color))

    band = chart.get("band")
    if band:
        ax.axvspan(band["x0"], band["x1"], color=THEME["band"], zorder=0, linewidth=0)
        # Low in the band, under the lines, so it does not sit on a point.
        ax.text((band["x0"] + band["x1"]) / 2, top * 0.16, band["text"], ha="center", va="bottom",
                fontsize=8.5, color=THEME["muted"])
    for note in chart.get("annotations") or []:
        ax.text(note["x"], note["y"], note["text"], ha="center", va="top", fontsize=8, color=THEME["muted"])

    if chart.get("ends"):
        span = xs[-1] - xs[0] if len(xs) > 1 else 1
        ax.set_xlim(xs[0] - span * 0.04, xs[-1] + span * 0.30)
        for px, py, label, color in drawn:
            ax.text(px[-1] + span * 0.03, py[-1], f"{label}  {_num(py[-1], chart['digits'])}",
                    va="center", fontsize=9, color=THEME["text"])
    else:
        pad = 0.55
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        for px, py, label, color in drawn:
            ax.annotate(label, (px[0], py[0]), xytext=(6, 8), textcoords="offset points",
                        fontsize=8.5, color=color, ha="left")

    if chart.get("x_labels"):
        ax.set_xticks(xs, chart["x_labels"])
    ax.set_ylim(0, top * 1.22)
    ax.set_xlabel(chart.get("xlabel") or "", color=THEME["muted"], fontsize=9)
    ax.set_ylabel(chart.get("ylabel") or "", color=THEME["muted"], fontsize=9)
    _finish(fig, chart, path, bottom=0.18)


if __name__ == "__main__":
    sys.exit(main())
