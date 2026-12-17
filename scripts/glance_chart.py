"""The README's at-a-glance chart: what runs on a 16 GB MacBook Air M5.

    python scripts/glance_chart.py     # writes assets/progress/glance_{light,dark}.png

Every number is a measurement already in the docs; this script only draws
them. Sizes are on disk in GB (10^9 bytes), against the Mac's 16 GiB of RAM.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from progress_charts import OUT, THEMES  # noqa: E402

RAM_GB = 16 * 1024**3 / 1e9

# (model, format and engine, GB on disk, measured result, where it is from)
ROWS = [
    ("Qwen2.5-7B", "GGUF Q4_K_M · llama.cpp engine", 4.68, "25.2 tok/s", "README, models that fit"),
    ("Qwen2.5-14B", "GGUF Q4_K_M · llama.cpp engine", 8.99, "13.8 tok/s", "README, models that fit"),
    ("Qwen3-30B-A3B", "MLX 4-bit · expert cache", 17.2, "16 to 26 tok/s", "docs/moe-experts.md"),
    ("Qwen2.5-32B", "MLX 4-bit · streamed from the SSD", 18.4, "about 1 tok/s", "docs/mlx-streaming.md"),
    ("Qwen-Image 20B", "mflux q4 · streamed from the SSD", 27.6, "815 s for a 1024 x 1024 image", "docs/image-streaming.md"),
]


def _bar(ax, y: float, width: float, height: float, color: str, rx: float = 0.2, ry: float = 0.07) -> None:
    """A bar anchored square at zero, with its data end rounded: one path, no seams."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as P

    y0, y1 = y - height / 2, y + height / 2
    verts = [(0, y0), (width - rx, y0), (width, y0), (width, y0 + ry), (width, y1 - ry), (width, y1),
             (width - rx, y1), (0, y1), (0, y0)]
    codes = [P.MOVETO, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CLOSEPOLY]
    ax.add_patch(PathPatch(P(verts, codes), facecolor=color, linewidth=0, zorder=2))


def draw(mode: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    theme = THEMES[mode]
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    ax.grid(axis="x", color=theme["grid"], linewidth=0.8, zorder=0)

    count = len(ROWS)
    for index, (model, how, size, result, _source) in enumerate(ROWS):
        y = count - 1 - index
        _bar(ax, y, size, 0.56, theme["series"][0])
        ax.text(size + 0.35, y, result, va="center", ha="left", fontsize=10.5, fontweight="bold", color=theme["text"], zorder=3)
        ax.text(-0.6, y + 0.1, model, va="bottom", ha="right", fontsize=10.5, fontweight="bold", color=theme["text"])
        ax.text(-0.6, y + 0.06, how, va="top", ha="right", fontsize=8.5, color=theme["muted"])

    ax.axvline(RAM_GB, color=theme["text"], linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    ax.text(RAM_GB, count - 0.45, " RAM: 16 GB", va="bottom", ha="left", fontsize=9.5, color=theme["text"])
    ax.text(RAM_GB + 0.3, -0.75, "larger than memory →", va="center", ha="left", fontsize=9, color=theme["muted"])

    ax.set_xlim(0, 43)
    ax.set_ylim(-0.95, count - 0.1)
    ax.set_yticks([])
    ax.set_xticks(range(0, 31, 5))
    ax.set_xticklabels([f"{x} GB" for x in range(0, 31, 5)])
    fig.text(0.02, 0.95, "What flowllm runs on a 16 GB MacBook Air M5", fontsize=14, fontweight="bold", color=theme["text"])
    fig.text(0.02, 0.895, "Model size on disk, and what it measured. Every row is a measured run.",
             fontsize=9.5, color=theme["muted"])
    fig.subplots_adjust(left=0.27, right=0.98, top=0.83, bottom=0.08)
    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        draw(mode, OUT / f"glance_{mode}.png")
        print(OUT / f"glance_{mode}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
