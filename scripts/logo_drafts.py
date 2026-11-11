"""Ten drafts of the flowllm logo, as SVG, from one shared geometry.

usage: python scripts/logo_drafts.py [out_dir]

Writes v01.svg ... v10.svg (and PNGs through macOS Quick Look when
`qlmanage` is there). The mark is an italic F whose arms are fed by speed
lines at the same heights: layers streaming into the model. Text is set in
system fonts, so a chosen draft should have its text outlined before use.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

TEAL = "#2EC4B6"
TEAL_DIM = "#1F6F78"
INK = "#F2F5F6"
NIGHT = "#0B0F10"
PAPER = "#F7F6F2"
SANS = "'Avenir Next', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "Menlo, 'SF Mono', Monaco, monospace"
# Square, because Quick Look renders square thumbnails and cropped 3:2 ones.
# The drafts are laid out on 1200 x 800 and moved down to the middle.
W, H = 1200, 1200
LAYOUT_H = 800


def svg(body: str, background: str = NIGHT, defs: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f"<defs>{defs}</defs>\n"
        f'<rect width="{W}" height="{H}" fill="{background}"/>\n'
        f'<g transform="translate(0 {(H - LAYOUT_H) / 2})">{body}</g>\n</svg>\n'
    )


def italic_f(x: float, y: float, s: float, color: str, slant: float = -14) -> str:
    """The F: a stem and two arms with rounded ends, slanted. ``s`` scales a 200-unit glyph."""
    stem = f'<rect x="0" y="0" width="38" height="200" rx="7" fill="{color}"/>'
    top = f'<rect x="0" y="0" width="150" height="38" rx="19" fill="{color}"/>'
    mid = f'<rect x="0" y="82" width="112" height="36" rx="18" fill="{color}"/>'
    return f'<g transform="translate({x} {y}) scale({s}) skewX({slant})">{stem}{top}{mid}</g>'


def speed_lines(x_end: float, y: float, s: float, color: str, lengths=(120, 90, 60), opacity=(1, 0.75, 0.5)) -> str:
    """Three lines ending just left of the F, at the heights of its arms and its foot."""
    rows = (19, 100, 181)
    out = []
    for row, length, alpha in zip(rows, lengths, opacity):
        height = 16
        cy = y + row * s
        # The slant moves each arm left as it goes down; follow it.
        shift = (row * s) * 0.249
        out.append(
            f'<rect x="{x_end - shift - length * s}" y="{cy - height * s / 2}" width="{length * s}" '
            f'height="{height * s}" rx="{height * s / 2}" fill="{color}" opacity="{alpha}"/>'
        )
    return "".join(out)


def wordmark(x: float, y: float, size: float, color: str, family: str = SANS, weight: int = 600,
             anchor: str = "middle", spacing: float = 0, text: str = "flowllm") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" letter-spacing="{spacing}">{text}</text>'
    )


def mark(cx: float, top: float, s: float, f_color: str, line_color: str, **lines) -> str:
    """The F and its lines, centred on ``cx``."""
    width = (150 + 40) * s
    x = cx - width / 2 + 40 * s
    return speed_lines(x - 18 * s, top, s, line_color, **lines) + italic_f(x, top, s, f_color)


def v01() -> str:
    """The draft, refined: lines on the arms, one sans wordmark, teal lines."""
    return svg(mark(600, 210, 1.5, INK, TEAL) + wordmark(600, 640, 96, INK))


def v02() -> str:
    """Everything on one pixel grid, like the terminal banner."""
    cell = 20
    f_pixels = ["11111111", "11111111", "11", "1111111", "1111111", "11", "11", "11"]
    body = []
    ox, oy = 560, 170
    for row, pattern in enumerate(f_pixels):
        for col, bit in enumerate(pattern):
            if bit == "1":
                x = ox + col * cell - row * 4
                body.append(f'<rect x="{x}" y="{oy + row * cell}" width="{cell - 3}" height="{cell - 3}" fill="{INK}"/>')
    for row, length in ((0, 7), (3, 5), (7, 3)):
        for col in range(length):
            x = ox - 30 - (col + 1) * cell - row * 4
            body.append(f'<rect x="{x}" y="{oy + row * cell + 6}" width="{cell - 6}" height="{cell - 12}" '
                        f'fill="{TEAL}" opacity="{1 - col / (length + 1):.2f}"/>')
    body.append(wordmark(600, 600, 84, INK, family=MONO, weight=700, spacing=10))
    return svg("".join(body))


def v03() -> str:
    """Layers: the F cut into slices, each continued to the left as a fading line."""
    slices = []
    for index, top in enumerate(range(0, 200, 25)):
        width = 150 if top < 38 else 112 if 82 <= top < 118 else 38
        slices.append(f'<rect x="0" y="{top}" width="{width}" height="20" rx="3" fill="{INK}"/>')
        length = 70 + 25 * (index % 3)
        slices.append(f'<rect x="{-22 - length}" y="{top + 6}" width="{length}" height="8" rx="4" '
                      f'fill="{TEAL}" opacity="{0.95 - index * 0.08:.2f}"/>')
    group = f'<g transform="translate(620 205) scale(1.5) skewX(-14)">{"".join(slices)}</g>'
    return svg(group + wordmark(600, 640, 96, INK))


def v04() -> str:
    """App icon: the mark on a teal tile, for an avatar or favicon."""
    defs = (f'<linearGradient id="tile" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{TEAL}"/><stop offset="1" stop-color="{TEAL_DIM}"/></linearGradient>')
    tile = '<rect x="410" y="110" width="380" height="380" rx="88" fill="url(#tile)"/>'
    inner = mark(600, 205, 0.95, INK, INK, lengths=(90, 66, 42), opacity=(0.95, 0.7, 0.45))
    return svg(tile + f'<g transform="translate(22 0)">{inner}</g>' + wordmark(600, 640, 88, INK), defs=defs)


def v05() -> str:
    """Light: for white pages and print."""
    return svg(mark(600, 210, 1.5, "#0B0B0B", "#1A9C90") + wordmark(600, 640, 96, "#0B0B0B"), background=PAPER)


def v06() -> str:
    """Expert grid: the F lit in a grid of experts, the rest dim. Fetch only what fires."""
    cell, gap = 26, 8
    cols, rows = 12, 8
    f_cells = {(r, c) for r in range(rows) for c in range(4, 6)} | {(r, c) for r in range(0, 2) for c in range(4, 11)} | \
              {(r, c) for r in range(3, 5) for c in range(4, 9)}
    ox, oy = 600 - cols * (cell + gap) / 2, 130
    body = []
    for r in range(rows):
        for c in range(cols):
            x, y = ox + c * (cell + gap), oy + r * (cell + gap)
            if (r, c) in f_cells:
                body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="6" fill="{INK}"/>')
            else:
                fill = TEAL if c < 4 and r in (0, 1, 3, 4) and c >= 4 - (2 if r in (0, 1) else 1) - 1 else TEAL_DIM
                body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="6" fill="none" '
                            f'stroke="{fill}" stroke-width="2.5" opacity="0.8"/>')
    body.append(wordmark(600, 560, 92, INK))
    return svg("".join(body))


def v07() -> str:
    """Forward: the arms as chevrons pointing right."""
    s = 1.5
    x, y = 560, 210

    def chevron(top: float, length: float) -> str:
        h = 38 * s
        return (f'<path d="M {x} {y + top} h {length * s} l {h * 0.45} {h / 2} l {-h * 0.45} {h / 2} h {-length * s} z" '
                f'fill="{INK}"/>')

    stem = f'<rect x="{x}" y="{y}" width="{38 * s}" height="{200 * s}" fill="{INK}"/>'
    group = f'<g transform="skewX(-12) translate(60 0)">{stem}{chevron(0, 140)}{chevron(82 * s, 100)}</g>'
    return svg(speed_lines(x - 30, y, s, TEAL) + group + wordmark(600, 640, 96, INK))


def v08() -> str:
    """Wordmark only: the two l's are teal strokes, and three lines lead into the f."""
    body = [wordmark(548, 450, 150, INK, weight=600, anchor="end", text="flow")]
    # skewX(-8) moves a stroke left by y * tan(8 deg): about 55 at this height.
    for x in (628, 672):
        body.append(f'<rect x="{x}" y="{338}" width="24" height="112" rx="12" fill="{TEAL}" transform="skewX(-8)"/>')
    body.append(wordmark(660, 450, 150, INK, weight=600, anchor="start", text="m"))
    for index, length in enumerate((120, 90, 60)):
        body.append(f'<rect x="{200 - length}" y="{352 + index * 34}" width="{length}" height="12" rx="6" '
                    f'fill="{TEAL}" opacity="{1 - index * 0.25}"/>')
    return svg("".join(body))


def v09() -> str:
    """Wide lockup for a README banner: mark left, name and tagline right."""
    body = mark(330, 290, 1.1, INK, TEAL)
    body += wordmark(470, 410, 110, INK, anchor="start")
    body += wordmark(474, 478, 38, "#8AA0A6", weight=500, anchor="start", text="open models, ordinary hardware")
    return svg(body)


def v10() -> str:
    """Neon outline: the F drawn in teal light, crisp core, soft glow."""
    defs = ('<filter id="glow" x="-30%" y="-30%" width="160%" height="160%">'
            '<feGaussianBlur stdDeviation="9" result="blur"/>'
            '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>')
    s = 1.5
    x, y = 600, 210
    outline = "M 0 0 H 150 V 38 H 38 V 82 H 112 V 118 H 38 V 200 H 0 Z"
    f_outline = (f'<g transform="translate({x - 60} {y}) scale({s}) skewX(-14)" fill="none" stroke="{TEAL}" '
                 f'stroke-width="5" stroke-linejoin="round" filter="url(#glow)"><path d="{outline}"/></g>')
    lines = speed_lines(x - 60 - 18 * s, y, s, TEAL, opacity=(0.9, 0.6, 0.35))
    return svg(lines + f_outline + wordmark(600, 640, 96, INK, family=MONO, weight=500, spacing=6), defs=defs)


DRAFTS = (v01, v02, v03, v04, v05, v06, v07, v08, v09, v10)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "assets/logo/drafts")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, draft in enumerate(DRAFTS, start=1):
        path = out / f"v{number:02d}.svg"
        path.write_text(draft(), encoding="utf-8")
        paths.append(path)
    if shutil.which("qlmanage"):
        subprocess.run(["qlmanage", "-t", "-s", str(W), "-o", str(out), *map(str, paths)], capture_output=True)
        for path in paths:
            rendered = out / (path.name + ".png")
            if rendered.exists():
                rendered.replace(path.with_suffix(".png"))
    print(f"wrote {len(paths)} drafts to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
