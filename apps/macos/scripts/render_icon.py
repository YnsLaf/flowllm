"""A neutral Dock icon. Not the flowllm mark.

The mark is intentionally absent. This draws a grey rounded square so the
app has an icon until the real one is chosen. Run from apps/macos.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

SIZES = {
    "icon_16x16.png": 16,
    "icon_16x16@2x.png": 32,
    "icon_32x32.png": 32,
    "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128,
    "icon_128x128@2x.png": 256,
    "icon_256x256.png": 256,
    "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512,
    "icon_512x512@2x.png": 1024,
}


def pixel(size: int, x: int, y: int) -> tuple[int, int, int, int]:
    inset = size * 0.18
    radius = size * 0.22
    if x < inset or y < inset or x >= size - inset or y >= size - inset:
        return (0, 0, 0, 0)
    left = inset
    top = inset
    right = size - inset
    bottom = size - inset
    # Circular corners, so the squircle mask does not clip a hard square.
    for cx, cy in (
        (left + radius, top + radius),
        (right - radius, top + radius),
        (left + radius, bottom - radius),
        (right - radius, bottom - radius),
    ):
        if (x < cx if cx < size / 2 else x > cx) and (y < cy if cy < size / 2 else y > cy):
            if (x - cx) ** 2 + (y - cy) ** 2 > radius ** 2:
                return (0, 0, 0, 0)
    edge = min(x - left, y - top, right - x, bottom - y)
    if edge < size * 0.015:
        return (120, 120, 128, 255)
    return (232, 232, 236, 255)


def png(size: int) -> bytes:
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        for x in range(size):
            raw.extend(pixel(size, x, y))
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "Resources" / "AppIcon.iconset"
    out.mkdir(parents=True, exist_ok=True)
    for name, size in SIZES.items():
        (out / name).write_bytes(png(size))


if __name__ == "__main__":
    main()
