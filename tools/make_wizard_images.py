"""Makes NitroLearn-Setup.exe's pictures (installer/NitroLearn.iss) from the brand's drawings:

    installer/wizard-<scale>.png        the dark side panel of the Welcome and Finish pages: the logo
                                        (brand/logo.svg), two orange stripes, "NitroLearn" and "by Raze"
                                        (164 x 314 at 100%)
    installer/wizard-small-<scale>.png  the app icon (brand/icon.svg) at the top right of the other pages
                                        (55 x 55 at 100%)

for each display scale Inno Setup picks from (100% to 250%).

    python tools/make_wizard_images.py        (needs Pillow: pip install pillow)

The shapes are drawn from the numbers in the SVG files (a 48-unit square), four times larger than wanted and
then scaled down, so the edges are smooth; the text uses the dashboard's own Archivo font.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "python" / "nitro" / "brand"
OUT = ROOT / "installer"
SCALES = (100, 125, 150, 200, 250)
PANEL = (164, 314)  # Inno Setup's modern wizard image at 100%
SMALL = 55
SUPER = 4  # drawn this many times larger, then scaled down
DARK = "#080A0D"
ORANGE = "#FF6329"
EMBER = "#6B2A12"
LIGHT = "#F8F9FA"


def shapes(svg: str) -> dict[str, Any]:
    """The mark's polygons and colour, and its plate (colour and corner radius) or None, read from the SVG so
    the pictures follow it. A mark of anything but straight lines is refused."""
    path = re.search(r'<path d="([^"]+)" fill="([^"]+)"', svg)
    if path is None or re.search(r"[^MLZz\d\s.,-]", path[1]):
        raise SystemExit("the drawing does not have the shapes this script draws")
    numbers = [[float(n) for n in re.findall(r"-?[\d.]+", part)] for part in re.split(r"[zZ]", path[1])]
    plate = re.search(r'<rect width="48" height="48" rx="([\d.]+)" fill="([^"]+)"', svg)
    return {
        "mark": [list(zip(n[::2], n[1::2], strict=True)) for n in numbers if n],
        "fill": path[2],
        "plate": (plate[2], float(plate[1])) if plate else None,
    }


def draw_mark(draw: Any, left: float, top: float, size: float, drawing: dict[str, Any]) -> None:
    """The drawing in a `size` square at (left, top)."""
    unit = size / 48
    if drawing["plate"]:
        colour, radius = drawing["plate"]
        box = (left, top, left + size - 1, top + size - 1)
        draw.rounded_rectangle(box, radius * unit, fill=colour)
    for points in drawing["mark"]:
        draw.polygon([(left + x * unit, top + y * unit) for x, y in points], fill=drawing["fill"])


def panel(scale: int, logo: dict[str, Any]) -> Any:
    from PIL import Image, ImageDraw, ImageFont

    k = scale / 100 * SUPER
    width, height = round(PANEL[0] * k), round(PANEL[1] * k)
    image = Image.new("RGB", (width, height), DARK)
    draw = ImageDraw.Draw(image)
    draw_mark(draw, 15 * k, 34 * k, 62 * k, logo)
    for offset, colour in ((0, ORANGE), (24, EMBER)):  # two stripes rising to the right
        y = (182 + offset) * k
        draw.polygon(
            [(8 * k, y), (PANEL[0] * k, y - 84 * k), (PANEL[0] * k, y - 68 * k), (16 * k, y + 15 * k)],
            fill=colour,
        )
    font = BRAND / "fonts" / "Archivo.woff2"
    name = ImageFont.truetype(str(font), round(25 * k))
    by = ImageFont.truetype(str(font), round(13 * k))
    draw.text((15 * k, 252 * k), "NitroLearn", font=name, fill=LIGHT, anchor="ls")
    draw.text((16 * k, 276 * k), "by Raze", font=by, fill=ORANGE, anchor="ls")
    return image.resize(
        (round(PANEL[0] * scale / 100), round(PANEL[1] * scale / 100)), Image.Resampling.LANCZOS
    )


def small(scale: int, icon: dict[str, Any]) -> Any:
    from PIL import Image, ImageDraw

    n = round(SMALL * scale / 100)
    image = Image.new("RGBA", (n * SUPER, n * SUPER), (0, 0, 0, 0))
    draw_mark(ImageDraw.Draw(image), 0, 0, n * SUPER, icon)
    return image.resize((n, n), Image.Resampling.LANCZOS)


def main() -> int:
    logo, icon = (shapes((BRAND / name).read_text(encoding="utf-8")) for name in ("logo.svg", "icon.svg"))
    for scale in SCALES:
        for name, image in (("wizard", panel(scale, logo)), ("wizard-small", small(scale, icon))):
            file = OUT / f"{name}-{scale}.png"
            image.save(file, optimize=True)
            print(file, image.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
