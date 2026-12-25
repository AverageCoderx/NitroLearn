"""NitroLearn's look, shared by the dashboard and the match viewer: the logo, the credit line and the fonts
(Archivo and JetBrains Mono, SIL Open Font License 1.1: `fonts/LICENSES.txt`), embedded into a page so it
works offline."""

from __future__ import annotations

import base64
from pathlib import Path

HERE = Path(__file__).parent
FONTS = HERE / "fonts"
NAME = "NitroLearn"
CREDIT = "by Raze"
# family, file, style, weights, widths (a variable font covers the whole range)
_FACES = (
    ("Archivo", "Archivo.woff2", "normal", "100 900", "62% 125%"),
    ("Archivo", "Archivo-Italic.woff2", "italic", "100 900", "62% 125%"),
    ("JetBrains Mono", "JetBrainsMono.woff2", "normal", "400 700", ""),
)


def logo() -> str:
    """The mark as SVG text (the slanted N, as on the website), without a plate: for a page's own band."""
    return (HERE / "logo.svg").read_text(encoding="utf-8").strip()


def favicon() -> str:
    """The `<link>` that gives a page its browser-tab icon, with the icon inside it."""
    svg = (HERE / "icon-small.svg").read_bytes().strip()
    return (
        '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,'
        f'{base64.b64encode(svg).decode("ascii")}">'
    )


def font_faces(*names: str) -> str:
    """The @font-face rules of the brand fonts, with the font files inside; only those of the files `names`
    (`Archivo`, `Archivo-Italic`, `JetBrainsMono`), when named."""
    rules = []
    for family, file, style, weights, widths in _FACES:
        if names and Path(file).stem not in names:
            continue
        data = base64.b64encode((FONTS / file).read_bytes()).decode("ascii")
        stretch = f"font-stretch: {widths}; " if widths else ""
        rules.append(
            f"@font-face {{ font-family: '{family}'; font-style: {style}; font-weight: {weights}; {stretch}"
            f"font-display: swap; src: url(data:font/woff2;base64,{data}) format('woff2'); }}"
        )
    return "\n".join(rules)
