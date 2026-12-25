"""Draws the bots' emblems: tools/draw_emblems.json (each as we drew it, in straight lines) -> the app's
python/nitro/dashboard/emblems/marks.json, leaned like the logo, fitted, and with its gaps cut.

    pip install shapely
    python tools/draw_emblems.py            (--check: only says whether marks.json is what this would write)

The order in the source is the order they are handed out to bots. Never rename a key: the bots keep it.

An emblem is drawn upright on about 100 x 100, y down:
  a / b     its first part (the bot's main colour) and its second: polygons "x,y x,y ...", joined. A first "~"
            adds its mirror image about x = 50, "/n " turns it n times about 50,50, "@d " turns it d degrees.
  ha / hb   holes.        ca / cb   lines cut through a part, one gap wide.
  top       the part on top where they overlap, "a" unless said; the other is trimmed one gap away.
            "none": they only touch, and each gives half the gap.  "free": the gaps are drawn already.
  gap       its own gap width (6).       mitre   how far a gap may run past a sharp corner (5).
  lean      false: drawn as it should look already.       turn   turned by these degrees instead of leaned."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

SOURCE = Path(__file__).with_suffix(".json")
MARKS = Path(__file__).parents[1] / "python" / "nitro" / "dashboard" / "emblems" / "marks.json"
LEAN = 0.394  # the logo's N
WIDE, HIGH = 98, 92  # the box every emblem fills, in the middle of 100 x 100
GAP = 6.0


def shapes(texts: list[str], line: bool) -> Any:
    """The union of a part's polygons (or cut lines)."""
    out = []
    for text in texts:
        turns, both, angle = 1, False, 0.0
        if text[0] == "@":
            head, text = text.split(" ", 1)
            angle = float(head[1:])
        if text[0] == "/":
            head, text = text.split(" ", 1)
            turns = int(head[1:])
        if text[0] == "~":
            text, both = text[1:], True
        points = [tuple(float(n) for n in point.split(",")) for point in text.split()]
        shape = LineString(points) if line else Polygon(points)
        if not shape.is_valid:
            raise SystemExit(f"crossed lines: {text}")
        for k in range(turns):
            turned = affinity.rotate(shape, angle + 360 * k / turns, origin=(50, 50))
            out.append(turned)
            if both:
                out.append(affinity.affine_transform(turned, [-1, 0, 0, 1, 100, 0]))
    return unary_union(out)


def mitred(shape: Any, by: float, limit: float = 5) -> Any:
    return shape.buffer(by, join_style="mitre", mitre_limit=limit)


def clean(shape: Any) -> Any:
    """Without the slivers and nicks the trimming can leave."""
    return shape.intersection(mitred(mitred(shape, -0.9, 20), 1, 20)).simplify(0.2).buffer(0)


def fitted(first: Any, second: Any, *others: Any) -> list[Any]:
    """All of them moved and scaled so that the two parts fill the box."""
    x0, y0, x1, y1 = unary_union([first, second]).bounds
    s = min(WIDE / (x1 - x0), HIGH / (y1 - y0))
    move = [s, 0, 0, s, 50 - s * (x0 + x1) / 2, 50 - s * (y0 + y1) / 2]
    return [affinity.affine_transform(shape, move) for shape in (first, second, *others)]


def path(shape: Any) -> str:
    out = ""
    parts = [p for p in getattr(shape, "geoms", [shape]) if isinstance(p, Polygon) and p.area > 4]
    for part in sorted(parts, key=lambda p: p.bounds):
        turned = orient(part)
        for ring in (turned.exterior, *turned.interiors):
            points = [(round(x, 1), round(y, 1)) for x, y in ring.coords[:-1]]
            out += "M" + "L".join(f"{x:g} {y:g}" for x, y in points) + "Z"
    return out


def draw(mark: dict[str, Any]) -> tuple[str, str]:
    """The two parts of one emblem as SVG paths."""
    turn, lean = mark.get("turn", 0), LEAN if mark.get("lean", True) else 0

    def part(key: str, line: bool = False) -> Any:
        shape = shapes(mark.get(key, []), line)
        leaned = shape if turn else affinity.affine_transform(shape, [1, -lean, 0, 1, 0, 0])
        return affinity.rotate(leaned, turn, origin=(50, 50))

    a, b, holes_a, holes_b, cuts_a, cuts_b = fitted(
        part("a"), part("b"), part("ha"), part("hb"), part("ca", True), part("cb", True)
    )
    gap, top = mark.get("gap", GAP), mark.get("top", "a")
    if top == "none":
        a, b = a.difference(mitred(b, gap / 2)), b.difference(mitred(a, gap / 2))
    elif top == "b":
        a = a.difference(mitred(b, gap, mark.get("mitre", 5)))
    elif top == "a":
        b = b.difference(mitred(a, gap, mark.get("mitre", 5)))
    if not cuts_a.is_empty:
        a = a.difference(cuts_a.buffer(gap / 2, cap_style="flat", join_style="mitre"))
    if not cuts_b.is_empty:
        b = b.difference(cuts_b.buffer(gap / 2, cap_style="flat", join_style="mitre"))
    # Trimming can take an edge off: fitted once more, so every emblem fills its box.
    a, b = fitted(clean(a.difference(holes_a)), clean(b.difference(holes_b)))
    return path(a), path(b)


def written() -> str:
    """marks.json as the source makes it."""
    out = []
    for mark in json.loads(SOURCE.read_text(encoding="utf-8")):
        a, b = draw(mark)
        if not a or not b:
            raise SystemExit(f"{mark['key']}: a part is empty")
        out.append({"key": mark["key"], "name": mark["name"], "a": a, "b": b})
    if len({mark["key"] for mark in out}) != len(out):
        raise SystemExit("two emblems have the same key")
    return "[\n" + ",\n".join(json.dumps(mark) for mark in out) + "\n]\n"


if __name__ == "__main__":
    text = written()
    if "--check" in sys.argv[1:]:
        same = MARKS.read_text(encoding="utf-8") == text
        print("marks.json is up to date" if same else "marks.json is not what tools/draw_emblems.json makes")
        raise SystemExit(not same)
    MARKS.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(json.loads(text))} emblems, {len(text)} characters: {MARKS}")
