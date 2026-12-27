"""What a bot that started from nothing does by now, in plain words, and what it learns next: read from the
measurements of its own training (metrics.csv), its first minutes beside its newest."""

from __future__ import annotations

import math
from typing import Any

from nitro.dashboard import bots
from nitro.runs import RunFolder

TOUCHES, SHOTS = "touches_per_minute", "shots_per_minute"
NEWEST = 20  # updates averaged: one alone jumps about
FIRST = 5
FIRST_BYTES = 256 * 1024
# A driver at random touches the ball 0.3 to 0.7 times a minute; one that goes for it more than FINDS times.
STARTS, FINDS = 2.0, 10.0
SHOOTS = 1.0
# Agent steps after which the small 1v1 starters measured here went for the ball (12-27: 2.1 and 2.9 million).
FOUND_AT = (2_000_000, 4_000_000)
# One that touches the ball as little after this many agent steps is not new: something else is wrong with it.
NEW = 20_000_000


def said(touches: float, shots: float) -> tuple[str, str]:
    """What a bot with these numbers does, and what comes next."""
    if touches < STARTS:
        return "It drives at random, like every new bot.", "Next it finds the ball."
    if touches < FINDS:
        return "It starts to find the ball.", "Next it drives to the ball on purpose."
    if shots < SHOOTS:
        return "It goes for the ball.", "Next it learns to hit the ball at the goal."
    return (
        "It goes for the ball and shoots at the goal.",
        "From here it gets surer, faster and harder to beat.",
    )


def _mean(rows: list[list[str]], at: int) -> float:
    values = [v for row in rows if len(row) > at and (v := bots.number(row[at])) is not None]
    return sum(values) / len(values) if values else math.nan


def _first_rows(folder: RunFolder) -> list[list[str]]:
    """The first rows of the file, without its header."""
    with folder.metrics.open("rb") as handle:
        lines = handle.read(FIRST_BYTES).split(b"\n")[1 : FIRST + 1]
    return [line.decode("utf-8", "replace").strip().split(",") for line in lines if line.strip()]


def view(folder: RunFolder, speed: float) -> dict[str, Any] | None:
    """For the bot's page: what it does (`now`), whether it goes for the ball (`finds`), what comes `next`,
    its touches and shots a minute at first and now, and in how many minutes it usually finds the ball at
    `speed` steps a second (None once it has, or when that cannot be said). None until it has trained a few
    updates."""
    header, rows = bots.ends(folder).header, bots.newest_rows(folder, NEWEST)
    if len(rows) < FIRST or not {TOUCHES, SHOTS, "agent_steps"} <= set(header):
        return None
    touches_at, shots_at = header.index(TOUCHES), header.index(SHOTS)
    touches, shots = _mean(rows, touches_at), _mean(rows, shots_at)
    try:
        first = _first_rows(folder)
        steps = float(rows[-1][header.index("agent_steps")])
    except (OSError, ValueError):
        return None
    was = (_mean(first, touches_at), _mean(first, shots_at))
    if not all(math.isfinite(v) for v in (touches, shots, *was, steps)):
        return None
    if touches < STARTS and steps > NEW:
        return None
    now, after = said(touches, shots)
    minutes = None
    if touches < FINDS and speed > 0 and steps < FOUND_AT[1]:
        minutes = [max(1, round((at - steps) / speed / 60)) if at > steps else 1 for at in FOUND_AT]
    return {
        "now": now,
        "next": after,
        "finds": touches >= FINDS,
        "minutes": minutes,
        "touches": [abs(round(was[0], 1)), abs(round(touches, 1))],
        "shots": [abs(round(was[1], 2)), abs(round(shots, 2))],
    }
