"""Whether a bot's newest rating against its anchors (`nitro.strength`, strength.json) is clearly below its
best one. Held against the best, a slide of a little at every check shows; held against the last check only,
it never does. No PyTorch here."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from nitro import strength


@dataclass(frozen=True)
class Check:
    steps: int
    value: float  # a rating
    error: float  # its standard error


@dataclass(frozen=True)
class Drop:
    best: Check
    now: Check


def fall(checks: Sequence[Check]) -> Drop | None:
    """The newest of `checks` against the best before it, when it is lower by more than luck explains. The
    best of many checks is partly lucky itself, so the bar rises with their number: a bot that stays as good
    is called out in at most 2.5% of its checks, however many there are."""
    if len(checks) < 2:
        return None
    *earlier, now = checks
    best = max(earlier, key=lambda check: check.value)
    spread = math.hypot(best.error, now.error)
    bar = NormalDist().inv_cdf(1 - 0.025 / len(earlier))
    return Drop(best, now) if spread > 0 and best.value - now.value > bar * spread else None


def rating_drop(root: Path) -> Drop | None:
    """The drop of its ratings against its own anchors, those on the newest rating's scale only, when the
    newest is clearly below the best."""
    checks = []
    for rating in strength.one_scale(strength.read(root / strength.FILE))["ratings"]:
        try:
            error = (float(rating["high"]) - float(rating["low"])) / (2 * 1.959964)
            checks.append(Check(int(rating["agent_steps"]), float(rating["rating"]), error))
        except (KeyError, TypeError, ValueError):
            continue
    return fall(checks)
