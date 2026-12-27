"""Everything measured of a bot, in one file of its folder (`measured.jsonl`, a line a result), and what it
says: is the bot getting better? Free of PyTorch: the dashboard reads it. `nitro measure` (`nitro.measuring`)
and `nitro eval` write it. What the bot did against the scripted players is in gauntlet.json, the drills'
results in skills.csv.

A line: `at` (seconds), `steps` (the save that played), `kind` (`eval` or `gauntlet`), who it was `against` in
words, `against_steps` (its own older save; else null), `script` (a scripted player; else ""), the goals `won`
and `lost`, `points` played, and its `share` of the goals with the 95% range `low` to `high` (null without a
goal). `kickoffs`: the match was played from kick-offs only, as `nitro measure` plays: only those go into the
strength chart. `seconds`: how long it took, where that is known."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from nitro import gauntlet_card, ladder

FILE = "measured.jsonl"
SURE = 0.95  # how sure a comparison of two saves must be before it is called better or worse
FAR = 0.8  # the answer goes by the newest save with at most this share of the steps trained since
_Z95 = 1.959964


def wilson(won: int, lost: int) -> tuple[float | None, float | None, float | None]:
    """The share of the goals and its 95% range (as `nitro.eval.wilson`); None without a goal."""
    goals = won + lost
    if not goals:
        return None, None, None
    share, square = won / goals, _Z95**2
    middle = (share + square / (2 * goals)) / (1 + square / goals)
    half = _Z95 * math.sqrt(share * (1 - share) / goals + square / (4 * goals**2)) / (1 + square / goals)
    return share, max(0.0, middle - half), min(1.0, middle + half)


def match(
    steps: int,
    won: int,
    lost: int,
    points: int,
    against: str,
    *,
    against_steps: int | None = None,
    script: str = "",
    kickoffs: bool = False,
    seconds: float | None = None,
) -> dict[str, Any]:
    """The line of a match the save at `steps` played."""
    share, low, high = wilson(won, lost)
    return {
        "at": time.time(),
        "steps": steps,
        "kind": "eval",
        "against": against,
        "against_steps": against_steps,
        "script": script,
        "won": won,
        "lost": lost,
        "points": points,
        "share": share,
        "low": low,
        "high": high,
        "kickoffs": kickoffs,
        "seconds": seconds,
    }


def append(root: Path, *lines: dict[str, Any]) -> None:
    with (root / FILE).open("a", encoding="utf-8", newline="\n") as file:
        file.write("".join(json.dumps(line, allow_nan=False) + "\n" for line in lines))


def read(root: Path) -> list[dict[str, Any]]:
    """Every result, oldest first, those against the scripted players from the bot's report cards
    (`nitro.gauntlet_card`); one that does not read is left out."""
    try:
        text = (root / FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        text = ""
    found = _cards(root)
    for line in text.splitlines():
        try:
            one = json.loads(line)
            if isinstance(one["steps"], int) and one["kind"] in ("eval", "gauntlet"):
                found.append({**one, "at": float(one["at"])})
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda one: one["at"])


def last_took(root: Path) -> float | None:
    """The seconds the last whole measuring took (its last line, of the kind `took`)."""
    seconds = None
    try:
        for line in (root / FILE).read_text(encoding="utf-8").splitlines():
            if '"took"' in line:
                seconds = float(json.loads(line)["seconds"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return seconds


def _cards(root: Path) -> list[dict[str, Any]]:
    found = []
    for card in gauntlet_card.read_report(root / gauntlet_card.REPORT):
        for played in card.get("lines", []):
            try:
                name, goals = str(played["opponent"]), (int(played["won"]), int(played["lost"]))
                script = name if name in ladder.SCRIPTS else ""
                line = match(int(card["agent_steps"]), *goals, int(played["points"]), name, script=script)
                at = time.mktime(time.strptime(card["when"], "%Y-%m-%d %H:%M"))
                found.append({**line, "at": at, "kind": "gauntlet", "kickoffs": True})
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
    return found


def saves(lines: list[dict[str, Any]]) -> list[int]:
    """The saves measured by `nitro measure`, oldest first."""
    return sorted({one["steps"] for one in lines if one.get("kickoffs")})


def strength(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The saves on one scale: the scripted chaser is 0 and 400 more means ten goals for every one, as on the
    ladder: {steps, at (None: it only played as a yardstick), rating, low, high, passed}, oldest first. The
    range is against the bot's other saves; `passed`: how sure (0 to 1) it is that the newest measured save is
    stronger."""
    table = ladder.Ladder()
    when: dict[int, float] = {}
    for one in lines:
        if not one.get("kickoffs"):
            continue
        mine = ladder.Entry(str(one["steps"]), "save", run="bot", steps=one["steps"], team_size=1)
        if one["script"]:
            other = ladder.Entry(one["script"], "scripted", script=one["script"])
        elif one["against_steps"] is not None:
            at = one["against_steps"]
            other = ladder.Entry(str(at), "save", run="bot", steps=at, team_size=1)
        else:
            continue
        for entry in (mine, other):
            if entry.name not in table.names():
                table.add(entry)
        draws = max(0, one["points"] - one["won"] - one["lost"])
        table.matches.append(ladder.Match(mine.name, other.name, one["won"], one["lost"], draws, 0))
        when[one["steps"]] = one["at"]
    fitted = ladder.fit_with_covariance(table)
    places = ladder.rate(table, fitted=fitted).places
    by_name = {s.name: s for s in fitted[0] if s.rating is not None}
    points: list[dict[str, Any]] = []
    for name, stood in by_name.items():
        if not name.isdigit():
            continue
        place = places.get(name)
        points.append(
            {
                "steps": int(name),
                "at": when.get(int(name)),
                "rating": round(stood.rating or 0.0),
                "low": round(place.low) if place and place.low is not None else None,
                "high": round(place.high) if place and place.high is not None else None,
            }
        )
    points.sort(key=lambda point: point["steps"])
    newest = max(when, default=None)
    if newest is not None and str(newest) in by_name:
        for point in points:
            if point["steps"] < newest:  # how sure the newest is stronger than this one
                point["passed"] = ladder.ahead_chance(
                    by_name[str(newest)], by_name[str(point["steps"])], fitted[1]
                )
    return points


def verdict(points: list[dict[str, Any]]) -> dict[str, Any]:
    """Whether the newest measured save got better, in words: `better` True, False or None (no clear
    change, or nothing to compare with). It goes by the newest save with a good part of the training (`FAR`)
    still ahead of it: one of a few minutes ago is always too close to call. That one is said after it."""
    earlier = [p for p in points if p.get("passed") is not None]
    if not earlier:
        text = (
            "Measure it again after more training: it then plays against this save, and the answer is here."
        )
        return {"better": None, "headline": "Measured for the first time", "text": text}
    newest, last = points[-1]["steps"], earlier[-1]
    far = next((p for p in reversed(earlier) if p["steps"] <= FAR * newest), earlier[0])

    def at(point: dict[str, Any]) -> str:
        return f"at {ladder.steps_words(point['steps'])} steps"

    stronger = [p for p in earlier if p["passed"] >= SURE]
    if last["passed"] <= 1 - SURE or far["passed"] <= 1 - SURE:
        worse = last if last["passed"] <= 1 - SURE else far
        text = f"It is clearly weaker than {at(worse)}. "
        text += "Look at what changed since then, or go back to an earlier save."
        if stronger:
            text += f" It is still clearly stronger than {at(stronger[-1])}."
        return {"better": False, "headline": "No, it got worse", "text": text}
    if last["passed"] >= SURE or far["passed"] >= SURE:
        than = last if last["passed"] >= SURE else far
        text = f"It is clearly stronger than {at(than)}."
        if than is not last:
            text += f" Since {at(last)[3:]} there is no clear change yet."
        return {"better": True, "headline": "Yes, it is getting better", "text": text}
    text = f"Since {at(far)[3:]} there is no clear change: the difference is small enough to be luck."
    if stronger:
        text += f" It is clearly stronger than {at(stronger[-1])}."
    return {"better": None, "headline": "No clear change lately", "text": text}
