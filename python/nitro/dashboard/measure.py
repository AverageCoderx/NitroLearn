"""What the bot's page shows of its measuring (`nitro measure`): whether it is getting better, its strength
over its saves, its goals against the scripted players and the drills, each beside the check before it. Free
of PyTorch."""

from __future__ import annotations

import math
from typing import Any

from nitro import measured, skill_words
from nitro.dashboard import coach
from nitro.runs import RunFolder


def view(folder: RunFolder) -> dict[str, Any]:
    """`measured`: whether `nitro measure` has run; then `steps` and `at` of the last time, `behind`: how
    many steps it trained since, `verdict`, `points`, `scripted` and `drills` (lone skill checks count);
    `matches`, played one at a time."""
    lines = [line for line in measured.read(folder.root) if line.get("kickoffs")]
    saves = folder.complete_checkpoints()
    drills = _drills(coach.read_skills(folder.root / "skills.csv"))
    if not lines:
        return {"measured": False, "drills": drills, "matches": matches(folder)}
    steps = max(line["steps"] for line in lines)
    mine = [line for line in lines if line["steps"] == steps]
    points = measured.strength(lines)
    scripted = {line["script"]: line for line in mine if line["script"]}
    return {
        "measured": True,
        "steps": steps,
        "at": mine[-1]["at"],
        "behind": max(0, int(saves[-1].name) - steps) if saves else 0,
        "verdict": measured.verdict(points),
        "points": points,
        "scripted": [
            {key: line[key] for key in ("script", "share", "low", "high", "won", "lost")}
            for line in scripted.values()
        ],
        "drills": drills,
        "matches": matches(folder),
    }


def matches(folder: RunFolder, most: int = 5) -> list[dict[str, Any]]:
    """The newest matches played one at a time (`nitro eval`), newest first."""
    own = [line for line in measured.read(folder.root) if line["kind"] == "eval" and not line.get("kickoffs")]
    return [
        {
            key: line.get(key)
            for key in ("at", "steps", "against", "share", "low", "high", "points", "seconds")
        }
        for line in reversed(own[-most:])
    ]


def took(folder: RunFolder) -> float | None:
    """How long measuring this bot took the last time, in seconds."""
    return measured.last_took(folder.root)


def _drills(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Each drill's newest score beside the one before it, at another save."""
    found = []
    for task, skill in coach.SKILLS.items():
        by_save: dict[int, dict[str, str]] = {}
        for row in rows:
            if row.get("task") == task and _score(row) is not None and coach._steps(row) >= 0:
                by_save[coach._steps(row)] = row
        if not by_save:
            continue
        order = sorted(by_save)
        now = by_save[order[-1]]
        value, metric = _score(now), now.get("metric", "")
        assert value is not None
        bar = float(now.get("bar") or "nan")
        shown = skill_words.beside(metric, value, bar)
        one: dict[str, Any] = {
            "task": task,
            "name": skill.label,
            "what": skill_words.MEASURES.get(metric, ""),
            "steps": order[-1],
            "now": shown[0],
            "has": now.get("above_bar", "").strip().lower() == "true",
            "bar": shown[1],
            "lower": not skill.higher_is_better,
            "values": [_score(by_save[steps]) for steps in order[-12:]],
        }
        if len(order) > 1 and (was := _score(by_save[order[-2]])) is not None:
            gain = value - was if skill.higher_is_better else was - value
            one["was"] = skill_words.number(metric, was)
            one["better"] = None if abs(gain) < skill.smallest_difference else gain > 0
        found.append(one)
    return found


def _score(row: dict[str, str]) -> float | None:
    try:
        value = float(row.get("value") or "nan")
    except ValueError:
        return None
    return value if math.isfinite(value) else None
