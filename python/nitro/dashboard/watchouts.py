"""What a bot's page warns about: this PC holding its training back (`nitro.pc_notices`), play clearly
below its own best (`nitro.decline`) and signs of farming (`nitro.farming`), in plain words.
Warnings only: nothing here stops or changes the bot, or goes back to a save."""

from __future__ import annotations

import time
from typing import Any

from nitro import decline, ending, farming, pc_notices
from nitro.dashboard import bots, describe
from nitro.runs import RunFolder


def view(folder: RunFolder) -> list[dict[str, str]]:
    """{"id" (the same while it is about the same check or stretch), "kind", "title", "text", "advice"} each,
    and "setting" for one a setting helps with."""
    out = [
        {
            "id": f"{kind}:{one['at']:.0f}",
            "kind": kind,
            "title": one["title"],
            "text": one["text"],
            "advice": "",
        }
        for kind, one in ending.mishaps(folder.root).items()
    ]
    if (held := _held_back(folder)) is not None:
        out.append(held)
    saves = {int(p.name) for p in folder.complete_checkpoints()}
    if (rated := decline.rating_drop(folder.root)) is not None:
        now, best = rated.now, rated.best
        said = (
            f"Its strength rating against its own anchors was {now.value:.0f} at {_steps(now)}; its best was "
            f"{best.value:.0f}, at {_steps(best)}."
        )
        out.append(_worse("rating", rated, said, saves))
    blocks = farming.read(folder.root, bots.newest(folder).get("agent_steps", float("inf")))
    if (found := farming.find(blocks)) is not None:
        out.append(_farming(found))
    return out


# How long a slowdown stays on the page: it is said once, and the PC may be free again.
SLOW_SHOWN = 30 * 60
_PC = {
    "memory": {
        "title": "The graphics card's memory is nearly full",
        "text": "When it runs out, training gets very slow.",
        "advice": "Close games and browsers. If it stays full, lower Games played at once.",
        "setting": "env.num_arenas",
    },
    "out_of_memory": {
        "title": "The graphics card ran out of memory",
        "text": "Training goes on in smaller steps, which changes how the bot learns a little.",
        "advice": "To stop that, stop training, lower Games played at once and start again.",
        "setting": "env.num_arenas",
    },
    "slow": {
        "title": "Training got much slower",
        "text": "It runs at less than half its usual speed.",
        "advice": "Is a game or another program using this PC? Close it and training speeds up again.",
    },
}


def _held_back(folder: RunFolder) -> dict[str, str] | None:
    """The newest warning about this PC from the training going on now."""
    kept = pc_notices.read(folder.root)
    if not kept or (now := bots.running(folder)) is None:
        return None
    for notice in reversed(kept):
        at, kind = float(notice["at"]), str(notice["kind"])
        if at < now["started"] or kind not in _PC or (kind == "slow" and time.time() - at > SLOW_SHOWN):
            continue
        return {"id": f"{kind}:{at:.0f}", "kind": kind, **_PC[kind]}
    return None


def _farming(found: dict[str, Any]) -> dict[str, str]:
    (long_old, long_new), (goal_old, goal_new) = found["seconds"], found["goal"]
    rising = "; ".join(f"{describe.label(name)} {was:.0%} -> {now:.0%}" for name, was, now in found["rising"])
    return {
        "id": f"farming:{found['to'] // farming.REPEAT}",
        "kind": "farming",
        "title": "It may be collecting rewards instead of scoring",
        "text": (
            f"From {bots._short(found['from'])} to {bots._short(found['to'])} steps its games went from "
            f"{long_old:.0f} s to {long_new:.0f} s, and the goal's share of its pay from {goal_old:.0%} to "
            f"{goal_new:.0%}." + (f" Rising most: {rising}." if rising else "")
        ),
        "advice": (
            "Watch it play. If it plays for those rewards and not for goals, lower their weight (Rewards "
            "tab), or carry on from a save made before."
        ),
    }


def _steps(check: decline.Check) -> str:
    return f"{bots._short(check.steps)} steps"


def _worse(what: str, drop: decline.Drop, said: str, saves: set[int]) -> dict[str, str]:
    kept = "is still there" if drop.best.steps in saves else "is no longer kept"
    return {
        "id": f"{what}:{drop.best.steps}:{drop.now.steps}",
        "kind": "worse",
        "title": "It plays worse than it did",
        "text": f"{said} That is more than luck explains. The save it was best at {kept}.",
        "advice": f"See what changed after {_steps(drop.best)}: the charts' dashed lines mark your changes.",
    }
