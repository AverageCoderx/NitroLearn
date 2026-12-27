"""What a bot's page warns about: this PC holding its training back (`nitro.pc_notices`), play clearly
below its own best (`nitro.decline`) and signs of farming (`nitro.farming`), in plain words.
Warnings only: nothing here stops or changes the bot, or goes back to a save."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from nitro import decline, ending, farming, pc_notices, pc_state, strength
from nitro.dashboard import bots, describe
from nitro.runs import RunFolder

T = TypeVar("T")
_READ: dict[
    Path, tuple[tuple[int, int, int], Any]
] = {}  # a file of a bot -> (it as it was read, what it says)


def _once(file: Path, read: Callable[[], T]) -> T:
    """What `read` makes of `file`, worked out again only when the file changed: a long run's checks are
    thousands of lines, and an open page asks every 5 seconds. Not to be changed by who gets it."""
    try:
        stat = file.stat()
        mark = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return read()
    known = _READ.get(file)
    if known is None or known[0] != mark:
        known = _READ[file] = (mark, read())
    found: T = known[1]
    return found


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
    out += [said for said in (_on_battery(folder), _held_back(folder)) if said is not None]
    saves = {int(p.name) for p in bots.saves_of(folder)}
    if (rated := _once(folder.root / strength.FILE, lambda: decline.rating_drop(folder.root))) is not None:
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


def _on_battery(folder: RunFolder) -> dict[str, str] | None:
    """A laptop without its charger while the bot trains: slower, and it goes to sleep in the middle."""
    power = pc_state.power()
    if not power.on_battery or bots.running(folder) is None:
        return None
    left = f" ({power.percent}% left)" if power.percent is not None else ""
    return {
        "id": f"battery:{time.time() // 86400:.0f}",  # closed for today, not for good
        "kind": "battery",
        "title": "This PC runs on its battery",
        "text": f"Training empties it fast{left}, most laptops are slower without the charger, and when the "
        "PC goes to sleep the bot stops learning.",
        "advice": "Plug in the charger.",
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
            "tab), or go back to a save made before (Saves, beside the charts)."
        ),
    }


def _steps(check: decline.Check) -> str:
    return f"{bots._short(check.steps)} steps"


def _worse(what: str, drop: decline.Drop, said: str, saves: set[int]) -> dict[str, str]:
    there = drop.best.steps in saves
    kept = "is still there" if there else "is no longer kept"
    return {
        "id": f"{what}:{drop.best.steps}:{drop.now.steps}",
        "kind": "worse",
        "title": "It plays worse than it did",
        "text": f"{said} That is more than luck explains. The save it was best at {kept}.",
        "advice": f"See what changed after {_steps(drop.best)}: the charts' dashed lines mark your changes."
        + (" You can go back to it (Saves, beside the charts)." if there else ""),
    }
