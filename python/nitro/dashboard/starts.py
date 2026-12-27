"""The bot's game starts (`[[state_setters]]`) for the dashboard's Starts tab: what each kind is, the starts a
settings file lists as the editor shows them, and the file with edited ones written back (comments kept)."""

from __future__ import annotations

import dataclasses
import inspect
import re
import tomllib
from typing import Any, get_args, get_type_hints

from nitro.config.state_setters import DEFAULT_STATE_SETTERS, StateSetter
from nitro.dashboard import describe, rewards
from nitro.training_packs import STEM

KINDS: dict[str, Any] = {cls.name: cls for cls in get_args(StateSetter)}
_SHARED = ("name", "weight")


# What each start is, in a line, as the list to add one shows it; the class's own text is behind "See more".
PLAIN = {
    "kickoff": "A normal kickoff from one of the real kickoff spots.",
    "random": "Cars and ball anywhere on the field and in the air, moving at random. Teaches a bot to cope "
    "with any situation. A common mix is 70% kickoffs and 30% of these.",
    "ball_touch": "The ball and the car stand still, some distance apart. For a bot that does not find the "
    "ball yet.",
    "airborne": "The car tumbles in the air. Teaches landing on its wheels.",
    "boost_pickup": "The car stands still without boost. Teaches fetching it.",
    "shot": "An empty net, with the ball in front of it. Teaches shooting.",
    "save": "The ball rolls toward the car's own goal, with the car in the net. Teaches saving.",
    "aerial_ball": "A ball hangs or rises in the air, the car waits below with full boost. Teaches aerials.",
    "fifty_fifty": "Two cars, the same distance from the ball. Teaches winning 50/50s. Needs an opponent.",
    "opponent_carry": "The opponent's car lies on this car's roof. For the reward that pays for carrying it.",
    "wall_read": "The ball rolls up a side wall or comes back off it. Teaches reading the wall.",
    "replay": "Moments from real games, each with its cars and its ball as they were. The most varied start.",
    "mawkzy": "In the middle of a Mawkzy flick, or on a plain dribble. For the Mawkzy flick reward.",
    "snapshots": "Exact moments you chose. The easy way: while you watch a game, press Practice, then "
    "Practice this moment, and this start is made for you.",
}
TITLES = {
    "random": "Random",
    "fifty_fifty": "50/50",
    "replay": "Moments from real games",
    "mawkzy": "Mawkzy flick practice",
    "snapshots": "Moments you chose",
}
# The settings of the starts as a player would name them; the others are named after their own name.
LABELS = {
    "fuzz_uu": "Cars off their spot, up to (units)",
    "max_ball_speed": "Fastest ball (units a second)",
    "ground_chance": "Cars on the ground (0 none, 1 all)",
    "min_distance_uu": "Nearest (units)",
    "max_distance_uu": "Farthest (units)",
    "min_height_uu": "Lowest (units)",
    "max_height_uu": "Highest (units)",
    "min_ball_distance_uu": "Ball at least this far (units)",
    "max_ball_distance_uu": "Ball at most this far (units)",
    "car_distance_uu": "Car behind the ball by (units)",
    "min_speed": "Slowest (units a second)",
    "max_speed": "Fastest (units a second)",
    "bundled": "Real games that come with NitroLearn",
    "files": "Your recorded matches",
    "file": "File with the moments",
    "air_bias": "More moments high up (0 to 10)",
}
# Always shown on a start's card; the rest is behind Options until it is changed.
FIRST = ("bundled", "files", "file")
# How a new start is added: with a tenth of the games, and able to work as it is.
NEW_SHARE = 0.1


def catalog() -> list[dict[str, Any]]:
    """Every kind of start: its name, title, what it does and its settings (with their defaults)."""
    out = []
    for name, cls in KINDS.items():
        hints = get_type_hints(cls)
        out.append(
            {
                "name": name,
                "title": TITLES.get(name) or describe.label(name),
                "about": PLAIN.get(name, ""),
                "more": inspect.cleandoc(cls.__doc__ or ""),
                "new": {"bundled": True} if name == "replay" else {},
                "params": [
                    {
                        **(item := describe.field_item(f.name, f, hints[f.name], f.default)),
                        "label": LABELS.get(f.name, item["label"]),
                        "first": f.name in FIRST,
                    }
                    for f in dataclasses.fields(cls)
                    if f.name not in _SHARED
                ],
            }
        )
    return out


def read(text: str) -> tuple[list[dict[str, Any]], bool]:
    """The starts `text` (a settings file) lists, as editor views, and whether it lists any: without
    `[[state_setters]]` every game starts with a kickoff, shown here as it would be written."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return [], False
    listed = data.get("state_setters")
    if isinstance(listed, list):
        return [view(item if isinstance(item, dict) else {}) for item in listed], True
    return [view({"name": s.name, "weight": s.weight}) for s in DEFAULT_STATE_SETTERS], False


def view(data: dict[str, Any]) -> dict[str, Any]:
    """One start as the editor shows it: every setting present, defaults filled in."""
    name = str(data.get("name", ""))
    cls = KINDS.get(name)
    params = {}
    if cls is not None:
        for f in dataclasses.fields(cls):
            if f.name not in _SHARED:
                value = data.get(f.name, f.default)
                params[f.name] = [str(v) for v in value] if isinstance(value, list | tuple) else value
    return {"name": name, "known": cls is not None, "weight": data.get("weight", 1.0), "params": params}


def data_of(item: dict[str, Any]) -> dict[str, Any]:
    """An editor view as its `[[state_setters]]` block writes it (settings at their defaults are left out
    when the block is written)."""
    out: dict[str, Any] = {"name": item["name"], "weight": rewards._number(item.get("weight", 1.0))}
    for key, value in (item.get("params") or {}).items():
        if isinstance(value, str) and _listed(item["name"], key):  # a list typed as "a, b"
            value = [part.strip() for part in value.split(",") if part.strip()]
        if value is None or value == "":
            continue
        out[key] = value if isinstance(value, bool | list) else rewards._number(value)
    return out


def _listed(name: str, key: str) -> bool:
    cls = KINDS.get(name)
    fields = {f.name: f for f in dataclasses.fields(cls)} if cls else {}
    return key in fields and isinstance(fields[key].default, tuple)


def written(text: str, entries: list[dict[str, Any]]) -> str:
    """`text` with its starts replaced by `entries` (each {"from": the block it was or None, "view": ...})."""
    return rewards.written(text, entries, key="state_setters", data=data_of, kinds=KINDS)


def shares(views: list[dict[str, Any]]) -> list[float | None]:
    """Each start's share of games (its weight over the sum), None where a weight is not a number."""
    weights = [rewards._number(v.get("weight")) for v in views]
    numbers = [
        w if isinstance(w, int | float) and not isinstance(w, bool) and w >= 0 else None for w in weights
    ]
    total = sum(w for w in numbers if w is not None)
    return [None if w is None or total <= 0 else w / total for w in numbers]


_PACK = re.compile(rf"{STEM}([0-9A-F-]{{19}})\.csv$")


def called(item: dict[str, Any]) -> str:
    """What the list of changes calls a start: a training pack by its code."""
    pack = _PACK.search(str((item.get("params") or {}).get("file") or ""))
    return f"Training pack {pack.group(1)}" if pack else str(item["name"])


def changes(before: list[dict[str, Any]], entries: list[dict[str, Any]]) -> list[str]:
    """The waiting changes to the starts in plain words, one line each."""
    lines = []
    part, had = shares([entry["view"] for entry in entries]), shares(before)
    kept = set()
    for at, entry in enumerate(entries):
        item, index = entry["view"], entry.get("from")
        games = "" if part[at] is None else f"{part[at]:.0%} of games"
        if not isinstance(index, int) or not 0 <= index < len(before):
            weight = f"weight {rewards._show(item.get('weight'))}"
            lines.append(f"{called(item)}: added, {weight if part[at] is None else games}")
            continue
        kept.add(index)
        old = before[index]
        name = called(item)
        if rewards._number(old.get("weight")) != rewards._number(item.get("weight")):
            was_weight, weight = (rewards._show(view.get("weight")) for view in (old, item))
            was_games = "" if had[index] is None else f"{had[index]:.0%}"
            if games and was_games and not games.startswith(f"{was_games} "):
                lines.append(f"{name}: {was_games} -> {games}")
            else:
                lines.append(f"{name}: weight {was_weight} -> {weight}{f' ({games})' if games else ''}")
        for key, value in (item.get("params") or {}).items():
            was = (old.get("params") or {}).get(key)
            if _same(was) != _same(value):
                named = LABELS.get(key) or describe.label(key)
                lines.append(f"{name}: {named[:1].lower() + named[1:]} {_shown(was)} -> {_shown(value)}")
    lines.extend(f"{old['name']}: removed" for i, old in enumerate(before) if i not in kept)
    return lines


def _same(value: Any) -> Any:
    if isinstance(value, str) and "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    return list(value) if isinstance(value, tuple) else rewards._number(value)


def _shown(value: Any) -> str:
    if isinstance(value, list | tuple):
        return ", ".join(str(v) for v in value) or "(none)"
    return rewards._show(value)
