"""A bot's car design in RLBot matches: the `loadout.toml` next to its `bot.toml`. One design per team colour
(blue and orange): the car body, its decal, wheels, boost, antenna, topper, paint finishes, engine sound,
supersonic trail and goal explosion, each an item id as RLBot uses them (0 = none), most with a paint
colour, and two car colours picked from the game's swatches. Purely cosmetic: it changes nothing about how a
bot plays.

The items' names and the colour swatches come from RLBotGUI (github.com/RLBot/RLBotGUI, MIT licence, the
RLBot community), kept in `loadout_items.json` (`tools/rlbot_items.py` makes it)."""

from __future__ import annotations

import copy
import functools
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TEAMS = ("blue", "orange")
FILE = "loadout.toml"


@dataclass(frozen=True)
class Slot:
    """One item of the car: its key in loadout.toml, its name on the page, RLBot's item category for it, and
    the key of its paint colour (empty when it takes no paint)."""

    key: str
    label: str
    category: str
    paint: str = ""


SLOTS = (
    Slot("car_id", "Car body", "Body", "car_paint_id"),
    Slot("decal_id", "Decal", "Skin", "decal_paint_id"),
    Slot("wheels_id", "Wheels", "Wheels", "wheels_paint_id"),
    Slot("boost_id", "Boost", "Boost", "boost_paint_id"),
    Slot("antenna_id", "Antenna", "Antenna", "antenna_paint_id"),
    Slot("hat_id", "Topper", "Hat", "hat_paint_id"),
    Slot("paint_finish_id", "Main paint finish", "PaintFinish"),
    Slot("custom_finish_id", "Accent paint finish", "PaintFinish"),
    Slot("engine_audio_id", "Engine sound", "EngineAudio"),
    Slot("trails_id", "Supersonic trail", "SupersonicTrail", "trails_paint_id"),
    Slot("goal_explosion_id", "Goal explosion", "GoalExplosion", "goal_explosion_paint_id"),
)
COLOURS = ("team_color_id", "custom_color_id")  # the main colour (the team's swatches) and the accent colour
FIELDS = (*COLOURS, *(slot.key for slot in SLOTS))
PAINT_FIELDS = tuple(slot.paint for slot in SLOTS if slot.paint)
# The paint colours by id, as RLBotGUI names them; RLBot takes ids up to 18, which have no name here.
PAINTS = (
    "No paint",
    "Crimson",
    "Lime",
    "Black",
    "Sky Blue",
    "Cobalt",
    "Burnt Sienna",
    "Forest Green",
    "Purple",
    "Pink",
    "Orange",
    "Grey",
    "Titanium White",
    "Saffron",
)
MAX_PAINT = 18

# NitroLearn's own look, as `nitro export` has always written it.
_DEFAULT_TEAM = {
    "car_id": 23,
    "decal_id": 0,
    "wheels_id": 1565,
    "boost_id": 35,
    "antenna_id": 0,
    "hat_id": 0,
    "paint_finish_id": 1681,
    "custom_finish_id": 1681,
    "engine_audio_id": 0,
    "trails_id": 3220,
    "goal_explosion_id": 3018,
}
_DEFAULT_PAINT = {
    "car_paint_id": 12,
    "decal_paint_id": 0,
    "antenna_paint_id": 0,
    "hat_paint_id": 0,
    "goal_explosion_paint_id": 0,
}
DEFAULT: dict[str, dict[str, Any]] = {
    "blue": {
        "team_color_id": 27,
        "custom_color_id": 75,
        **_DEFAULT_TEAM,
        "paint": {**_DEFAULT_PAINT, "wheels_paint_id": 7, "boost_paint_id": 7, "trails_paint_id": 2},
    },
    "orange": {
        "team_color_id": 9,
        "custom_color_id": 75,
        **_DEFAULT_TEAM,
        "paint": {**_DEFAULT_PAINT, "wheels_paint_id": 14, "boost_paint_id": 14, "trails_paint_id": 14},
    },
}


class LoadoutError(ValueError):
    """A loadout that cannot be read or written, in plain words."""


@functools.cache
def _data() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (Path(__file__).with_name("loadout_items.json")).read_text(encoding="utf-8")
    )
    return data


def items(category: str) -> dict[int, str]:
    """RLBot's items of one category (`Body`, `Wheels` ...): id -> name."""
    return {int(ident): name for ident, name in _data()["items"].get(category, {}).items()}


def colours() -> dict[str, list[list[int]]]:
    """The colour swatches as RGB: `blue` and `orange` for each team's main colour (by team_color_id),
    `secondary` for the accent colour (by custom_color_id)."""
    return dict(_data()["colours"])


def item_name(category: str, ident: int) -> str:
    """The item's name, "None" for 0, or "item <id>" for one this list does not know."""
    if ident == 0:
        return "None"
    return items(category).get(ident, f"item {ident}")


def paint_name(ident: int) -> str:
    return PAINTS[ident] if 0 <= ident < len(PAINTS) else f"paint {ident}"


def _preset(body: int, blue: int, orange: int, accent: int) -> dict[str, dict[str, Any]]:
    """The default look on another body and in other colours."""
    out = copy.deepcopy(DEFAULT)
    for team, main in (("blue", blue), ("orange", orange)):
        out[team].update(car_id=body, team_color_id=main, custom_color_id=accent)
    return out


# Ready-made looks to start from; the first is NitroLearn's own.
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "NitroLearn (Octane)": DEFAULT,
    "Dominus": _preset(403, 27, 9, 75),
    "Fennec": _preset(4284, 27, 9, 75),
    "Breakout": _preset(22, 27, 9, 75),
    "Merc": _preset(30, 27, 9, 75),
    "Octane, dark": _preset(23, 67, 66, 90),
}


def _whole(value: Any, where: str, low: int, high: int | None) -> int:
    if isinstance(value, bool):
        raise LoadoutError(f"{where} must be a whole number, not {value!r}")
    if not isinstance(value, int):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise LoadoutError(f"{where} must be a whole number, not {value!r}") from None
        if not math.isfinite(number) or number != int(number):
            raise LoadoutError(f"{where} must be a whole number, not {value!r}")
        value = int(number)
    whole = int(value)
    if whole < low or (high is not None and whole > high):
        top = f" to {high}" if high is not None else " or more"
        raise LoadoutError(f"{where} must be {low}{top}, not {whole}")
    return whole


def checked(loadout: Any) -> dict[str, dict[str, Any]]:
    """`loadout` ({"blue": {...}, "orange": {...}}, as the dashboard or a loadout.toml gives it) with every
    value a whole number in range; LoadoutError names the first wrong one. A value left out is 0 (none), as
    RLBot reads it; a team left out is NitroLearn's own look."""
    if not isinstance(loadout, dict):
        raise LoadoutError("a car design is a table for each team, blue and orange")
    unknown = set(loadout) - set(TEAMS)
    if unknown:
        raise LoadoutError(
            f"a car design has only blue and orange, not {', '.join(sorted(map(str, unknown)))}"
        )
    swatches = colours()
    out: dict[str, dict[str, Any]] = {}
    for team in TEAMS:
        given = loadout.get(team)
        if given is None:
            out[team] = copy.deepcopy(DEFAULT[team])
            continue
        if not isinstance(given, dict):
            raise LoadoutError(f"{team}: a car design for a team is a table of item ids")
        extra = set(given) - set(FIELDS) - {"paint"}
        if extra:
            raise LoadoutError(f"{team}: unknown setting {sorted(extra)[0]!r}")
        team_out: dict[str, Any] = {}
        team_out["team_color_id"] = _whole(
            given.get("team_color_id", 0), f"{team}.team_color_id", 0, len(swatches[team]) - 1
        )
        team_out["custom_color_id"] = _whole(
            given.get("custom_color_id", 0), f"{team}.custom_color_id", 0, len(swatches["secondary"]) - 1
        )
        for slot in SLOTS:
            team_out[slot.key] = _whole(given.get(slot.key, 0), f"{team}.{slot.key}", 0, None)
        paint = given.get("paint", {})
        if not isinstance(paint, dict):
            raise LoadoutError(f"{team}.paint: a table of paint colour ids")
        extra = set(paint) - set(PAINT_FIELDS)
        if extra:
            raise LoadoutError(f"{team}.paint: unknown setting {sorted(extra)[0]!r}")
        team_out["paint"] = {
            key: _whole(paint.get(key, 0), f"{team}.paint.{key}", 0, MAX_PAINT) for key in PAINT_FIELDS
        }
        out[team] = team_out
    return out


def notes(loadout: dict[str, dict[str, Any]]) -> list[str]:
    """What may not look as meant, though RLBot takes it: item ids this list does not know (newer items, or
    ones of another kind), and a decal made for another body."""
    found: list[str] = []
    for team in TEAMS:
        design = loadout[team]
        for slot in SLOTS:
            ident = design[slot.key]
            if ident and ident not in items(slot.category):
                found.append(f"{team}: {slot.label.lower()} {ident} is not a known {slot.label.lower()} item")
        decal, body = design["decal_id"], design["car_id"]
        decal_name = items("Skin").get(decal, "")
        body_name = items("Body").get(body, "")
        if decal and ": " in decal_name and body_name and not decal_name.startswith(body_name + ":"):
            found.append(f"{team}: the decal {decal_name!r} is made for another car body than {body_name}")
    return found


def read(path: Path) -> dict[str, dict[str, Any]]:
    """A loadout.toml as RLBot reads it ([blue_loadout], [orange_loadout], their .paint tables), checked."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as err:
        raise LoadoutError(f"cannot read {path}: {err.strerror or err}") from None
    except tomllib.TOMLDecodeError as err:
        raise LoadoutError(f"{path} is not a valid TOML file: {err}") from None
    other = set(data) - {f"{team}_loadout" for team in TEAMS}
    if other:
        raise LoadoutError(
            f"{path}: a loadout file has [blue_loadout] and [orange_loadout], not [{sorted(other)[0]}]"
        )
    if not any(f"{team}_loadout" in data for team in TEAMS):
        raise LoadoutError(f"{path} has no [blue_loadout] or [orange_loadout] table")
    try:
        return checked({team: data[f"{team}_loadout"] for team in TEAMS if f"{team}_loadout" in data})
    except LoadoutError as err:
        raise LoadoutError(f"{path}: {err}") from None


def to_toml(loadout: dict[str, dict[str, Any]]) -> str:
    """The loadout.toml RLBot reads, with each item's name beside its id."""
    lines = [
        "# The car's look in RLBot matches (item ids as RLBot uses them; 0 = none). Written by",
        "# `nitro export`; change it in the dashboard (Make RLBot bot > Car design) or edit it here. It",
        "# changes nothing about how the bot plays. RLBot reads the [blue_loadout] and [orange_loadout]",
        "# tables and their [..paint] sub-tables.",
    ]
    by_key = {slot.key: slot for slot in SLOTS}
    for team in TEAMS:
        design = loadout[team]
        lines += ["", f"[{team}_loadout]"]
        lines.append(f"team_color_id = {design['team_color_id']}")
        lines.append(f"custom_color_id = {design['custom_color_id']}")
        for key in FIELDS[len(COLOURS) :]:
            ident = design[key]
            name = item_name(by_key[key].category, ident) if ident else ""
            lines.append(f"{key} = {ident}" + (f"  # {name}" if name else ""))
        lines += ["", f"[{team}_loadout.paint]"]
        for key in PAINT_FIELDS:
            ident = design["paint"][key]
            lines.append(f"{key} = {ident}" + (f"  # {paint_name(ident)}" if ident else ""))
    return "\n".join(lines) + "\n"


def choices() -> dict[str, Any]:
    """What the dashboard's car design editor offers: each slot with its items (id, name; by name, "None"
    first), the paint colours, the colour swatches and the presets."""
    slots = []
    for slot in SLOTS:
        listed = sorted(items(slot.category).items(), key=lambda kv: (kv[1].lower(), kv[0]))
        slots.append(
            {
                "key": slot.key,
                "label": slot.label,
                "paint": slot.paint,
                "items": [[0, "None"], *([ident, name] for ident, name in listed)],
            }
        )
    return {
        "slots": slots,
        "paints": [[i, paint_name(i)] for i in range(MAX_PAINT + 1)],
        "colours": colours(),
        "presets": [{"name": name, "loadout": design} for name, design in PRESETS.items()],
    }
