"""The settings changes the Overview's charts mark, in plain words, from the run's settings history
(`nitro.settings_history`); for a bot not started since that file exists, from its saves."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from nitro import runs, settings_history
from nitro.config import default_config, schema
from nitro.dashboard import bots, describe, kept, layout
from nitro.runs import RunFolder, all_settings

SHOWN = 8  # changes named per mark; the rest are counted
_CACHE: dict[Path, tuple[Any, list[dict[str, Any]]]] = {}
_WORDS = {"True": "on", "False": "off", "None": "none"}


def marks(folder: RunFolder) -> list[dict[str, Any]]:
    """Every change in step order: {"steps", "at" (seconds since 1970), "until" (known only from saves: made
    between the two times), "lines" ("Goal 150 -> 1000")}; the changes made at one step in one mark."""
    file = folder.root / settings_history.FILE
    if file.is_file():
        key: Any = (file.stat().st_mtime_ns, file.stat().st_size)
    else:
        key = tuple(p.name for p in bots.saves_of(folder))
    known = _CACHE.get(folder.root)
    if known is None or known[0] != key:
        found = settings_history.read(folder.root) if file.is_file() else _from_saves(folder)
        known = (key, _merged(found))
        _CACHE[folder.root] = known
    return known[1]


def _from_saves(folder: RunFolder) -> list[dict[str, Any]]:
    """`settings_history.from_saves`, which opens every save, kept between two starts of the dashboard for as
    long as the saves are the same."""
    saves = []
    for path in folder.complete_checkpoints():
        try:
            stat = (path / "state.pt").stat()
        except OSError:
            return settings_history.from_saves(folder.root)
        saves.append([path.name, stat.st_size, stat.st_mtime_ns])
    if len(saves) < 2:
        return []  # nothing to compare
    file = kept.place(folder.root, "changes")
    made_from = [saves, kept.code(settings_history, runs, schema)]
    found: list[dict[str, Any]] | None = kept.read_json(file, made_from)
    if found is None:
        found = settings_history.from_saves(folder.root)
        kept.write_json(file, made_from, found)
    return found


def _merged(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in entries:
        lines = words(entry["changes"])
        if not lines and entry["changes"]:
            continue  # only the folder its settings file came from is another
        if out and out[-1]["steps"] == entry["steps"]:
            out[-1]["lines"] += [line for line in lines if line not in out[-1]["lines"]]
            out[-1]["at"] = entry.get("at")
        else:
            out.append(
                {"steps": entry["steps"], "at": entry.get("at"), "until": entry.get("until"), "lines": lines}
            )
    for mark in out:
        if (more := len(mark["lines"]) - SHOWN) > 1:
            mark["lines"] = [*mark["lines"][:SHOWN], f"and {more} more changes"]
    return out


def words(changes: list[dict[str, Any]]) -> list[str]:
    """`settings_history.changes` in plain words, a line each."""
    lines: list[str] = []
    for change in changes:
        key = str(change.get("key", ""))
        section, _, name = key.partition(".")
        if section in ("rewards", "state_setters", "lessons"):
            title = describe.label(name)
            if section == "state_setters":
                title += " starts"
            if change.get("kind") == "weight":
                line = f"{title} {_show(change.get('from'))} -> {_show(change.get('to'))}"
            else:
                line = f"{title}: {change.get('text', 'changed')}"
        elif _usual_file(key, change):
            continue
        else:
            line = _setting_line(key, str(change.get("from")), str(change.get("to")))
        if line not in lines:
            lines.append(line)
    return lines


@cache
def _files() -> dict[str, str]:
    """The settings whose usual value is a file beside the settings file: each with that file's name."""
    flat = all_settings(default_config(Path("/nitro-here")))
    return {k: Path(v).name for k, v in flat.items() if isinstance(v, str) and "nitro-here" in v}


def _usual_file(key: str, change: dict[str, Any]) -> bool:
    """Whether only the folder of such a file is another, as after a repair: nobody changed that."""
    usual = _files().get(key)
    values = [str(change.get(end)).strip("\"'").replace("\\", "/") for end in ("from", "to")]
    return usual is not None and all(value.rsplit("/", 1)[-1] == usual for value in values)


def _setting_line(key: str, was: str, now: str) -> str:
    name = title(key.split("[")[0])
    if "[" in key:  # one of a list's values: the list is what changed
        return f"{name} changed"
    if {was, now} <= {"True", "False"}:
        return f"{name} switched {'on' if now == 'True' else 'off'}"
    if was == "(none)":
        return f"{name} set to {_show(now)}"
    return f"{name} {_show(was)} -> {_show(now)}"


@cache
def _repeated() -> frozenset[str]:
    """The setting names several sections have (`enabled`, `share`): shown with their section's."""
    seen: set[str] = set()
    twice: set[str] = set()
    for path in all_settings(default_config(Path())):
        title = _own_title(path)
        (twice if title in seen else seen).add(title)
    return frozenset(twice)


def _own_title(path: str) -> str:
    return layout.place(path).title or describe.label(path.rsplit(".", 1)[-1])


def title(path: str) -> str:
    """A setting ("ppo.entropy") as the charts' marks name it."""
    own = _own_title(path)
    if own not in _repeated() or path in layout.BASICS:
        return own
    section = describe.label(path.split(".", 1)[0])
    return section if own == "Enabled" else f"{section}: {own[:1].lower()}{own[1:]}"


def _show(value: Any) -> str:
    text = str(value)
    if text in _WORDS:
        return _WORDS[text]
    try:
        number = float(text)
    except ValueError:
        return text if len(text) <= 60 else text[:57] + "..."
    if abs(number) >= 10_000 and number.is_integer():
        return f"{int(number):,}"
    return f"{number:g}"
