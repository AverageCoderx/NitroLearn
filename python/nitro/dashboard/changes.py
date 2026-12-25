"""The settings changes the Overview's charts mark, in plain words, from the run's settings history
(`nitro.settings_history`); for a bot not started since that file exists, from its saves."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from nitro import settings_history
from nitro.config import default_config
from nitro.dashboard import describe, layout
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
        key = tuple(p.name for p in folder.complete_checkpoints())
    known = _CACHE.get(folder.root)
    if known is None or known[0] != key:
        found = (
            settings_history.read(folder.root) if file.is_file() else settings_history.from_saves(folder.root)
        )
        known = (key, _merged(found))
        _CACHE[folder.root] = known
    return known[1]


def _merged(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in entries:
        lines = _lines(entry["changes"])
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


def _lines(changes: list[dict[str, Any]]) -> list[str]:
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
        else:
            line = _setting_line(key, str(change.get("from")), str(change.get("to")))
        if line not in lines:
            lines.append(line)
    return lines


def _setting_line(key: str, was: str, now: str) -> str:
    title = _title(key.split("[")[0])
    if "[" in key:  # one of a list's values: the list is what changed
        return f"{title} changed"
    if {was, now} <= {"True", "False"}:
        return f"{title} switched {'on' if now == 'True' else 'off'}"
    if was == "(none)":
        return f"{title} set to {_show(now)}"
    return f"{title} {_show(was)} -> {_show(now)}"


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


def _title(path: str) -> str:
    title = _own_title(path)
    if title not in _repeated() or path in layout.BASICS:
        return title
    section = describe.label(path.split(".", 1)[0])
    return section if title == "Enabled" else f"{section}: {title[:1].lower()}{title[1:]}"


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
