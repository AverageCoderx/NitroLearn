"""The settings a save was made with, written back into the run's settings.toml: today's
file edited towards the save's `all_settings`, so its comments and layout stay wherever nothing changed.
Without PyTorch.

A setting newer than the save goes back to its default when the file writes it, and one this version no
longer has is left out: both are named. The computer's own [paths] stay today's. The result is read again and
compared with the save, so it is never said to be what it is not."""

from __future__ import annotations

import dataclasses
import glob
import json
import re
import typing
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import tomlkit

from nitro import settings_history
from nitro.config import NitroConfig, default_config
from nitro.config.loader import ConfigError
from nitro.config.rewards import custom_kinds
from nitro.config.schema import PROJECT
from nitro.dashboard import changes, describe, edits, layout, rewards
from nitro.runs import RunFolder, all_settings

_PASSES = 3  # writing one setting can change what another one means
_FULL_PATH = re.compile(r"^(/|[A-Za-z]:[\\/])")


class CannotRestore(ValueError):
    """Why the save's settings cannot be written back, in plain words."""


@dataclasses.dataclass(frozen=True)
class Restored:
    text: str  # the settings file
    newer: list[str]  # settings the save does not know, back at their default
    gone: list[str]  # settings of the save this version no longer has
    missing: list[str]  # files they name that are not there any more


@dataclasses.dataclass(frozen=True)
class Choices:
    """What training on from a save could use. `differences`: what changed since the save, in plain words,
    the speed settings last (empty: nothing to choose). `today` and `saved`: why today's settings and the
    save's cannot be used ("" when they can)."""

    differences: list[str]
    today: str
    saved: str
    restored: Restored | None
    speed: list[str] = dataclasses.field(default_factory=list)  # those of `differences` about speed only


def choices(folder: RunFolder, state: dict[str, Any]) -> Choices:
    """The settings the save `state` could be trained on with. ValueError when today's file does not read."""
    today = ""
    config = folder.load_settings()  # a mistake in the file: said as it is
    try:
        folder.load_settings(state)
    except ConfigError as err:
        today = "Its networks do not fit them: " + "; ".join(issue.message for issue in err.issues)
    saved = state.get("all_settings")
    if not isinstance(saved, dict):
        why = "This save is from before NitroLearn kept a save's settings in it"
        return Choices([], today, why, None)
    moved = settings_history._moved_here(folder.root)
    found = settings_history.changes(saved, all_settings(config, folder.root), moved)
    speed = [change for change in found if layout.place(change["key"].split("[")[0]).group == "speed"]
    said, quick = changes.words([c for c in found if c not in speed]), changes.words(speed)
    try:
        restored = restore(folder, saved)
        folder.load_settings(state, text=restored.text)
    except (CannotRestore, ConfigError) as err:
        return Choices(said + quick, today, _reason(err), None, quick)
    return Choices(said + quick, today, "", restored, quick)


def _reason(err: Exception) -> str:
    if isinstance(err, ConfigError):
        return "This version of NitroLearn cannot read them: " + "; ".join(
            f"{issue.path}: {issue.message}" for issue in err.issues
        )
    return str(err)


def restore(folder: RunFolder, saved: dict[str, Any]) -> Restored:
    """The run's settings.toml with the save's settings `saved` (its `all_settings`) written in."""
    text = folder.settings.read_text(encoding="utf-8-sig")
    base = Path(json.loads(folder.info.read_text(encoding="utf-8"))["settings_dir"])
    now, written = _read(folder, text)
    today = {_file_name(path): path for path in _files(now)}
    saved = {
        k: v if k.startswith("paths.") else _found_here(v, today)
        for k, v in _spelled_out(saved, folder.root).items()
    }
    newer: dict[str, None] = {}
    missing: dict[str, None] = {}
    for _ in range(_PASSES):
        found = _compare(saved, now, written)
        if not (found.values or found.lists or found.newer):
            return Restored(text, _names(newer), _names(found.gone), list(missing))
        newer |= dict.fromkeys(found.newer)
        read = {k: v for k, v in found.values.items() if k not in settings_history.STARTING_ONLY}
        missing |= dict.fromkeys(p for p in _files([read, found.lists]) if not _there(p))
        text = _edited(text, found, base)
        now, written = _read(folder, text)
    left = [*found.values, *found.lists]
    raise CannotRestore(
        "They could not all be put back into the settings file (" + ", ".join(_names(left)[:5]) + ")"
    )


@dataclasses.dataclass(frozen=True)
class _Found:
    values: dict[str, Any]  # "section.key" -> the save's value (None removes it)
    lists: dict[str, list[Any]]  # "rewards", ... -> the save's blocks
    newer: list[str]
    gone: list[str]


def _read(folder: RunFolder, text: str) -> tuple[dict[str, Any], set[str]]:
    """`all_settings` of the run with `text` as its settings file, files by their full paths, and the settings
    `text` writes."""
    config = folder.load_settings(text=text)
    return _spelled_out(all_settings(config, folder.root), folder.root), edits.table_paths(text)


def _spelled_out(flat: dict[str, Any], run: Path) -> dict[str, Any]:
    """`all_settings` with its files by their full paths: a save names those in the bot's folder and in
    NitroLearn's from there (`nitro.runs.portable`)."""

    def full(value: Any) -> Any:
        if isinstance(value, list):
            return [full(v) for v in value]
        if not isinstance(value, str) or not value or _FULL_PATH.match(value):
            return value
        return str(
            next((base / value for base in (run, PROJECT) if _there(str(base / value))), PROJECT / value)
        )

    files, out = _file_settings(), {}
    for key, value in flat.items():
        if isinstance(value, list) and (names := {f for listed, f in files if listed == key and f}):
            out[key] = [
                {k: full(v) if k in names else v for k, v in item.items()} if isinstance(item, dict) else item
                for item in value
            ]
        else:
            out[key] = full(value) if (key, "") in files else value
    return out


@cache
def _file_settings() -> frozenset[tuple[str, str]]:
    """The settings that name files: ("section.key", "") and, of a list's items, (list, key)."""

    def names_files(hint: Any) -> bool:
        return hint is Path or any(names_files(part) for part in typing.get_args(hint))

    def fields(kind: Any) -> list[str]:
        return [name for name, hint in typing.get_type_hints(kind).items() if names_files(hint)]

    found = set()
    for name, hint in typing.get_type_hints(NitroConfig).items():
        if dataclasses.is_dataclass(hint):
            found |= {(f"{name}.{field}", "") for field in fields(hint)}
        for item in typing.get_args(hint)[:1]:
            kinds = [kind for kind in (*typing.get_args(item), item) if dataclasses.is_dataclass(kind)]
            found |= {(name, field) for kind in kinds for field in fields(kind)}
    return frozenset(found)


def _found_here(value: Any, today: dict[str, str]) -> Any:
    """A saved value with the files it names where they are on this computer: a bot moved from another one
    has them in another folder under their own names (`today`: the files today's settings name)."""
    if isinstance(value, dict):
        return {k: _found_here(v, today) for k, v in value.items()}
    if isinstance(value, list):
        return [_found_here(v, today) for v in value]
    if not (isinstance(value, str) and _FULL_PATH.match(value)) or value in today.values() or _there(value):
        return value
    return today.get(_file_name(value), value)


def _there(path: str) -> bool:
    return glob.has_magic(path) or Path(path).exists()


def _files(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [text for item in value for text in _files(item)]
    return [value] if isinstance(value, str) and _FULL_PATH.match(value) else []


def _file_name(path: str) -> str:
    return re.split(r"[\\/]", path)[-1]


def _compare(saved: dict[str, Any], now: dict[str, Any], written: set[str]) -> _Found:
    values: dict[str, Any] = {}
    lists: dict[str, list[Any]] = {}
    gone = []
    for key, value in saved.items():
        if key.startswith("paths."):
            continue
        if key not in now:
            if value is None:
                continue
            if _no_table(now, key):
                values[key] = _clean(value)
            else:
                gone.append(key)
        elif "." not in key:
            kept, missing = _blocks(key, value or [])
            gone += missing
            if kept != _blocks(key, now[key] or [])[0]:
                lists[key] = kept
        elif value != now[key]:
            values[key] = _clean(value)
    newer = []
    for key in now:
        if key in saved or key.startswith("paths."):
            continue
        if (table := _no_table(saved, key)) is not None:
            values[table] = None  # an optional table the save had none of
        elif key in written and now[key] != _defaults().get(key):
            newer.append(key)
    return _Found(values, lists, newer, gone)


def _no_table(flat: dict[str, Any], key: str) -> str | None:
    """The optional table `key` lies in that `flat` has none of (`section.table` for
    `section.table.key`), or None."""
    while "." in (key := key.rpartition(".")[0]):
        if key in flat and flat[key] is None:
            return key
    return None


@cache
def _defaults() -> dict[str, Any]:
    return all_settings(default_config(Path()))


def _clean(value: Any) -> Any:
    """A saved value as a settings file holds it: a setting left out where it is None."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    return [_clean(v) for v in value] if isinstance(value, list) else value


def _blocks(listed: str, items: list[Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """A saved list's things as their `[[blocks]]` write them, those at their default left out, and the
    settings of theirs this version no longer has."""
    gone: list[str] = []
    return [_block(listed, item, gone) for item in items], gone


def _block(listed: str, item: dict[str, Any], gone: list[str]) -> dict[str, Any]:
    kind = str(item.get("name", ""))
    own = custom_kinds().get(kind) if listed == "rewards" else None  # one written in Rust
    defaults = _item_defaults().get((listed, kind)) or _item_defaults().get((listed, ""), {})
    known = _kinds().get((listed, kind)) or _kinds().get((listed, None), frozenset())
    block: dict[str, Any] = {}
    for key, value in item.items():
        if value is None:
            continue
        if key == "settings" and isinstance(value, list):  # a Rust reward's own, kept as pairs
            for name, given in value:
                if own is None or name in {param[0] for param in own.params}:
                    block[str(name)] = _clean(given)
                else:
                    gone.append(f"{listed}.{kind}.{name}")
        elif known and key not in known:
            gone.append(f"{listed}.{kind or 'item'}.{key}")
        elif key == "parts" and listed == "rewards":  # an all_of's rewards
            block[key] = [_block(listed, part, gone) for part in value]
        elif key == "name" or key not in defaults or defaults[key] != value:
            block[key] = _clean(value)
    return block


@cache
def _item_defaults() -> dict[tuple[str, str], dict[str, Any]]:
    """Every kind of list item's settings at their defaults, by (list, kind)."""
    hints = typing.get_type_hints(NitroConfig)
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for field in dataclasses.fields(NitroConfig):
        (item,) = typing.get_args(hints[field.name])[:1] or (None,)
        for kind in typing.get_args(item) or ((item,) if dataclasses.is_dataclass(item) else ()):
            values = {
                f.name: f.default for f in dataclasses.fields(kind) if f.default is not dataclasses.MISSING
            }
            plain = json.loads(json.dumps(values, default=str))
            if isinstance(plain.get("name"), str):
                found[(field.name, plain["name"])] = plain
    return found


@cache
def _kinds() -> dict[tuple[str, str | None], frozenset[str]]:
    """The settings of every kind of list item, by (list, kind); kind None: things of a kind of their own
    (a lesson, a Rust reward)."""
    hints = typing.get_type_hints(NitroConfig)
    found: dict[tuple[str, str | None], frozenset[str]] = {}
    for listed in dataclasses.fields(NitroConfig):
        (item,) = typing.get_args(hints[listed.name])[:1] or (None,)
        for kind in typing.get_args(item) or ((item,) if dataclasses.is_dataclass(item) else ()):
            fields = {f.name: f.default for f in dataclasses.fields(kind)}
            name = fields.get("name")
            found[listed.name, name if isinstance(name, str) and name else None] = frozenset(fields)
    return found


def _edited(text: str, found: _Found, base: Path) -> str:
    def short(value: Any) -> Any:
        """A file below the settings' own folder by its path from there, as a settings file writes it (a pack
        refuses full paths)."""
        if isinstance(value, dict):
            return {k: short(v) for k, v in value.items()}
        if isinstance(value, list):
            return [short(v) for v in value]
        if isinstance(value, str) and _FULL_PATH.match(value) and Path(value).is_relative_to(base):
            return Path(value).relative_to(base).as_posix()
        return value

    text = edits.written(text, short(found.values) | dict.fromkeys(found.newer))
    for name, blocks in short(found.lists).items():
        doc = tomlkit.parse(text)
        if name in doc:
            del doc[name]
        text = tomlkit.dumps(doc).rstrip("\n") + "\n"
        for block in blocks:
            lines = (f"{key} = {rewards._toml(value)}\n" for key, value in block.items())
            text += f"\n[[{name}]]\n" + "".join(lines)
    return text


def _names(keys: Iterable[str]) -> list[str]:
    return [_name(key) for key in keys if key not in settings_history.STARTING_ONLY]


def _name(key: str) -> str:
    """A setting in words, as the charts' marks name it."""
    listed, _, rest = key.partition(".")
    if listed in ("rewards", "state_setters", "lessons") and rest:
        return ": ".join(describe.label(part) for part in rest.split("."))
    return changes.title(key)


def as_json(found: Choices) -> dict[str, Any]:
    """For the dashboard's window."""
    restored = found.restored
    return {
        "differences": found.differences,
        "speed": found.speed,
        "today": found.today,
        "saved": found.saved,
        "newer": restored.newer if restored else [],
        "gone": restored.gone if restored else [],
        "missing": restored.missing if restored else [],
    }
