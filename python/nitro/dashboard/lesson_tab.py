"""The bot's lessons from specialists (`[[lessons]]`) for the dashboard's Lessons tab: the
lessons a settings file lists as the editor shows them, the file with edited ones written back (comments
kept), what each setting means, and whether a package can teach this bot. Reads packages without PyTorch."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import tomllib
from pathlib import Path
from typing import Any, get_type_hints

from nitro import specialist
from nitro.config.schema import LessonConfig, NitroConfig
from nitro.dashboard import describe, rewards

_FIELDS = {f.name: f for f in dataclasses.fields(LessonConfig)}
_BOOLS = ("enabled", "auto_stages", "dummy_players", "specialist_endings", "scale_apart")


def fields() -> list[dict[str, Any]]:
    """Every lesson setting as the editor shows it: label, help, limits and default."""
    hints = get_type_hints(LessonConfig)
    return [
        describe.field_item(f"lesson.{f.name}", f, hints[f.name], f.default)
        for f in dataclasses.fields(LessonConfig)
        if f.name != "specialist"
    ]


def read(text: str) -> list[dict[str, Any]]:
    """The lessons `text` (a settings file) lists, as editor views."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    listed = data.get("lessons")
    return [view(item) for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []


def view(data: dict[str, Any]) -> dict[str, Any]:
    """One lesson with every setting present, defaults filled in."""
    return {name: data.get(name, f.default) for name, f in _FIELDS.items()}


def new_view(package: specialist.Package) -> dict[str, Any]:
    """A new lesson of `package`, with the package's recommended settings."""
    recommended = package.file.lesson
    return view(
        {
            "specialist": package.name,
            "share": recommended.share,
            "pull": recommended.pull,
            "graduate_at": recommended.graduate_at,
            "reward_weight": recommended.reward_weight,
        }
    )


def data_of(item: dict[str, Any]) -> dict[str, Any]:
    """An editor view as its `[[lessons]]` block writes it."""
    out: dict[str, Any] = {"specialist": str(item.get("specialist", ""))}
    for name in _FIELDS:
        if name == "specialist" or name not in item:
            continue
        value = item[name]
        out[name] = bool(value) if name in _BOOLS else rewards._number(value)
    return out


def written(text: str, entries: list[dict[str, Any]]) -> str:
    """`text` with its lessons replaced by `entries` (each {"from": its block or None, "view": ...})."""
    return rewards.written(text, entries, key="lessons", data=data_of, kinds={})


def changes(before: list[dict[str, Any]], entries: list[dict[str, Any]]) -> list[str]:
    """The waiting changes to the lessons in plain words, one line each."""
    lines = []
    kept = set()
    for entry in entries:
        item, index = entry["view"], entry.get("from")
        name = str(item.get("specialist", ""))
        if not isinstance(index, int) or not 0 <= index < len(before):
            lines.append(f"lesson {name}: added")
            continue
        kept.add(index)
        old = before[index]
        for key in _FIELDS:
            if key == "specialist":
                continue
            was, now = old.get(key), item.get(key)
            if _plain(was) != _plain(now):
                lines.append(
                    f"lesson {name}: {describe.label(key).lower()} "
                    f"{rewards._show(was)} -> {rewards._show(now)}"
                )
    lines.extend(f"lesson {old['specialist']}: removed" for i, old in enumerate(before) if i not in kept)
    return lines


def _plain(value: Any) -> Any:
    return bool(value) if isinstance(value, bool) else rewards._number(value)


def fit(package: specialist.Package, bot: NitroConfig) -> dict[str, list[str]]:
    """Whether `package` can teach `bot`: problems (it cannot) and notes (it can, with a warning)."""
    problems, notes = [], []
    env, mine = package.settings.env, bot.env
    if env.team_size > mine.team_size or (env.opponents and not mine.opponents):
        problems.append(
            f"The specialist played {env.team_size} a side{' with opponents' if env.opponents else ''}; "
            "this bot's games are smaller, so it cannot see them as it learned to."
        )
    if package.check is None:
        problems.append(
            "It has not been checked yet, so it cannot teach. Press Check this specialist (a minute or two)."
            if not specialist.has_stale_check(package)
            else "Its files changed since its last check, so it must be checked again before it can teach. "
            "Press Check this specialist (a minute or two)."
        )
    if env.tick_skip != mine.tick_skip:
        notes.append(
            f"It plays at tick skip {env.tick_skip} and this bot at {mine.tick_skip}. It can teach, but a "
            "specialist with the bot's own tick skip teaches best."
        )
    return {"problems": problems, "notes": notes}


_PACKAGES: dict[Path, tuple[list[tuple[str, int, int]], specialist.Package]] = {}


def _loaded(path: Path, folder: Path) -> specialist.Package:
    """`specialist.load`, read and checked again only when a file of the package came, went or changed (its
    size or time): the lists of packages are asked for every 2 seconds while one is checked."""
    files = []
    for place, _, names in os.walk(path):
        for name in names:
            file = os.path.join(place, name)
            with contextlib.suppress(OSError):  # gone meanwhile
                stat = os.stat(file)
                files.append((file, stat.st_size, stat.st_mtime_ns))
    files.sort()
    known = _PACKAGES.get(path)
    if known is None or known[0] != files:
        _PACKAGES.pop(path, None)
        known = _PACKAGES[path] = (files, specialist.load(str(path), folder))
    return known[1]


def packages(bot: NitroConfig | None, folder: Path | None = None) -> list[dict[str, Any]]:
    """Every package, its summary and (with `bot`) whether it can teach that bot."""
    if folder is None:
        specialist.install_shipped()
    folder = folder or specialist.FOLDER
    out = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not (path / "specialist.toml").is_file():
            continue
        try:
            package = _loaded(path, folder)
        except specialist.PackageError as err:
            out.append({"name": path.name, "folder": str(path), "problem": str(err)})
            continue
        entry = specialist.summary(package)
        entry["stage_list"] = [
            {"name": stage.name, "auto": stage.auto} for stage in package.lesson_stages(auto=True)
        ]
        if package.check is not None:
            entry["rates"] = package.stage_rates(auto=True)
        if bot is not None:
            entry |= fit(package, bot)
        out.append(entry)
    return out


def progress(run: Path) -> dict[str, Any] | None:
    """Where the bot's lessons stand (the trainer's lesson_progress.json), or None before any."""
    try:
        found: dict[str, Any] = json.loads((run / specialist.PROGRESS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found
