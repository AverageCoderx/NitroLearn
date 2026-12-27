"""Every Apply of a bot kept (its settings file as it was, in `settings_kept.jsonl` in the bot's folder), what
two settings files differ in, and taking another's values over: from an earlier state of the bot, another bot
or a starter. What is taken over becomes waiting changes like any typed on the page: only Apply writes them.
Loads no PyTorch."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import time
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro.config.loader import ConfigError, ConfigIssue, parse_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import bots, changes, describe, edits, layout, lesson_tab, reward_layout, rewards, starts
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

FILE = "settings_kept.jsonl"
MOST = 200  # states kept; the oldest go first
# Each PC's own, and what a bot's first start read: no difference worth taking over.
_OWN = ("paths.", "start_from.", "pretrain.")
_LISTS: tuple[tuple[str, Callable[[str], list[dict[str, Any]]], Callable[..., list[str]]], ...] = (
    ("rewards", lambda text: rewards.read(text)[0], rewards.changes),
    ("starts", lambda text: starts.read(text)[0], starts.changes),
    ("lessons", lesson_tab.read, lesson_tab.changes),
)


# ---------- what two settings files differ in ----------
def values(config: NitroConfig) -> dict[str, Any]:
    """Every setting's value (its path -> the value as the page holds it), without the lists of rewards,
    starts and lessons."""
    found: dict[str, Any] = {}

    def walk(part: Any, prefix: str) -> None:
        for f in dataclasses.fields(part):
            value, path = getattr(part, f.name), prefix + f.name
            if not prefix and f.name in describe.SKIPPED:
                continue
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                walk(value, path + ".")
            else:
                found[path] = describe.plain(value)

    walk(config, "")
    return found


def list_differences(
    mine: list[dict[str, Any]], theirs: list[dict[str, Any]], said: Callable[..., list[str]]
) -> list[dict[str, Any]]:
    """What differs in a list of rewards, starts or lessons: {"key", "name", "how" ("added": only theirs has
    it, "removed": only mine, "changed"), "lines"}, in their order, then what only mine has."""
    ours, other = keyed(mine), keyed(theirs)
    out = []
    for key, view in other.items():
        name = _name(view)
        if key not in ours:
            weight = view.get("weight")
            lines = [f"weight {rewards._show(weight)}"] if weight is not None else []
            out.append({"key": key, "name": name, "how": "added", "lines": lines})
        elif found := said([ours[key]], [{"from": 0, "view": view}]):
            lines = [line.partition(": ")[2] or line for line in found]
            out.append({"key": key, "name": name, "how": "changed", "lines": lines})
    for key, view in ours.items():
        if key not in other:
            out.append({"key": key, "name": _name(view), "how": "removed", "lines": []})
    return out


def _name(view: dict[str, Any]) -> str:
    if view.get("title"):
        return str(view["title"])
    return describe.label(str(view.get("name") or view.get("specialist") or "item"))


def keyed(views: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The views by a name of their own: the second of a name is "touch_ball#2", as the page has it."""
    names = [
        rewards.key_name(view) if view.get("name") else str(view.get("specialist") or "") for view in views
    ]
    return dict(zip(reward_layout.keys(names), views, strict=True))


def differences(mine: str, theirs: str, read: Callable[[str], NitroConfig]) -> dict[str, Any]:
    """What `theirs` has otherwise than `mine` (two settings files' texts): "settings", each {"path", "from",
    "to"} in the Settings tab's order, and "rewards", "starts" and "lessons" as `list_differences`."""
    now, then = values(read(mine)), values(read(theirs))
    paths = [path for path in now if path in then and not _alike(now[path], then[path])]
    out: dict[str, Any] = {
        "settings": [
            {"path": path, "from": now[path], "to": then[path]} for path in sorted(paths, key=layout.order)
        ]
    }
    for what, listed, said in _LISTS:
        out[what] = list_differences(listed(mine), listed(theirs), said)
    return out


def _alike(one: Any, two: Any) -> bool:
    return bool(one == two) and isinstance(one, bool) == isinstance(two, bool)


def count(found: dict[str, Any]) -> int:
    return sum(len(found[what]) for what in ("settings", "rewards", "starts", "lessons"))


# ---------- the states kept ----------
def read(root: Path) -> list[dict[str, Any]]:
    """The states kept, oldest first: {"id", "at", "steps", "how", "changes" (since the one before), "text"}.
    A line cut short by a crash or a full disk is left out."""
    try:
        lines = (root / FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        with contextlib.suppress(ValueError):
            state = json.loads(line)
            if isinstance(state, dict) and isinstance(state.get("text"), str) and "id" in state:
                found.append(state)
    return found


def keep(
    root: Path, before: str, after: str, changed_at: float, steps: int, load: Callable[[str], NitroConfig]
) -> None:
    """Keeps the state `after` that an Apply just wrote, and the one `before` it when it is not known yet: the
    bot's first, or one changed outside the page (`changed_at`: when the file last changed)."""
    states = read(root)
    new: list[dict[str, Any]] = []

    def add(how: str, at: float, text: str, was: str | None) -> None:
        found: dict[str, Any] = {}
        if was is not None:
            with contextlib.suppress(ConfigError, OSError, ValueError, KeyError, TypeError):
                found = differences(was, text, load)
        last = (states + new)[-1]["id"] if states or new else 0
        new.append(
            {
                "id": int(last) + 1,
                "at": round(at),
                "steps": int(steps),
                "how": how,
                "changes": found,
                "text": text,
            }
        )

    last = states[-1]["text"] if states else None
    if last is None:
        add("first", changed_at, before, None)
    elif last != before:
        add("outside", changed_at, before, last)
    add("apply", time.time(), after, before)
    lines = [json.dumps(state, separators=(",", ":"), default=str) + "\n" for state in new]
    file = root / FILE
    if len(states) + len(new) > MOST:
        kept = [json.dumps(state, separators=(",", ":"), default=str) + "\n" for state in states]
        edits.save(file, "".join((kept + lines)[-MOST:]))
        return
    cut = file.is_file() and not file.read_bytes().endswith(b"\n")  # a line cut short stays its own
    with file.open("a", encoding="utf-8", newline="\n") as out:
        out.write(("\n" if cut else "") + "".join(lines))


def before_last(root: Path, after: str) -> int | None:
    """The state before the Apply that wrote `after`, None when it was not kept."""
    states = read(root)
    return int(states[-2]["id"]) if len(states) > 1 and states[-1]["text"] == after else None


def drop_last(root: Path, after: str) -> None:
    """Forgets the Apply that wrote `after`, once it is taken back."""
    states = read(root)
    if len(states) > 1 and states[-1]["text"] == after:
        lines = [json.dumps(state, separators=(",", ":"), default=str) + "\n" for state in states[:-1]]
        with contextlib.suppress(OSError):
            edits.save(root / FILE, "".join(lines))


class KeptApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _runs: Path
    _project: Path
    _pending: dict[str, dict[str, Any]]
    _reward_pending: dict[str, list[dict[str, Any]]]
    _start_pending: dict[str, list[dict[str, Any]]]
    _lesson_pending: dict[str, list[dict[str, Any]]]

    if TYPE_CHECKING:
        from threading import Lock

        _lock: Lock

        def _folder(self, name: str) -> RunFolder: ...
        def _settings_dir(self, folder: RunFolder) -> Path: ...
        def _written(self, folder: RunFolder, name: str, pending: dict[str, Any] | None = None) -> str: ...
        def _all_items(self, folder: RunFolder) -> dict[str, dict[str, Any]]: ...
        def _keep_pending(self) -> None: ...
        def stage_rewards(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]: ...
        def stage_starts(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]: ...
        def stage_lessons(self, name: str, entries: list[dict[str, Any]]) -> dict[str, Any]: ...

    def _loader(self, folder: RunFolder) -> Callable[[str], NitroConfig]:
        base = self._settings_dir(folder)
        return lambda text: parse_toml(text, NitroConfig, file=folder.settings, base_dir=base)

    def _keep_state(self, folder: RunFolder, before: str, after: str, changed_at: float) -> None:
        """An Apply is never refused because its state could not be kept."""
        steps = bots.newest(folder).get("agent_steps") or 0
        with contextlib.suppress(OSError, ValueError, TypeError):
            keep(folder.root, before, after, changed_at, int(steps), self._loader(folder))

    @_safe
    def settings_history(self, name: str) -> dict[str, Any]:
        """The changes made to a bot's settings, newest first: "states", each {"id" (the state before it, to
        go back to), "at", "steps", "how", "changes"}, and "older", those known only from before
        NitroLearn kept them, in words."""
        folder = self._folder(name)
        states = read(folder.root)
        out = [
            {"id": was["id"], **{key: state.get(key) for key in ("at", "steps", "how", "changes")}}
            for was, state in pairwise(states)
        ]
        text = folder.settings.read_text(encoding="utf-8-sig")
        if states and states[-1]["text"] != text:
            found: dict[str, Any] = {}
            with contextlib.suppress(ConfigError, OSError, ValueError, KeyError, TypeError):
                found = differences(states[-1]["text"], text, self._loader(folder))
            if found and count(found):
                out.append(
                    {
                        "id": states[-1]["id"],
                        "at": round(folder.settings.stat().st_mtime),
                        "steps": None,
                        "how": "outside",
                        "changes": found,
                    }
                )
        first = states[0]["at"] if states else float("inf")
        older = [mark for mark in changes.marks(folder) if (mark.get("at") or 0) <= first]
        return {"states": out[::-1], "older": older[::-1]}

    def _other(self, folder: RunFolder, other: str) -> str:
        """The text of the settings `other` names: "bot:<name>", "state:<id>" (this bot's own) or
        "starter:<preset>"."""
        kind, _, which = other.partition(":")
        if kind == "bot":
            return self._folder(which).settings.read_text(encoding="utf-8-sig")
        if kind == "state":
            for state in read(folder.root):
                if str(state["id"]) == which:
                    return str(state["text"])
            raise ValueError("Those settings are not kept any more")
        for file in (self._project / "configs" / "presets").glob("*.toml"):
            if kind == "starter" and file.stem == which:
                return file.read_text(encoding="utf-8-sig")
        raise ValueError("Those settings were not found")

    @_safe
    def settings_compare(self, name: str, other: str) -> dict[str, Any]:
        """What `other` (see `_other`) has otherwise than the bot with its waiting changes: `differences`,
        each setting with why it cannot be taken over ("why") when it cannot."""
        folder = self._folder(name)
        found = self._differs(folder, name, other)
        items = self._all_items(folder)
        for row in found["settings"]:
            row["why"] = _why_not(items.get(row["path"]))
        return found

    def _differs(self, folder: RunFolder, name: str, other: str) -> dict[str, Any]:
        load = self._loader(folder)
        text = self._other(folder, other)
        try:
            load(text)
        except ConfigError as err:
            raise ValueError("Those settings have a mistake in them, so they cannot be compared") from err
        found = differences(self._written(folder, name), text, load)
        found["settings"] = [row for row in found["settings"] if not row["path"].startswith(_OWN)]
        return found

    @_safe
    def settings_take(self, name: str, other: str, take: dict[str, Any] | None = None) -> dict[str, Any]:
        """Makes what `other` has otherwise wait for Apply: everything, or with `take` {"settings": [paths],
        "rewards": [keys], "starts": [keys], "lessons": [keys]}. Returns how many wait now ("taken") and what
        was left out ("left_out": {"path", "why"})."""
        folder = self._folder(name)
        found = self._differs(folder, name, other)
        theirs = self._other(folder, other)

        def picked(what: str) -> list[dict[str, Any]]:
            asked = None if take is None else set(take.get(what) or [])
            key = "path" if what == "settings" else "key"
            return [row for row in found[what] if asked is None or row[key] in asked]

        taken, left_out = 0, []
        settings = {}
        items = self._all_items(folder)
        for row in picked("settings"):
            if why := _why_not(items.get(row["path"])):
                left_out.append({"path": row["path"], "why": why})
            else:
                settings[row["path"]] = row["to"]
        for what, stage in (
            ("rewards", self.stage_rewards),
            ("starts", self.stage_starts),
            ("lessons", self.stage_lessons),
        ):
            rows = picked(what)
            if not rows:
                continue
            listed = next(listed for key, listed, _ in _LISTS if key == what)
            in_file = folder.settings.read_text(encoding="utf-8-sig")
            entries = merged(
                listed(in_file), listed(self._written(folder, name)), listed(theirs), [r["key"] for r in rows]
            )
            answer = stage(name, entries)
            if answer.get("error"):
                raise ValueError(str(answer["error"]))
            taken += len(rows)
        refused = self._stage_all(folder, name, settings)
        left_out += refused
        return {"taken": taken + len(settings) - len(refused), "left_out": left_out}

    def _stage_all(self, folder: RunFolder, name: str, settings: dict[str, Any]) -> list[dict[str, str]]:
        """Makes all of `settings` (path -> value) wait together, so that ones that need each other pass; what
        does not fit this bot is left out and returned with why."""
        left_out: list[dict[str, str]] = []
        settings = dict(settings)
        with self._lock:
            waiting = self._pending.get(name, {})
            while settings:
                text = self._written(folder, name, waiting | settings)
                found = edits.issues(text, folder.settings, self._settings_dir(folder))
                bad = blamed(found, settings)
                if not bad:
                    break
                for path, issue in bad.items():
                    del settings[path]
                    left_out.append({"path": path, "why": edits.said(issue, path)})
            pending = waiting | settings
            items = self._all_items(folder)
            for path in settings:
                item = items.get(path)
                if item is not None and _alike(describe.plain(item["value"]), pending[path]):
                    del pending[path]  # as the file has it: nothing to apply
            self._pending[name] = pending
            self._keep_pending()
        return left_out


def _why_not(item: dict[str, Any] | None) -> str:
    """Why the page cannot change this setting, or ""."""
    if item is None or item["kind"] == "other":
        return "It can only be changed in the settings file itself."
    return str(item["why_fixed"])


def blamed(found: Iterable[ConfigIssue], settings: dict[str, Any]) -> dict[str, ConfigIssue]:
    """The settings to leave out because of the problems `found`: the ones they are about or name; when they
    are about none of these (`settings`), all of them, for the problem came with one of them. {} without any
    problem but one in the rewards, starts or lessons, which say theirs in their own tabs."""
    mine = [issue for issue in found if not issue.path.startswith(describe.SKIPPED)]
    if not mine:
        return {}
    about = {p: issue for issue in mine for p in settings if p == issue.path or p in issue.describe()}
    return about or {path: mine[0] for path in settings}


def merged(
    in_file: list[dict[str, Any]], mine: list[dict[str, Any]], theirs: list[dict[str, Any]], keys: list[str]
) -> list[dict[str, Any]]:
    """The entries ({"from": its place in the file, "view"}) of the list `mine` with the items `keys` as
    `theirs` has them: changed in place, added at the end, or gone when theirs has none."""
    places = {key: i for i, key in enumerate(keyed(in_file))}
    other, taken = keyed(theirs), set(keys)
    entries = []
    for key, view in keyed(mine).items():
        if key in taken and key not in other:
            continue
        entries.append({"from": places.get(key), "view": other[key] if key in taken else view})
    ours = {entry_key for entry_key in keyed(mine)}
    entries += [
        {"from": places.get(key), "view": view}
        for key, view in other.items()
        if key in taken and key not in ours
    ]
    return entries
