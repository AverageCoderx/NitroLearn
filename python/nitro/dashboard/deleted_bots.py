"""Deleted bots: a deleted bot's folder only moves, in one step on the same disk, into `.deleted` in the bots
folder, from where it can be put back. Nothing there goes by itself: its disk space comes back only with
Delete for good."""

from __future__ import annotations

import contextlib
import functools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import careful, goback, problems
from nitro.dashboard import bot_folders, edits
from nitro.dashboard.safe import plain
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

PLACE = ".deleted"  # in the bots folder; a name with a dot in front is no bot (bots.dated_folders)
_MARK = (
    "@"  # <bot's name>@<when it was deleted, in nanoseconds>; the list's folder it was in beside it (.json)
)
OPEN = {"do": "open_deleted", "label": "Look at Deleted bots"}


def entries(runs: Path) -> list[Path]:
    """The deleted bots' folders in `runs`, newest first."""
    try:
        found = [p for p in (runs / PLACE).iterdir() if _when(p) and p.is_dir() and not p.is_symlink()]
    except OSError:
        return []
    return sorted(found, key=_when, reverse=True)


def _when(entry: Path) -> int:
    stamp = entry.name.rpartition(_MARK)[2]
    return int(stamp) if stamp.isdigit() and _MARK in entry.name else 0


@functools.lru_cache(maxsize=512)
def _size(entry: Path) -> int:
    """The bytes of a deleted bot, counted once: nothing in there changes any more."""
    return bot_folders.size_of(entry)


def moved_to(folder: RunFolder, before: Path) -> None:
    """After a bot's folder moved from `before` to `folder`: the paths inside it that its run.json names
    follow it, and those of its set-aside training (each is a run folder)."""
    for info_file in [folder.info, *(folder.root / goback.FOLDER).glob("*/run.json")]:
        try:
            info = json.loads(info_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # its page says so and repairs it
        moved = False
        for key in ("settings_dir", "settings_file", "settings_copied", "collision_meshes"):
            value = info.get(key) if isinstance(info, dict) else None
            if isinstance(value, str) and Path(value).is_relative_to(before):
                info[key] = str(folder.root / Path(value).relative_to(before))
                moved = True
        if moved:
            edits.save(info_file, json.dumps(info))


class DeletedBots:
    """Mixed into `Api`: every public method is callable from the page."""

    _project: Path
    _runs: Path

    if TYPE_CHECKING:
        _forget_waiting: Callable[[str], None]
        _folder_renamed: Callable[..., None]
        _ladder_forget: Callable[..., None]
        _change_folders: Callable[[dict[str, str]], dict[str, str]]

        def _folder(self, name: str) -> RunFolder: ...
        def _held(self, name: str) -> str: ...

    @_safe
    def delete_bot(self, name: str, with_rlbot: bool = False) -> dict[str, Any]:
        """Moves the bot `name` (its whole folder) to the deleted bots: `entry` puts it back.
        With `with_rlbot` its RLBot bot's folder is deleted for good: it can be made again from the bot."""
        folder = self._folder(name)
        if held := self._held(name):
            return {"error": held}
        entry = self._runs / PLACE / f"{name}{_MARK}{time.time_ns()}"
        listed = bot_folders.read(self._runs).get(name, "")
        try:
            if folder.root.is_symlink():
                raise OSError("a link is not deleted")
            entry.parent.mkdir(exist_ok=True)
            folder.root.rename(entry)
        except OSError as err:
            text = f"{name} was not deleted, and nothing of it is lost: another program has a file in its "
            text += "folder open, or its folder is read-only. Close that program (a text editor or a folder "
            text += "window), then press Delete again"
            return problems.Problem(text, str(err)).view()
        if listed:
            with contextlib.suppress(OSError):  # only its place in the list
                edits.save(_note(entry), json.dumps({"folder": listed}))
        removed = [str(folder.root)]
        rlbot = self._project / "bots" / name
        kept = ""
        if with_rlbot and rlbot.is_dir() and not rlbot.is_symlink():
            try:
                careful.delete_folder(rlbot, self._runs / ".dashboard", later=True)
                removed.append(str(rlbot))
            except OSError:
                kept = "Its RLBot bot is still there: another program, perhaps RLBot, is using it."
        self._forget_waiting(name)
        self._folder_renamed(name)
        self._ladder_forget(name)
        return {"deleted": name, "entry": entry.name, "removed": removed} | ({"note": kept} if kept else {})

    @_safe
    def deleted_bots(self) -> dict[str, Any]:
        """The deleted bots, newest first: name, when, steps, saves and bytes of each."""
        found = []
        for entry in entries(self._runs):
            saves = RunFolder(entry).complete_checkpoints()
            found.append(
                {
                    "entry": entry.name,
                    "name": entry.name.rpartition(_MARK)[0],
                    "at": _when(entry) / 1e9,
                    "agent_steps": int(saves[-1].name) if saves else 0,
                    "saves": len(saves),
                    "bytes": _size(entry),
                }
            )
        return {"bots": found, "bytes": sum(one["bytes"] for one in found)}

    @_safe
    def put_bot_back(self, entry: str) -> dict[str, Any]:
        """Puts a deleted bot back into the list; when its name is taken by now, under the next free one."""
        source = self._entry(entry)
        name = wanted = source.name.rpartition(_MARK)[0]
        number = 2
        while (self._runs / name).exists():
            name, number = f"{wanted}-{number}", number + 1
        target = RunFolder(self._runs / name)
        self._forget_waiting(name)
        source.rename(target.root)
        moved_to(target, self._runs / wanted)
        note = _note(source)
        with contextlib.suppress(OSError, ValueError, AttributeError):
            if listed := json.loads(note.read_text(encoding="utf-8")).get("folder"):
                self._change_folders({name: str(listed)})
        with contextlib.suppress(OSError):
            note.unlink(missing_ok=True)
        return {"name": name, "was": wanted}

    @_safe
    def delete_for_good(self, chosen: list[str]) -> dict[str, Any]:
        """Deletes these deleted bots from the disk; the window does not wait for it."""
        gone, kept = 0, []
        for one in chosen:
            entry = self._entry(one)
            try:
                careful.delete_folder(entry, self._runs / ".dashboard", later=True)
                gone += 1
            except OSError as err:
                kept.append(f"{entry.name.rpartition(_MARK)[0]}: {plain(err)}")
                continue
            with contextlib.suppress(OSError):
                _note(entry).unlink(missing_ok=True)
        return {"gone": gone} | ({"error": ". ".join(kept)} if kept else {})

    def _entry(self, name: str) -> Path:
        for entry in entries(self._runs):
            if entry.name == name:
                return entry
        raise ValueError("this bot is not among the deleted ones any more")

    def _to_deleted(self, folder: Path, name: str) -> bool:
        """Moves the folder of the bot `name` that a pack replaced to the deleted bots; False when it stays
        where it is."""
        entry = self._runs / PLACE / f"{name}{_MARK}{time.time_ns()}"
        try:
            entry.parent.mkdir(exist_ok=True)
            folder.rename(entry)
        except OSError:
            return False
        return True


def _note(entry: Path) -> Path:
    return entry.with_name(entry.name + ".json")
