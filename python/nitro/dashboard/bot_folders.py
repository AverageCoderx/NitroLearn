"""The folders of the Bots page: which bot its owner put into which. For the list only: kept in one small file
of `.dashboard`, never in a bot's own folder, and no bot is moved on the disk."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import careful
from nitro.dashboard import bots, edits
from nitro.dashboard.safe import safe as _safe

FILE = "bot-folders.json"
NAME_MAX = 40


def read(runs: Path) -> dict[str, str]:
    """bot -> its folder's name; {} when there are none, or the file cannot be read now."""
    try:
        data = json.loads((runs / ".dashboard" / FILE).read_text(encoding="utf-8"))
        return {str(bot): name for bot, name in data.items() if isinstance(name, str) and name}
    except (OSError, ValueError, AttributeError):
        return {}


def size_of(root: Path) -> int:
    """The bytes of every file in a bot's folder."""
    total = 0
    for folder, _, files in os.walk(root):
        for name in files:
            with contextlib.suppress(OSError):
                total += (Path(folder) / name).lstat().st_size
    return total


class BotFolders:
    """Mixed into `Api`: every public method is callable from the page."""

    _runs: Path
    _lock: threading.Lock

    if TYPE_CHECKING:
        ladder_page: Callable[..., dict[str, Any]]

    def _change_folders(self, changes: dict[str, str]) -> dict[str, str]:
        """Puts each bot of `changes` into its folder, "" for none."""
        file = self._runs / ".dashboard" / FILE
        with self._lock:
            careful.kept_object(file)  # a damaged one is set aside, not written over
            folders = read(self._runs)
            new = {bot: name for bot, name in (folders | changes).items() if name}
            if new != folders:
                file.parent.mkdir(parents=True, exist_ok=True)
                edits.save(file, json.dumps(new, indent=1, ensure_ascii=False))
        return new

    @_safe
    def put_in_folder(self, names: list[str], folder: str = "") -> dict[str, Any]:
        """Puts the bots `names` into the list's folder called `folder` (made by its first bot, gone with its
        last), or out of any with ""."""
        name = " ".join(str(folder).split())
        if len(name) > NAME_MAX:
            return {"error": f"A folder's name is at most {NAME_MAX} characters ({len(name)} given)"}
        there = {p.name for p in self._runs.iterdir()} if self._runs.is_dir() else set()
        return {"folders": self._change_folders({str(b): name for b in names if b in there})}

    @_safe
    def bot_measures(self) -> dict[str, Any]:
        """What the list sorts by beside its own figures, worked out when asked for: each bot's bytes on the
        disk, and its rating on the Ladder (its newest save's), for the bots that played there."""
        room: dict[str, int] = {}
        strength: dict[str, int] = {}
        for folder in bots.bot_folders(self._runs):
            room[folder.root.name] = size_of(folder.root)
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # a damaged ladder says so itself
            for size, _ in self.ladder_page()["sizes"]:
                for row in self.ladder_page(size)["table"]["rows"]:
                    if row["kind"] == "save" and row["rating"] is not None and not row["aside"]:
                        strength.setdefault(row["run"], round(row["rating"]))
        return {"bytes": room, "strength": strength}

    def _folder_renamed(self, old: str, new: str = "") -> None:
        """A bot was renamed, or deleted ("" for `new`): its place in the list goes with it."""
        with contextlib.suppress(OSError):  # only where the list shows it
            if name := read(self._runs).get(old):
                self._change_folders({old: ""} | ({new: name} if new else {}))
