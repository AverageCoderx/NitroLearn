"""Bots whose training the PC cut short (it was switched off, or Windows closed the program): the Bots page
offers to carry on with all of them at one press. Nothing starts by itself unless the owner ticks that."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nitro.dashboard import edits
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

BY_ITSELF = "run.auto_restart"


class CutShort:
    """Mixed into `Api`: every public method is callable from the page."""

    _folder: Callable[[str], RunFolder]
    _settings_dir: Callable[[RunFolder], Path]
    start: Callable[[str], dict[str, Any]]

    @_safe
    def carry_on_bots(self, names: list[str], by_itself: bool = False) -> dict[str, Any]:
        """Starts each of the bots `names` from its last save. `by_itself`: first switches on, in each one's
        settings, that it starts again by itself the next time."""
        started, failed = [], []
        for name in names:
            out = (self._next_time(name) if by_itself else None) or self.start(name)
            if out.get("error"):
                failed.append({**out, "bot": name})
            else:
                started.append(name)
        return {"started": started, "failed": failed}

    @_safe
    def _next_time(self, name: str) -> dict[str, Any] | None:
        folder = self._folder(name)
        text = folder.settings.read_text(encoding="utf-8-sig")
        new = edits.written(text, {BY_ITSELF: True})
        if new != text and not edits.issues(new, folder.settings, self._settings_dir(folder)):
            edits.save(folder.settings, new)
        return None
