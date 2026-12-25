"""How a run's training last ended: `last_end.json` in the run folder, written by the trainer
as it ends and removed when it starts, for the bot's page. A trainer that could write nothing (the PC switched
off, its program closed) leaves its running.json behind instead; the page reads that as cut off."""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger("nitro")

FILE = "last_end.json"  # in the run folder; this computer's only (never packed)
# stopped: asked to (the dashboard's Stop, Ctrl+C); applied: to start again with changes; finished: it did the
# steps (or the copy of replays) it was asked for; problem: it could not go on, `why` says what happened.
How = Literal["stopped", "applied", "finished", "problem"]
_LONGEST = 2000  # characters of `why` kept


def note(root: Path, how: How, why: str = "", *, unreadable: bool = False, details: str = "") -> None:
    """`details`: the technical text behind `why`. `unreadable`: none of its saves
    can be read, so it cannot carry on from one. Never stops or fails the trainer: on a full disk the file is
    simply not there."""
    try:
        partial = root / (FILE + ".partial")
        entry = {"how": how, "at": time.time(), "why": why.strip()[:_LONGEST], "unreadable": unreadable}
        if details:
            entry["details"] = details[-_LONGEST:]
        partial.write_text(json.dumps(entry), encoding="utf-8")
        os.replace(partial, root / FILE)
    except OSError as err:
        log.warning("Could not note how training ended in %s: %s", root / FILE, err)


MISHAPS = "mishaps.json"  # in the run folder; this computer's only (never packed)


def mishap(root: Path, kind: str, title: str, text: str) -> None:
    """Keeps what a start had to work around (a damaged save, a damaged charts file) for the bot's page, the
    newest of each `kind`. Never stops the trainer."""
    try:
        kept = {**mishaps(root), kind: {"at": time.time(), "title": title, "text": text}}
        partial = root / (MISHAPS + ".partial")
        partial.write_text(json.dumps(kept), encoding="utf-8")
        os.replace(partial, root / MISHAPS)
    except OSError as err:
        log.warning("Could not note a problem in %s: %s", root / MISHAPS, err)


def mishaps(root: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads((root / MISHAPS).read_text(encoding="utf-8"))
        return {
            str(kind): {"at": float(one["at"]), "title": str(one["title"]), "text": str(one["text"])}
            for kind, one in data.items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def clear(root: Path) -> None:
    try:
        (root / FILE).unlink(missing_ok=True)
    except OSError as err:
        log.warning("Could not remove %s: %s", root / FILE, err)


def unexpected(err: BaseException) -> str:
    """An error nothing else explains, in a sentence."""
    if isinstance(err, MemoryError):
        return f"the PC ran out of memory. {err}".strip()
    return f"an unexpected error, {type(err).__name__}: {err}"


def trace(err: BaseException) -> str:
    return "".join(traceback.format_exception(err)).strip()


def read(root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((root / FILE).read_text(encoding="utf-8"))
        return {
            "how": str(data["how"]),
            "at": float(data["at"]),
            "why": str(data.get("why", "")),
            "details": str(data.get("details", "")),
            "unreadable": bool(data.get("unreadable")),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None
