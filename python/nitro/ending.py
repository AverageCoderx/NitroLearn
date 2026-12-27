"""How a run's training last ended: `last_end.json` in the run folder, written by the trainer
as it ends and removed when it starts, for the bot's page. A trainer that could write nothing (the PC switched
off, its program closed) leaves its running.json behind instead; the page reads that as cut off."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any, Literal

from nitro import timeline

log = logging.getLogger("nitro")

FILE = "last_end.json"  # in the run folder; this computer's only (never packed)
PARTIAL = FILE + ".partial"
_ROOM = 16 * 1024  # bytes kept for it while training, for a disk that fills up meanwhile
# stopped: asked to (the dashboard's Stop, Ctrl+C); applied: to start again with changes; finished: it did the
# steps (or the copy of replays) it was asked for; problem: it could not go on, `why` says what happened.
How = Literal["stopped", "applied", "finished", "problem"]
_LONGEST = 2000  # characters of `why` kept


def note(root: Path, how: How, why: str = "", *, unreadable: bool = False, details: str = "") -> None:
    """`details`: the technical text behind `why`. `unreadable`: none of its saves can be read, so it cannot
    carry on from one. Never stops or fails the trainer. On a full disk it goes over the file `clear` kept
    room with: that needs no space."""
    timeline.note(root, timeline.END, how=how)
    try:
        partial = root / PARTIAL
        entry = {"how": how, "at": time.time(), "why": why.strip()[:_LONGEST], "unreadable": unreadable}
        if details:
            entry["details"] = details[-_LONGEST:]
        data = json.dumps(entry).encode()
        room = _size(partial)
        with partial.open("r+b" if room >= len(data) else "wb") as out:
            out.write(data.ljust(room))
        os.replace(partial, root / FILE)
    except OSError as err:
        log.warning("Could not note how training ended in %s: %s", root / FILE, err)


def _size(file: Path) -> int:
    try:
        return file.stat().st_size
    except OSError:
        return 0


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
    """A trainer starts: how the last one ended is gone, and there is room to note how this one does."""
    timeline.note(root, timeline.START)
    try:
        (root / FILE).unlink(missing_ok=True)
    except OSError as err:
        log.warning("Could not remove %s: %s", root / FILE, err)
    if _size(root / PARTIAL) < _ROOM:
        with contextlib.suppress(OSError):
            (root / PARTIAL).write_bytes(b" " * _ROOM)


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
