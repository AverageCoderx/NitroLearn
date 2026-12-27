"""Files a person made are never lost on the way: a folder is deleted whole or not at all, and a damaged file
is set aside, never written over."""

from __future__ import annotations

import errno
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

DELETED = "deleted-"  # a folder being deleted, moved away first


def delete_folder(folder: Path, away: Path, later: bool = False) -> None:
    """Deletes a folder whole or not at all: it is moved into `away` in one step, which Windows refuses while
    another program uses it (OSError), and emptied from there, with `later` in the background: it is
    gone from its place at once. `clear_deleted` takes what could not go, or was left as the program ended."""
    if folder.is_symlink():
        raise OSError("a link is not deleted")
    away.mkdir(parents=True, exist_ok=True)
    gone = away / f"{DELETED}{time.time_ns()}"
    try:
        folder.rename(gone)
    except OSError as err:
        if err.errno != errno.EXDEV:
            raise
        gone = folder.with_name(f".{DELETED}{time.time_ns()}")  # `away` is on another disk
        folder.rename(gone)
    if later:
        threading.Thread(target=shutil.rmtree, args=(gone, True), daemon=True).start()
    else:
        shutil.rmtree(gone, ignore_errors=True)


def clear_deleted(away: Path, beside: Path | None = None) -> None:
    """Empties what `delete_folder` could not empty before, in `away` and, for another disk, `beside`."""
    places = [(away, DELETED)] + ([(beside, "." + DELETED)] if beside is not None else [])
    for place, prefix in places:
        for left in place.glob(f"{prefix}[0-9]*"):
            shutil.rmtree(left, ignore_errors=True)


def kept_object(file: Path) -> tuple[dict[str, Any], str]:
    """What `file` (JSON, one object) holds, to be written again with a change, and the name a damaged file
    was set aside under ("" when it was not). OSError when it is there but cannot be read now."""
    try:
        data = file.read_bytes()
    except FileNotFoundError:
        return {}, ""
    try:
        found = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        found = None
    if isinstance(found, dict):
        return found, ""
    if not data.strip(b"\0 \t\r\n"):  # emptied, as after a power cut: nothing to keep
        return {}, ""
    names = (f"{file.stem}-damaged{f'-{n}' if n else ''}{file.suffix}" for n in range(1000))
    aside = next(file.with_name(name) for name in names if not file.with_name(name).exists())
    os.replace(file, aside)
    return {}, aside.name
