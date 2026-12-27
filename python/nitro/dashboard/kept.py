"""What the dashboard keeps of its bots between two starts, so opening it does not read all of their files
again: one file per bot in a folder of `.dashboard` beside the bots, never in a bot's own folder (nothing here
goes along with a packed or copied bot). Everything in it was worked out from the bots' files, and says from
which version of them: deleting it, or damaging it, only makes the next start read them again."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FOLDER = ".dashboard"


def place(bot: Path, kind: str) -> Path | None:
    """The kept file of `kind` for the bot in the folder `bot`; None where no dashboard keeps its files (its
    runs folder has no `.dashboard`)."""
    own = bot.parent / FOLDER
    return own / kind / f"{bot.name}.kept" if own.is_dir() else None


def write(file: Path, parts: Iterable[bytes]) -> None:
    """Writes `file` whole or not at all, and removes what its folder keeps of bots that are gone. A full disk
    or a folder that cannot be written keeps nothing."""
    partial = file.with_name(f"{file.name}.{os.getpid()}.partial")
    try:
        file.parent.mkdir(exist_ok=True)
        _tidy(file.parent)
        with partial.open("wb") as out:
            out.writelines(parts)
        partial.replace(file)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def _tidy(folder: Path) -> None:
    runs = folder.parents[1]
    for file in folder.iterdir():  # a `.partial`: the window writing it was closed meanwhile
        bot = file.name.removesuffix(".kept")
        if file.suffix == ".partial" or not (runs / bot / "run.json").is_file():
            file.unlink(missing_ok=True)


def read_json(file: Path | None, made_from: Any) -> Any:
    """What `write_json` kept in `file` when it was made from the same (`made_from`), else None."""
    if file is None:
        return None
    try:
        data = json.loads(file.read_bytes())
        body = json.dumps(data["kept"])
        if data["from"] == json.loads(json.dumps(made_from)) and data["check"] == zlib.crc32(body.encode()):
            return data["kept"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def write_json(file: Path | None, made_from: Any, value: Any) -> None:
    """Keeps `value` in `file`, unless it would not read back the same (a tuple comes back as a list)."""
    if file is not None and json.loads(body := json.dumps(value)) == value:
        head = json.dumps({"from": made_from, "check": zlib.crc32(body.encode())})
        write(file, [f'{head[:-1]}, "kept": {body}}}'.encode()])


@functools.cache
def code(*modules: Any) -> list[int]:
    """Which version of `modules` is running: what they worked out is worked out anew after an update."""
    found = []
    for module in modules:
        try:
            stat = Path(module.__file__).stat()
            found += [stat.st_size, stat.st_mtime_ns]
        except (OSError, TypeError):
            found += [0, 0]
    return found
