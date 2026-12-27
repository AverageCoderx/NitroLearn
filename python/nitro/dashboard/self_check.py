"""What Check this PC looks at beside `nitro doctor`: the folder the bots are in, each bot's own files and
NitroLearn's. It only looks; each finding brings the button that puts it right, where there is one."""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nitro import problems
from nitro.dashboard import bots
from nitro.dashboard.safe import plain
from nitro.doctor import disk_result
from nitro.runs import RunFolder

BIGGEST = 3  # bots named with the room they take
COUNT_SECONDS = 5.0  # counting files stops here: a slow disk with many bots
BOTS_SHOWN = 8  # with something wrong, one row each; the others are named in one more
LONG_PATH = 140  # characters: a save's own path adds about 100, and many Windows programs stop at 260
_CLOUD = ("onedrive", "dropbox", "google drive", "googledrive", "icloud", "icloud drive")
_TEXTS = {".py", ".js", ".css", ".html", ".toml", ".json", ".md"}


def look(project: Path, runs: Path) -> list[dict[str, Any]]:
    """The rows for the page, each {"name", "state", "message", "fix", "details", "actions"}."""
    return [*_folder(project, runs), *_room(runs), *_bots(runs), _own_files(project)]


# What a press may put right for every bot at once: each writes a missing or damaged file anew and keeps a
# copy of what was there. A mistake in a settings file, or saves that are all damaged, need their owner's
# choice.
_BY_ITSELF = ("repair_bot", "repair_settings", "starter_settings")


def mend(folder: RunFolder) -> str:
    """The call that puts the bot in `folder` right without anything to decide, "" when there is none."""
    config, problem = bots.listed_settings(folder)
    if config is not None:
        return ""
    actions = bots.problem_parts(folder, problem).get("problem_actions", ())
    first = str(actions[0]["do"]) if actions else ""
    lost = first == "last_settings" and bool(bots.damaged(folder))  # no settings file: its last save has them
    return first if first in _BY_ITSELF or lost else ""


def _row(
    name: str, state: str, message: str, fix: str = "", details: str = "", actions: Any = ()
) -> dict[str, Any]:
    row = {"name": name, "state": state, "message": message, "fix": fix}
    return row | {"details": details, "actions": list(actions)}


def _folder(project: Path, runs: Path) -> Iterator[dict[str, Any]]:
    """Whether NitroLearn can write in the bots' folder, has room there, and whether it is a good place."""
    name = "Your bots folder"
    if not runs.is_dir():
        yield _row(name, "ok", "It is made with your first bot.")
        return
    trial = runs / f".check-{secrets.token_hex(4)}"
    try:
        trial.write_bytes(b"NitroLearn")
    except OSError as err:
        yield _row(name, "problem", f"NitroLearn cannot write in it. {plain(err)}.", details=str(err))
        return
    finally:
        with contextlib.suppress(OSError):
            trial.unlink(missing_ok=True)
    place = runs.resolve()
    cloud = next((p for p in place.parts if p.lower().split(" - ")[0] in _CLOUD), "")
    if cloud:
        yield _row(
            name,
            "warning",
            f"It is inside {cloud}, which copies every save to the internet while your bots train.",
            "That slows training down and can lock a save just when it is needed. Install NitroLearn in a "
            "folder outside of it, such as C:\\NitroLearn, and move your bots there with Pack and Add a "
            "packed bot.",
        )
    elif os.name == "nt" and len(str(place)) > LONG_PATH:
        yield _row(
            name,
            "warning",
            f"Its path is very long ({len(str(place))} characters), and Windows can refuse longer ones.",
            "Install NitroLearn in a folder with a short path, such as C:\\NitroLearn.",
        )
    else:
        yield _row(name, "ok", "NitroLearn can read and write in it.")
    with contextlib.suppress(OSError):  # doctor looks at NitroLearn's own disk
        if place.stat().st_dev != project.resolve().stat().st_dev:
            found = disk_result(place, shutil.disk_usage(place).free / 1024**3)
            state = "ok" if found.status.name == "OK" else "warning"
            actions = problems.FREE_SPACE if state == "warning" else ()
            yield _row("Disk space for your bots", state, found.detail, found.fix, actions=actions)


def _size(folder: Path, until: float) -> int:
    """The bytes in `folder`, as far as they are counted at `until` (time.monotonic())."""
    total, open_folders = 0, [folder]
    while open_folders and time.monotonic() < until:
        with contextlib.suppress(OSError), os.scandir(open_folders.pop()) as entries:
            for entry in entries:
                with contextlib.suppress(OSError):
                    if entry.is_dir(follow_symlinks=False):
                        open_folders.append(Path(entry.path))
                    else:
                        total += entry.stat(follow_symlinks=False).st_size
    return total


def _gb(size: int) -> str:
    return f"{size / 1024**3:.1f} GB" if size >= 0.1 * 1024**3 else f"{size / 1024**2:.0f} MB"


def _room(runs: Path) -> Iterator[dict[str, Any]]:
    """What the bots take on the disk, the biggest by name; on a disk with little room, how to make one
    smaller."""
    folders = bots.bot_folders(runs)
    if not folders:
        return
    until = time.monotonic() + COUNT_SECONDS
    sizes = sorted(((_size(f.root, until), f.root.name) for f in folders), reverse=True)
    counted = "" if time.monotonic() < until else "at least "
    total, biggest = sum(size for size, _ in sizes), sizes[:BIGGEST]
    said = f"{'It takes' if len(sizes) == 1 else 'Together'} {counted}{_gb(total)}"
    if len(sizes) > 1 and total >= 1024**3:
        said += ". The biggest: " + ", ".join(f"{name} {_gb(size)}" for size, name in biggest)
    low = disk_result(runs, shutil.disk_usage(runs).free / 1024**3).status.name != "OK"
    if not low or total < 1024**3:
        yield _row("Room your bots take", "ok", f"{said}.")
        return
    actions = [
        {"do": "open_wish", "wish": "disk", "bot": name, "label": f"Make {name}'s saves take less"}
        for size, name in biggest
        if size >= 1024**3
    ]
    fix = "A bot keeps several saves. It can keep fewer of them; its newest always stays."
    yield _row("Room your bots take", "note", f"{said}.", fix if actions else "", actions=actions)


def _bots(runs: Path) -> Iterator[dict[str, Any]]:
    folders = bots.bot_folders(runs)
    if not folders:
        return
    wrong = [row for folder in folders if (row := _bot(folder)) is not None]
    fine = len(folders) - len(wrong)
    if fine:
        what = "1 bot has" if fine == 1 else f"{fine} bots have"
        yield _row("Your bots", "ok", f"{what} settings and a newest save that read well.")
    yield from wrong[:BOTS_SHOWN]
    if rest := wrong[BOTS_SHOWN:]:
        names = ", ".join(row["bot"] for row in rest)
        yield _row("More bots", "warning", f"Something is wrong with {len(rest)} more: {names}.")


def _bot(folder: RunFolder) -> dict[str, Any] | None:
    """The row of a bot something is wrong with, None for one that is fine. A warning, never a problem: the
    other bots and this PC can train."""
    name = folder.root.name

    def row(message: str, details: str = "", actions: Any = ()) -> dict[str, Any]:
        return _row(f"Bot {name}", "warning", message, details=details, actions=actions) | {"bot": name}

    try:
        config, problem = bots.listed_settings(folder)
        if config is None:
            parts = bots.problem_parts(folder, problem)
            found = row(problem, parts.get("problem_details", ""), parts.get("problem_actions", ()))
            return found | {"by_itself": bool(mend(folder))}
        saves = folder.complete_checkpoints()
        damaged = []
        for save in reversed(saves):
            if bots.readable(save / "state.pt"):
                break
            damaged.append(save)
    except OSError as err:
        return row(bots.locked(err))
    if not damaged:
        return None
    if len(damaged) == len(saves):
        fresh = {"do": "set_aside_saves", "bot": name, "label": "Start from the beginning"}
        what = "Its only save is" if len(saves) == 1 else f"All of its {len(saves)} saves are"
        them = "it" if len(saves) == 1 else "them"
        return row(f"{what} damaged. It cannot go on from {them}.", actions=[fresh])
    good = int(saves[-1 - len(damaged)].name)
    what = "Its newest save is" if len(damaged) == 1 else f"Its {len(damaged)} newest saves are"
    return row(f"{what} damaged. It goes on from the one before, at {good:,} steps, by itself.")


def _own_files(project: Path) -> dict[str, Any]:
    """NitroLearn's own files: a disk that filled up or a power cut during an update leaves some of them
    filled with zeros."""
    broken = []
    for part in ("python/nitro", "configs", "docs/guide"):
        for file in sorted((project / part).rglob("*")):
            if file.suffix in _TEXTS and file.is_file():
                try:
                    if b"\0" in file.read_bytes():
                        broken.append(file.relative_to(project).as_posix())
                except OSError:
                    broken.append(file.relative_to(project).as_posix())
    name = "NitroLearn's own files"
    if not broken:
        return _row(name, "ok", "All of them can be read.")
    count = "1 file is" if len(broken) == 1 else f"{len(broken)} files are"
    fix = "Repair NitroLearn. Your bots and saves stay."
    return _row(name, "problem", f"{count} damaged.", fix, "\n".join(broken), [problems.REPAIR])
