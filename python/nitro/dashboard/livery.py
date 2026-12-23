"""A bot's emblem: a mark and two colours it is known by at a glance. The automatic one is written once in the
bot's folder (AUTO), so it stays the same whatever happens to the other bots; the owner's own choice is kept
beside it (FILE) and goes before it. The marks themselves are drawn in emblems/marks.json."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import secrets
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from nitro.dashboard import edits

FILE = "livery.json"  # in the bot's folder: what its owner chose
AUTO = "emblem.json"  # in the bot's folder: the automatic pick (nitro.pack leaves it out of a pack by name)
MARKS = Path(__file__).parent / "emblems" / "marks.json"
WHITE = "#FFFFFF"
# The automatic main colours, each with white: none near the two teams' blue and orange.
COLOURS = ("#FFD21F", "#FF5FA8", "#22D3C5", "#B4E33C", "#A98BFF", "#E46BF2", "#7FD0FF")
PALETTE = tuple((colour, WHITE) for colour in COLOURS)
ALIKE = 1.3  # two colours below this contrast cannot be told apart (yellow and white: 1.43)
_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")
_NUMBER = re.compile(r"[0-9A-Za-z]{1,2}")

_LOCK = threading.RLock()  # the window's calls run on their own threads
_READ: dict[
    Path, tuple[tuple[int, int, int], dict[str, Any]]
] = {}  # a file -> which one it was, what it says
_HELD: dict[
    Path, dict[str, Any]
] = {}  # a bot's pick while its folder does not hold it (it cannot be written)


class LiveryError(ValueError):
    """A mark or colour an emblem cannot take, in plain English."""


def luminance(colour: str) -> float:
    """The relative luminance of `#rrggbb` (WCAG 2)."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(one: str, other: str) -> float:
    """The contrast ratio of two colours, from 1 (the same) to 21 (black on white)."""
    high, low = sorted((luminance(one), luminance(other)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@functools.lru_cache(maxsize=4)
def _keys(file: Path) -> tuple[str, ...]:
    try:
        return tuple(str(mark["key"]) for mark in json.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return ()  # a damaged install: the bots show no mark, and nothing is written about them


def marks() -> tuple[str, ...]:
    """The marks' keys, in the order they are handed out."""
    return _keys(MARKS)


def number(name: str) -> str:
    """The number a bot of this name has when none was chosen. Kept with the bot, shown nowhere."""
    return f"{int.from_bytes(hashlib.sha256(name.encode('utf-8')).digest()[1:3], 'big') % 99 + 1:02d}"


def _colours(main: Any, second: Any) -> tuple[str, str]:
    for what, colour in (("main colour", main), ("second colour", second)):
        if not isinstance(colour, str) or not _COLOUR.fullmatch(colour):
            raise LiveryError(f"the {what} is written like #FFD21F (a # and six of 0-9 and A-F)")
    main, second = main.upper(), second.upper()
    if contrast(main, second) < ALIKE:
        raise LiveryError("the two colours are too alike to tell apart: pick a second colour that stands out")
    return main, second


def checked(mark: Any, main: Any, second: Any) -> dict[str, Any]:
    """An emblem as chosen in the window, or LiveryError saying what is wrong with it."""
    if not isinstance(mark, str) or mark not in marks():
        raise LiveryError("this emblem is not one of NitroLearn's: pick one from the list")
    main, second = _colours(main, second)
    return {"mark": mark, "main": main, "contrast": second, "flip": False, "chosen": True}


# ---------- the files ----------
def _json(file: Path) -> dict[str, Any] | None:
    """What `file` says ({} when it is damaged), None when it is not there; read again only once it changed.
    One that cannot be opened now (another program has it) says what it said before, else OSError."""
    try:
        stat = file.stat()
        which = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        found = _READ.get(file)
        if found is not None and found[0] == which:
            return found[1]
        text = file.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        _READ.pop(file, None)
        return None
    except OSError:
        if file in _READ:
            return _READ[file][1]
        raise
    try:
        data = json.loads(text.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        data = {}
    _READ[file] = (which, data if isinstance(data, dict) else {})
    return _READ[file][1]


def _owner(folder: Path) -> tuple[dict[str, Any] | None, str | None]:
    """What the owner chose: the two colours with the mark (None: only colours were, or that mark is no longer
    there), None when nothing was or the file is damaged; and the number kept there."""
    try:
        kept = _json(folder / FILE) or {}
    except OSError:
        return None, None
    text = str(kept.get("number", "")).strip()
    plate = (f"{int(text):02d}" if text.isdigit() else text.upper()) if _NUMBER.fullmatch(text) else None
    try:
        main, second = _colours(kept.get("main"), kept.get("contrast"))
    except LiveryError:
        return None, plate
    mark = kept.get("mark")
    return {"mark": mark if mark in marks() else None, "main": main, "contrast": second}, plate


def _automatic(folder: Path) -> dict[str, Any] | None:
    """The automatic pick kept in the bot's folder; None when there is none that can be used. OSError when it
    cannot be read now."""
    kept = _json(folder / AUTO)
    if not kept or kept.get("mark") not in marks():
        return None
    try:
        main, second = _colours(kept.get("main"), kept.get("contrast"))
    except LiveryError:
        return None
    return {
        "mark": kept["mark"],
        "main": main,
        "contrast": second,
        "flip": kept.get("flip") is True,
        "bot": kept.get("bot"),
        "id": str(kept.get("id") or ""),
    }


def _old_colours(folder: Path) -> dict[str, str]:
    """The colours of a pick whose mark is no longer there: the bot keeps those."""
    with contextlib.suppress(OSError, LiveryError):
        kept = _json(folder / AUTO) or {}
        main, second = _colours(kept.get("main"), kept.get("contrast"))
        return {"main": main, "contrast": second}
    return {}


def _keep(folder: Path, pick: dict[str, Any], over: bool) -> None:
    """Writes the pick in one step: over what is there, or (`over` off) only where nothing is yet, so of two
    windows picking at once the first one's stays. OSError where it cannot be written."""
    file = folder / AUTO
    partial = file.with_name(f"{AUTO}.{os.getpid()}-{secrets.token_hex(3)}.partial")
    try:
        partial.write_text(json.dumps(pick, indent=1), encoding="utf-8")
        if over:
            os.replace(partial, file)
        elif os.name == "nt":
            os.rename(partial, file)  # refused there when the file exists
        else:
            os.link(partial, file)
    except FileExistsError:
        pass  # another window was first
    except OSError:
        if over or os.name == "nt" or not partial.is_file():
            raise
        os.replace(partial, file)  # a drive without links
    finally:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


# ---------- the automatic pick ----------
class _Used:
    """What the bots show and what is put by for them, so the next pick is the one seen least."""

    def __init__(self) -> None:
        self.shown: Counter[tuple[str, bool]] = Counter()
        self.kept: Counter[tuple[str, bool]] = Counter()  # also of a bot whose owner chose another mark
        self.colours: Counter[str] = Counter()
        self.worn: dict[str, Counter[str]] = defaultdict(Counter)  # a mark -> the colours it is shown in

    def owner(self, owner: dict[str, Any] | None) -> None:
        if owner is not None:
            self.colours[owner["main"]] += 1
            if owner["mark"]:
                self.shown[owner["mark"], False] += 1
                self.worn[owner["mark"]][owner["main"]] += 1

    def automatic(self, pick: dict[str, Any], owner: dict[str, Any] | None) -> None:
        self.kept[pick["mark"], pick["flip"]] += 1
        if owner is None:
            self.colours[pick["main"]] += 1
        if owner is None or not owner["mark"]:
            self.shown[pick["mark"], pick["flip"] and owner is None] += 1
            self.worn[pick["mark"]][(owner or pick)["main"]] += 1

    def pick(self) -> dict[str, Any]:
        """The next free mark, the first in order of equals; with all of them shown, the marks again with
        their two colours swapped; after that the one shown least, in a colour it does not have yet. The
        colours are shared evenly."""
        looks = [(mark, flip) for flip in (False, True) for mark in marks()]
        seen = {mark: self.shown[mark, False] + self.shown[mark, True] for mark in marks()}
        mark, flip = min(looks, key=lambda look: (self.shown[look], seen[look[0]], self.kept[look]))
        main = min(COLOURS, key=lambda colour: (self.worn[mark][colour], self.colours[colour]))
        return {"mark": mark, "main": main, "contrast": WHITE, "flip": flip}


def _born(folder: Path) -> float:
    """When the folder was made, 0 where the system does not say."""
    try:
        stat = folder.stat()
    except OSError:
        return 0.0
    return float(getattr(stat, "st_birthtime", stat.st_ctime if os.name == "nt" else 0.0))


def _age(folder: Path) -> float:
    """When the bot was made, as near as its folder tells: the oldest of its settings, run.json and itself."""
    times = [_born(folder)]
    for name in ("run.json", "settings.toml"):
        with contextlib.suppress(OSError):
            times.append((folder / name).stat().st_mtime)
    return min((time for time in times if time > 0), default=float("inf"))


def _copies(picks: dict[Path, dict[str, Any]]) -> list[Path]:
    """The folders that carry another bot's pick (copied by hand, in a file manager): the bot the pick was
    written for keeps it, else the one there longest."""
    same: dict[str, list[Path]] = defaultdict(list)
    for folder, pick in picks.items():
        if pick["id"]:
            same[pick["id"]].append(folder)
    out = []
    for folders in same.values():
        if len(folders) > 1:
            folders.sort(key=lambda f: (picks[f]["bot"] != f.name, _born(f), f.name))
            out += folders[1:]
    return out


def settle(folders: Iterable[Path], write: bool = True) -> _Used:
    """Gives every bot of a runs folder (`folders`: all of them) that has no automatic pick yet its own,
    oldest first, and keeps it in the bot's folder; one that has a pick is left alone. Where it cannot be
    written (or `write` is off) it is kept in memory. Called for every list of bots: once all have theirs it
    only looks whether the files changed. Answers with what is used by then."""
    used = _Used()
    with _LOCK:
        # A folder still being made (an unpack, an import) starts with a dot: its turn comes under its name.
        bots = [folder for folder in folders if not folder.name.startswith(".")]
        if not marks():
            return used
        for gone in [f for f in _HELD if bots and f.parent == bots[0].parent and f not in set(bots)]:
            del _HELD[gone]
        picks: dict[Path, dict[str, Any]] = {}
        pick: dict[str, Any] | None
        closed = set()  # cannot be read now: not written over either
        for folder in bots:
            try:
                pick = _automatic(folder)
            except OSError:
                closed.add(folder)
            else:
                if pick is not None:
                    picks[folder] = pick
        copies = _copies(picks)
        for folder in copies:
            del picks[folder]
        owners = {folder: _owner(folder)[0] for folder in bots} if len(picks) < len(bots) or not write else {}
        for folder, pick in picks.items():
            _HELD.pop(folder, None)
            if write and pick["id"] and pick["bot"] != folder.name:  # renamed: it is still this bot's
                with contextlib.suppress(OSError):
                    _keep(folder, {**pick, "bot": folder.name}, over=True)
        if not owners:
            return used
        for folder in bots:
            used.owner(owners[folder])
            if folder in picks:
                used.automatic(picks[folder], owners[folder])
        waiting = [folder for folder in bots if folder not in picks]
        for folder in waiting:
            if folder in _HELD:
                used.automatic(_HELD[folder], owners[folder])
        for folder in sorted(waiting, key=lambda f: (_age(f), f.name)):
            new = folder not in _HELD
            if new:
                pick = used.pick() | ({} if folder in copies else _old_colours(folder))
                _HELD[folder] = {**pick, "bot": folder.name, "id": secrets.token_hex(6)}
            if write and folder not in closed:
                try:
                    there = (folder / AUTO).exists()  # damaged, a copy's, or its mark is no longer there
                    _keep(folder, _HELD[folder], over=there)
                    if kept := _automatic(folder):  # another window's, where that was first
                        del _HELD[folder]
                        if new:
                            used.automatic(kept, owners[folder])
                        continue
                except OSError:
                    pass
            if new:
                used.automatic(_HELD[folder], owners[folder])
    return used


def _bots(runs: Path) -> list[Path]:
    try:
        return [path for path in runs.iterdir() if (path / "run.json").is_file()]
    except OSError:
        return []


def pick(name: str, runs: Path) -> dict[str, Any]:
    """The emblem a new bot called `name` in `runs` gets by itself: the next free one. Nothing is written."""
    found = settle(_bots(runs), write=False).pick() if marks() else _none(name)
    return {**found, "chosen": False, "number": number(name)}


def _none(name: str) -> dict[str, Any]:
    """Without the marks' file: no mark, in a colour from the name."""
    main = COLOURS[hashlib.sha256(name.encode("utf-8")).digest()[0] % len(COLOURS)]
    return {"mark": "", "main": main, "contrast": WHITE, "flip": False}


def read(folder: Path) -> dict[str, Any]:
    """The emblem of the bot in `folder`: what its owner chose, and for the rest its automatic pick. `flip`:
    its two colours are shown swapped. Writes nothing (`settle` does)."""
    automatic = _shown(folder)
    if automatic is None and marks():
        settle(_bots(folder.parent), write=False)
        automatic = _shown(folder) or pick(folder.name, folder.parent)
    automatic = automatic or _none(folder.name)
    owner, plate = _owner(folder)
    out = {key: automatic[key] for key in ("mark", "main", "contrast", "flip")}
    if owner is not None:
        out |= {"main": owner["main"], "contrast": owner["contrast"], "flip": False}
        out["mark"] = owner["mark"] or out["mark"]
    return {**out, "chosen": owner is not None, "number": plate or number(folder.name)}


def _shown(folder: Path) -> dict[str, Any] | None:
    held = _HELD.get(folder)
    if held is None:
        with contextlib.suppress(OSError):
            return _automatic(folder)
    return held


def write(folder: Path, mark: Any, main: Any = None, second: Any = None) -> dict[str, Any]:
    """Keeps the owner's choice in the bot's folder; `mark` None takes it back (the automatic emblem again).
    The number stays. Returns the emblem as `read` does; LiveryError when it cannot be taken."""
    chosen = None if mark is None else checked(mark, main, second)
    file = folder / FILE
    kept = _json(file)  # OSError: another program has it, and its number would be lost
    plate = _owner(folder)[1]
    if chosen is not None:
        text = {"number": plate or number(folder.name)} | {k: chosen[k] for k in ("main", "contrast", "mark")}
        edits.save(file, json.dumps(text, indent=1))
    elif kept is not None and plate is not None:
        edits.save(file, json.dumps({"number": plate}, indent=1))
    else:
        file.unlink(missing_ok=True)
    _READ.pop(file, None)
    return read(folder)
