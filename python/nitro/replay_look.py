"""What is in a folder of Rocket League replays, read from the files alone (about a millisecond each,
nothing converted): the game sizes, the dates, the games that cannot teach a bot and why, and copies of one
game. Loads no PyTorch and keeps no player's name. A copy of replays and a convert-only pass leave out what
was found unusable here (`unusable`), and games of other sizes, without converting them to see.

A .replay file is a header and a body, each led by its length and a checksum (Unreal Engine 3's CRC-32 with
Rocket League's start value); the header is a list of named properties. Layout as documented by the open
replay parsers (boxcars, MIT); the reader here is our own."""

from __future__ import annotations

import json
import math
import struct
import threading
import zlib
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEADER_MOST = 4 * 2**20  # bytes: a longer header is no replay's
SHORTEST = 30.0  # seconds of play under which a game teaches next to nothing
FRAMES = 30.0  # replay frames a second

# Why a file cannot teach a bot, by its code: (what the page calls such files, what to do about them).
WHY: dict[str, tuple[str, str]] = {
    "empty": ("empty", "The game was closed while it saved them."),
    "cut": ("cut short", "A copy or download broke off. Copy them again if you still have the originals."),
    "damaged": ("damaged", "Their contents changed since they were saved."),
    "not_replay": ("no Rocket League replay", "Another kind of file with a replay's name."),
    "closed": ("not readable", "Another program holds them, or this PC does not let NitroLearn read them."),
    "mode": ("of another mode", "Hoops, Dropshot and others with another ball or arena."),
    "uneven": ("of 4v4 or more", "NitroLearn copies 1v1, 2v2 and 3v3."),
    "short": ("under half a minute", "Too short to learn from."),
}


class NotReplay(ValueError):
    """The file is no whole replay; the code (`WHY`) is the message."""


@dataclass(frozen=True)
class Look:
    """What one file's header says."""

    file: Path
    why: str = ""  # "" = a bot can learn from it, else a code of `WHY`
    size: int = 0  # players a team
    game: str = ""  # the game's own id: two files of one game share it
    date: str = ""  # "2024-05-17"
    seconds: float = 0.0  # of play


_MIRRORED = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))
_START = int(f"{0x10340DFE:032b}"[::-1], 2) ^ 0xFFFFFFFF


def checksum(data: bytes) -> int:
    """The checksum Rocket League writes: zlib's CRC-32 run over the bits of each byte the other way round."""
    found = zlib.crc32(data.translate(_MIRRORED), _START)
    return int(f"{found:032b}"[::-1], 2)


class _Reader:
    """The header's bytes, read from front to back; anything out of place is `struct.error` or ValueError."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, kind: str) -> Any:
        value = struct.unpack_from("<" + kind, self.data, self.at)[0]
        self.at += struct.calcsize("<" + kind)
        return value

    def text(self) -> str:
        """A string: its length with the closing 0, negative when it is UTF-16."""
        length = self.take("i")
        size = -2 * length if length < 0 else length
        if size > len(self.data) - self.at:
            raise ValueError("a text beyond the header")
        raw = self.data[self.at : self.at + size]
        self.at += size
        return raw.decode("utf-16-le" if length < 0 else "cp1252", errors="replace").rstrip("\0")

    def properties(self) -> dict[str, Any]:
        """The named values up to "None"; lists by their length alone."""
        found: dict[str, Any] = {}
        while (name := self.text()) != "None":
            kind, size = self.text(), self.take("Q")
            after = self.at + size
            if kind == "BoolProperty":
                found[name] = bool(self.take("B"))
                continue
            if kind == "ByteProperty":  # its size counts the value alone, not the name of its kind
                sort = self.text()
                found[name] = sort if sort == "None" else self.text()
                continue
            if kind == "IntProperty":
                found[name] = self.take("i")
            elif kind == "FloatProperty":
                found[name] = self.take("f")
            elif kind == "QWordProperty":
                found[name] = self.take("Q")
            elif kind in ("StrProperty", "NameProperty"):
                found[name] = self.text()
            elif kind == "StructProperty":  # its size leaves its kind's name out too
                self.text()
                after = self.at + size
            elif kind == "ArrayProperty":
                found[name] = self.take("I")  # how many; what they hold is skipped
            if after > len(self.data):
                raise ValueError("a value beyond the header")
            self.at = after
        return found


def header(data: bytes, whole_size: int | None = None) -> dict[str, Any]:
    """The named values of a whole replay's header; `NotReplay` (a code of `WHY`) for any other file.
    `whole_size`: `data` is only the front of a file of that size, whose game is not checked."""
    if not data:
        raise NotReplay("empty")
    if len(data) < 16:
        raise NotReplay("cut" if b"TAGame" in data else "not_replay")
    size, stamp = struct.unpack_from("<II", data)
    if size > HEADER_MOST or b"TAGame.Replay" not in data[8:80]:
        raise NotReplay("damaged" if not any(data[:4096]) else "not_replay")
    if len(data) < 16 + size:
        raise NotReplay("cut")
    body, body_stamp = struct.unpack_from("<II", data, 8 + size)
    front = data[8 : 8 + size]
    if checksum(front) != stamp:
        raise NotReplay("damaged")
    if (whole_size or len(data)) < 16 + size + body:
        raise NotReplay("cut")
    if whole_size is None and checksum(data[16 + size : 16 + size + body]) != body_stamp:
        raise NotReplay("damaged")
    reader = _Reader(front)
    try:
        major, minor = reader.take("I"), reader.take("I")
        if major >= 868 and minor >= 18:
            reader.take("I")  # the version of its network part
        reader.text()
        return reader.properties()
    except (struct.error, ValueError) as err:
        raise NotReplay("damaged") from err


def _seconds(values: dict[str, Any]) -> float:
    """How long the replay runs, from its frames; its own clock where it has no frames noted."""
    rate = values.get("RecordFPS") or FRAMES
    frames, played = values.get("NumFrames"), values.get("TotalSecondsPlayed")
    if isinstance(frames, int) and frames > 0 and isinstance(rate, float) and math.isfinite(rate):
        return frames / min(max(rate, 1.0), FRAMES)  # the game saves 30 a second at most, whatever it notes
    return float(played) if isinstance(played, float) and math.isfinite(played) else math.inf


# Arenas of modes with another ball or another shape, by the start of their names.
_OTHER_MODES = ("hoops", "shattershot", "throwback", "ko_", "labs_")
# What only other games have among the names a replay lists: Rumble's power-ups, and other balls.
_OTHER_GAMES = (
    b"Archetypes.SpecialPickups.",
    *(b"Archetypes.Ball." + n for n in (b"Ball_BasketBall", b"Ball_Puck", b"Ball_Breakout", b"Ball_God")),
    b"Archetypes.Ball.CubeBall",
)


def look_at(file: Path, whole: bool = True) -> Look:
    """`whole`: check the game itself too, which reads all of the file; else its header alone."""
    try:
        with file.open("rb") as opened:
            data = opened.read(-1 if whole else 8)
            if not whole and len(data) == 8:
                data += opened.read(min(struct.unpack_from("<I", data)[0], HEADER_MOST) + 8)
            size_here = opened.seek(0, 2)
    except OSError:
        return Look(file, "closed")
    try:
        values = header(data, None if whole else size_here)
    except NotReplay as problem:
        return Look(file, str(problem))
    size, arena = values.get("TeamSize"), str(values.get("MapName", "")).lower()
    size = size if isinstance(size, int) else 0
    seconds = _seconds(values)
    why = ""
    if arena.startswith(_OTHER_MODES) or any(sign in data for sign in _OTHER_GAMES):
        why = "mode"
    elif not 1 <= size <= 3:
        why = "uneven"
    elif seconds < SHORTEST:
        why = "short"
    game = str(values.get("MatchGuid") or values.get("MatchGUID") or values.get("Id") or "")
    date = str(values.get("Date", ""))[:10]
    return Look(file, why, size, game, date, seconds if math.isfinite(seconds) else 0.0)


# ---------- what was seen before, so a folder is read once ----------
RULES = (
    2  # raised when `look_at` judges a file otherwise than before: what was seen by older rules is read again
)


class Seen:
    """`looked.jsonl` beside the converted replays: a line per file, [path, bytes, time, why, size, game,
    date, seconds, RULES]. A file that changed since is read again. It stays on this computer (git ignores
    the folder)."""

    def __init__(self, file: Path) -> None:
        self.file = file
        self.known: dict[str, list[Any]] = {}
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:  # cut short by a crash
                continue
            if isinstance(entry, list) and len(entry) == 9 and entry[8] == RULES:
                self.known[str(entry[0])] = entry

    def get(self, file: Path) -> Look | None:
        entry = self.known.get(str(file))
        if entry is None:
            return None
        try:
            stat = file.stat()
        except OSError:
            return None
        if entry[1:3] != [stat.st_size, stat.st_mtime_ns]:
            return None
        return Look(file, *entry[3:8])

    def add(self, looks: Iterable[Look]) -> None:
        lines = []
        for look in looks:
            if look.why == "closed":
                continue  # may open the next time
            try:
                stat = look.file.stat()
            except OSError:
                continue
            entry = [str(look.file), stat.st_size, stat.st_mtime_ns, look.why, look.size, look.game]
            entry += [look.date, round(look.seconds, 1), RULES]
            self.known[str(look.file)] = entry
            lines.append(json.dumps(entry, separators=(",", ":")) + "\n")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.open("a", encoding="utf-8") as out:
            out.write("".join(lines))


def seen(out: Path | None = None) -> Seen:
    from nitro import replays

    return Seen((out or replays.OUT) / "looked.jsonl")


def look_through(
    files: list[Path],
    known: Seen,
    tell: Callable[[int], None] = lambda _: None,
    stop: threading.Event | None = None,
) -> list[Look]:
    """Looks at `files` in their order, several at once; `tell` hears how many are done. Ends early
    once `stop` is set (what was read is kept)."""
    out: list[Look] = []
    fresh: list[Look] = []

    def one(file: Path) -> tuple[Look, bool]:
        before = known.get(file)
        return (before, False) if before is not None else (look_at(file), True)

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="look") as pool:
        try:
            for at in range(0, len(files), 64):
                if stop is not None and stop.is_set():
                    break
                for look, new in pool.map(one, files[at : at + 64]):
                    out.append(look)
                    if new:
                        fresh.append(look)
                tell(len(out))
        finally:
            if fresh:
                known.add(fresh)
    return out


def copies(looks: Iterable[Look]) -> set[Path]:
    """The files that hold a game an earlier one of `looks` holds too."""
    games: set[str] = set()
    out = set()
    for look in looks:
        if look.why or not look.game:
            continue
        if look.game in games:
            out.add(look.file)
        games.add(look.game)
    return out


def summary(looks: list[Look]) -> dict[str, Any]:
    """What the page says of them: "sizes" (usable games by size), "hours" of play by size, "bad" (by reason:
    how many and up to 200 file names), "copies", and the "first" and "last" day."""
    again = copies(looks)
    good = [look for look in looks if not look.why and look.file not in again]
    by_why: dict[str, list[str]] = {}
    for look in looks:
        if look.why:
            by_why.setdefault(look.why, []).append(look.file.name)
    if again:
        by_why["copy"] = sorted(file.name for file in again)
    days = sorted(look.date for look in good if look.date)
    hours: dict[str, float] = {}
    for look in good:
        size = f"{look.size}v{look.size}"
        hours[size] = hours.get(size, 0.0) + look.seconds / 3600
    return {
        "found": len(looks),
        "good": len(good),
        "sizes": dict(sorted(Counter(f"{look.size}v{look.size}" for look in good).items())),
        "hours": {size: round(count, 1) for size, count in hours.items()},
        "bad": [
            {
                "why": why,
                "what": _WHY[why][0],
                "about": _WHY[why][1],
                "count": len(names),
                "files": names[:200],
            }
            for why, names in sorted(by_why.items(), key=lambda item: -len(item[1]))
        ],
        "first": days[0] if days else "",
        "last": days[-1] if days else "",
    }


_WHY = WHY | {"copy": ("there twice", "The same game again. One of each is enough.")}


def unusable(files: Iterable[Path], wanted: Iterable[int], known: Seen) -> set[Path]:
    """Of `files` (.replay files; others are passed over), those a copy of the game sizes `wanted` cannot use:
    broken ones, other sizes, copies. One never looked at is judged by its header alone, and one whose header
    cannot be read is left to the converter, which has the last word."""
    sizes = set(wanted)

    def look(file: Path) -> Look | None:
        seen = known.get(file)
        if seen is None:
            seen = look_at(file, whole=False)
            return seen if seen.size else None
        # One that another program held then may be read when its turn comes.
        return None if seen.why == "closed" else seen

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="look") as pool:
        looks = [k for k in pool.map(look, [file for file in files if file.suffix == ".replay"]) if k]
    return {k.file for k in looks if k.why or k.size not in sizes} | copies(looks)
