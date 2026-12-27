"""Going back to an earlier save of a stopped bot, and putting the training after it back.

Everything made after the save (saves, past versions, exploiters, the rows of metrics.csv, ratings) moves
into `runs/<bot>/set-aside/<id>/`, laid out as a run folder; the trainer then carries on from the newest save
left, as always. Nothing is deleted.

The order that makes a crash, a power cut or two presses at once harmless:
- the bot's own lock (running.json, as a trainer's) is held throughout, so nothing else trains or moves it;
- the copies and cut-off rows are written first, in a `.partial` folder; the bot is as it was until then;
- going_back.json, holding the whole record, is the point of no return: from there it is always finished
  forward (`finish`, by the next start or the next press), and each step can be done twice;
- a folder Windows will not move (open in another program) has every move undone and nothing changed;
- of a set-aside folder only what going back itself wrote is ever deleted (`_delete`), and only once none of
  the bot's moved files is in it: what a person put there stays.

went_back.jsonl keeps every going back and putting back, in order: which set-aside training fits on the
present line of saves is worked out from it (`_lines_of`)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from nitro import exploiter_folders, ladder, measured, settings_history
from nitro.runs import RunFolder, _size

log = logging.getLogger(__name__)

FOLDER = "set-aside"  # in the run folder: one folder per going back
JOURNAL = "going_back.json"  # in the run folder while it is under way
HISTORY = "went_back.jsonl"
RECORD = "record.json"  # in a set-aside folder
NEW_SETTINGS = "settings.new.toml"
EXPLOITERS = "exploiter-records"  # the exploiter.json of the exploiters that stayed
COMMAND = "saves"  # running.json's command meanwhile
_KEPT = "kept"  # nitro.runs: a save with this file is never pruned

_LOGS = ("metrics.csv", "pool/games.csv")  # long: cut in place
_AS_IS = ("settings.toml", "run.json", "farming.json")  # copied; the trainer writes them anew
_CUT = ("strength.json", measured.FILE, "gauntlet.json", settings_history.FILE)
_CUT_TOO = ("skills*.csv", "weakness*.json")
# What the training itself writes about its newest state: it goes along, and is made anew.
_REMADE = (
    "report.html",
    "lesson_progress.json",
    "wandb_run.json",
    f"{exploiter_folders.FOLDER}/{exploiter_folders.NEXT}",
)
_SAVE = re.compile(r"^\d{12}$")
_TRIES, _PAUSE = 50, 0.1  # Windows refuses to move what a virus scanner reads for a moment
_SPARE = 64_000_000
_CLAIMING = threading.Lock()


class GoBackError(ValueError):
    """Why it cannot go back (or be put back) now, in plain words."""


# ---------- small, repeatable steps on disk ----------
def _patient(action: Callable[[], Any]) -> None:
    for left in reversed(range(_TRIES)):
        try:
            action()
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(_PAUSE)


def _write(path: Path, data: bytes) -> None:
    """Writes `path` whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    _patient(lambda: os.replace(partial, path))


def _bytes(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


def _restore(path: Path, copy: Path) -> None:
    data = _bytes(copy)
    if data is not None and _bytes(path) != data:  # none: deleted from the set-aside folder by hand
        _write(path, data)


def _write_json(path: Path, data: Any) -> None:
    _write(path, json.dumps(data, indent=1).encode())


def _settle(folder: Path) -> None:
    """Has the disk keep the names written in `folder` so far before anything after them (not on Windows,
    which has no such call and writes them in order)."""
    if os.name == "nt":
        return
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _move(source: Path, target: Path, over: bool = False) -> None:
    """Moves a file or folder unless that is done already; never onto something there, unless `over`."""
    if not os.path.lexists(source):
        return
    if not over and os.path.lexists(target):
        raise FileExistsError(f"{target} is there already")
    target.parent.mkdir(parents=True, exist_ok=True)
    _patient(lambda: os.replace(source, target))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------- cutting files at a step ----------
def _header(path: Path) -> tuple[bytes, int | None]:
    """A log's first line, and which column holds the agent steps (None for a log without: an old one)."""
    with path.open("rb") as file:
        line = file.readline()
    names = next(csv.reader([line.decode("utf-8-sig", errors="replace")]), [])
    return line, names.index("agent_steps") if "agent_steps" in names else None


def find_cut(path: Path, steps: int) -> int | None:
    """The byte where the log's first row past `steps` begins (its size when none is), found by halving: its
    rows are in step order. A row cut short counts as past. None when it has no such rows to cut."""
    header, column = _header(path)
    if column is None:
        return None
    size = path.stat().st_size

    def past(line: bytes) -> bool | None:
        """Whether a line lies past `steps`; None when it does not say (an empty or short one)."""
        if not line.endswith(b"\n"):
            return True
        text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        cells = next(csv.reader([text]), []) if '"' in text else text.split(",")
        if len(cells) <= column or not cells[column].strip():
            return None
        try:
            return float(cells[column]) > steps
        except ValueError:
            raise GoBackError(
                f"{path} has a row whose agent_steps is not a number ('{cells[column][:40]}'): mend or "
                "delete that row first"
            ) from None

    with path.open("rb") as file:
        low, high = len(header), size  # rows before low stay; no row beginning in [high, size) is asked again
        while low < high:
            middle = (low + high) // 2
            if middle > low:
                file.seek(middle - 1)
                file.readline()  # to the end of the line `middle` lies in
            else:
                file.seek(low)
            begin = file.tell()
            line, says = b"", None
            while begin < high and says is None:
                line = file.readline()
                says = past(line)
                if says is None:
                    begin += len(line)
            if begin >= high or says:
                high = middle
            else:
                low = begin + len(line)
        file.seek(low)
        while (line := file.readline()) and past(line) is None:  # lines that say nothing stay
            low += len(line)
    return low


def _copy_tail(log_file: Path, tail: Path, cut: int) -> None:
    """The log's header and its rows from byte `cut` on, as a log of their own."""
    tail.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("rb") as source, tail.open("wb") as out:
        out.write(source.readline())
        source.seek(cut)
        shutil.copyfileobj(source, out, 1 << 22)
        out.flush()
        os.fsync(out.fileno())


def _cut_log(log_file: Path, tail: Path, cut: int) -> None:
    """Drops the rows from byte `cut` on, once `tail` holds every one of them."""
    size = log_file.stat().st_size
    if size <= cut:
        return
    if not tail.is_file() or tail.stat().st_size != len(_header(log_file)[0]) + size - cut:
        _copy_tail(log_file, tail, cut)
    _patient(lambda: os.truncate(log_file, cut))


def _join_log(log_file: Path, tail: Path, steps: int) -> None:
    """The log's rows up to `steps`, then `tail`'s: byte for byte as before when its columns still are; with
    other columns now (a reward added or removed), under both sets of them."""
    if not tail.is_file():
        return
    if not log_file.is_file():
        _write(log_file, tail.read_bytes())
        return
    old, new = _header(tail)[0], _header(log_file)[0]
    cut = find_cut(log_file, steps)
    if old == new and cut is not None:
        with tail.open("rb") as source, log_file.open("r+b") as out:
            source.readline()
            out.seek(cut)
            shutil.copyfileobj(source, out, 1 << 22)
            out.truncate()
            out.flush()
            os.fsync(out.fileno())
        return
    first, second = (next(csv.reader([line.decode("utf-8-sig")]), []) for line in (old, new))
    columns = first + [name for name in second if name not in first]
    partial = log_file.with_name(log_file.name + ".partial")
    with partial.open("wb") as out:
        out.write(_csv_line(columns))
        for file, names, end in ((log_file, second, cut), (tail, first, None)):
            places = [names.index(name) if name in names else len(names) for name in columns]
            whole = places[: len(names)] == list(range(len(names)))  # its cells as they are, then empty ones
            empty = b"," * (len(columns) - len(names)) + b"\r\n"
            with file.open("rb") as raw:
                data = _lines(raw, end)
                next(data, None)
                for line in data:
                    text = line.rstrip(b"\r\n")
                    plain = b'"' not in text
                    if plain and whole and text.count(b",") == len(names) - 1:
                        out.write(text + empty)
                    elif text:
                        row = text.split(b",") if plain else _cells(text)
                        row = [*row[: len(names)], *[b""] * (len(names) + 1 - len(row))]
                        line = b",".join([row[i] for i in places])
                        out.write(line + b"\r\n" if plain else _csv_line([row[i].decode() for i in places]))
        out.flush()
        os.fsync(out.fileno())
    _patient(lambda: os.replace(partial, log_file))


def _csv_line(cells: Sequence[str]) -> bytes:
    out = io.StringIO(newline="")
    csv.writer(out).writerow(cells)
    return out.getvalue().encode("utf-8")


def _cells(line: bytes) -> list[bytes]:
    return [cell.encode("utf-8") for cell in next(csv.reader([line.decode("utf-8")]), [])]


def _lines(file: Any, end: int | None) -> Iterator[bytes]:
    """The file's lines, up to byte `end` when given."""
    at = 0
    while (end is None or at < end) and (line := file.readline()):
        at += len(line)
        yield line


def _cut_text(name: str, text: str, steps: int) -> str | None:
    """A small file without what was noted after `steps`; None when nothing goes (or it does not read)."""

    def late(entry: Any) -> bool:
        at = entry.get("agent_steps") if isinstance(entry, dict) else None
        return isinstance(at, int | float) and at > steps

    try:
        if name.endswith(".csv"):
            rows = list(csv.reader(io.StringIO(text, newline="")))
            if not rows or "agent_steps" not in rows[0]:
                return None
            at = rows[0].index("agent_steps")
            kept = [r for i, r in enumerate(rows) if not i or len(r) <= at or not _above(r[at], steps)]
            if len(kept) == len(rows):
                return None
            out = io.StringIO(newline="")
            csv.writer(out).writerows(kept)
            return out.getvalue()
        if name.endswith(".jsonl"):
            # A line at `steps` itself is a change made there: of the training after it.
            lines = text.splitlines(keepends=True)
            # A result of that save (measured) is not.
            last = steps if name == measured.FILE else steps - 1
            stay = [line for line in lines if not _above(_steps_of(line), last)]
            return None if len(stay) == len(lines) else "".join(stay)
        data = json.loads(text)
        if isinstance(data, list):
            less: Any = [entry for entry in data if not late(entry)]
        elif isinstance(data, dict):
            less = {k: [e for e in v if not late(e)] if isinstance(v, list) else v for k, v in data.items()}
        else:
            return None
        return None if less == data else json.dumps(less, indent=1)
    except (ValueError, csv.Error):
        return None


def _steps_of(line: str) -> str:
    try:
        return str(json.loads(line)["steps"])
    except (ValueError, KeyError, TypeError):
        return ""


def _above(cell: str, steps: int) -> bool:
    try:
        return float(cell) > steps
    except ValueError:
        return False


# ---------- what was set aside, and how it fits together ----------
def history(root: Path) -> list[dict[str, Any]]:
    """Every going back ({"id", "at", "to", "from", "pool"}) and putting back ({"put_back": id, "at",
    "pool"}), in order. "pool": the past versions there were then."""
    try:
        text = (root / HISTORY).read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and ("put_back" in entry or {"id", "to"} <= entry.keys()):
            out.append(entry)
    return out


def _events(root: Path) -> list[dict[str, Any]]:
    """`history`, with the set-aside folders it does not name (it was deleted by hand) at their time."""
    known = history(root)
    ids = {e.get("id", e.get("put_back")) for e in known}
    lost = [r for r in _records(root).values() if r["id"] not in ids]
    return known + sorted(lost, key=lambda r: float(r.get("at", 0)))


def _records(root: Path) -> dict[str, dict[str, Any]]:
    """The record of every set-aside folder there is, by its id."""
    found = {}
    folder = root / FOLDER
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        record = _read_json(path / RECORD)
        if record is not None and record.get("id") == path.name and "to" in record:
            found[path.name] = record
    return found


# Saves of one stretch of training: after which step, up to which, and the going back it was trained after.
_Piece = tuple[float, float, str]


def _lines_of(events: Sequence[dict[str, Any]]) -> tuple[list[_Piece], dict[str, tuple[int, list[_Piece]]]]:
    """The present line of saves, and every set-aside one: the step it follows on from and its pieces. Two
    saves at one step can be of different training, so a step alone does not say what fits where."""
    now: list[_Piece] = [(-1, float("inf"), "")]
    aside: dict[str, tuple[int, list[_Piece]]] = {}
    for event in events:
        if "put_back" in event:
            if (found := aside.pop(event["put_back"], None)) is None:
                continue
            to, pieces = found
            now = [(a, min(b, to), who) for a, b, who in now if a < to] + pieces[1:]
        else:
            to = int(event["to"])
            under = next((p for p in now if p[0] < to <= p[1]), now[0])
            after = [(max(a, to), b, who) for a, b, who in now if b > to]
            aside[str(event["id"])] = (to, [under, *after])  # the piece it follows on from comes first
            now = [(a, min(b, to), who) for a, b, who in now if a < to]
            now.append((to, float("inf"), str(event["id"])))
    return now, aside


def _why_not(root: Path, ident: str) -> str:
    """Why the training set aside as `ident` cannot be put back now ("" when it can)."""
    records = _records(root)
    if ident not in records:
        return "Its set-aside folder is not there any more"
    saves = [name for name in records[ident]["moves"] if name.startswith("checkpoints/")]
    if saves and not any(os.path.lexists(root / FOLDER / ident / name) for name in saves):
        return "Its saves are not in its set-aside folder any more"
    now, aside = _lines_of(_events(root))
    to = int(records[ident]["to"])
    if ident in aside:
        under = aside[ident][1][0][2]

        def holds(pieces: Sequence[_Piece]) -> bool:
            return any(who == under and a < to <= b for a, b, who in pieces)

        if not holds(now):
            for other, (_, pieces) in aside.items():
                if other != ident and holds(pieces[1:]):
                    if other in records:
                        return f"First put back {_what(records[other])}"
                    break
            return (
                f"The save it follows on from (at {_short(to)} steps) was in a set-aside folder that is not "
                "there any more. Its own saves are still in its folder"
            )
    if not (RunFolder(root).checkpoints / f"{to:012d}" / "state.pt").is_file():
        return f"The save it follows on from (at {_short(to)} steps) is not there any more"
    return ""


def _short(steps: int) -> str:
    from nitro.dashboard import bots

    return bots._short(steps)


def _what(record: dict[str, Any]) -> str:
    day = time.strftime("%b %d, %H:%M", time.localtime(float(record.get("at", 0))))
    to, reached = int(record["to"]), int(record.get("from", record["to"]))
    return f"the training from {_short(to)} to {_short(reached)} steps (set aside {day})"


def _its_saves(home: Path, record: dict[str, Any]) -> list[int]:
    """The saves in the set-aside folder that would come back: a person may have deleted some for the space,
    or made others there."""
    return [
        int(p.name)
        for p in RunFolder(home).complete_checkpoints()
        if f"checkpoints/{p.name}" in record["moves"]
    ]


def _deleted(home: Path, record: dict[str, Any]) -> list[str]:
    """What is not in the set-aside folder any more, in words: it cannot come back."""
    gone = [name for name in record["moves"] if not os.path.lexists(home / name)]
    kinds = (
        ("checkpoints/", "save"),
        ("pool/", "past version"),
        (f"{exploiter_folders.FOLDER}/", "exploiter"),
    )
    counts = [(sum(name.startswith(folder) for name in gone), what) for folder, what in kinds]
    words = [f"{n} {what}{'s' if n > 1 else ''}" for n, what in counts if n]
    files = [*record["cuts"], *record["copied"], *record["files"]]
    return words + [name for name in files if name != "run.json" and not (home / name).is_file()]


def stretches(root: Path) -> list[dict[str, Any]]:
    """The training set aside, newest first: {"id", "at", "to", "from", "saves", "bytes", "can", "why"}."""
    back = {e["put_back"] for e in history(root) if "put_back" in e}
    out = []
    for ident, record in _records(root).items():
        if ident in back:
            continue
        home = root / FOLDER / ident
        why, saves = _why_not(root, ident), _its_saves(home, record)
        out.append(
            {
                "id": ident,
                "at": record.get("at"),
                "to": int(record["to"]),
                "from": max(saves, default=int(record.get("from", record["to"]))),
                "saves": len(saves),
                "bytes": _size(home),
                "can": not why,
                "why": why,
            }
        )
    return sorted(out, key=lambda s: float(s["at"] or 0), reverse=True)


def dropped_up_to(root: Path) -> int | None:
    """The furthest step the bot went back to, or None: the training past it may have dropped past versions
    from before it, which are gone for good (nitro.selfplay says so instead of warning)."""
    return max((int(e["to"]) for e in history(root) if "to" in e), default=None)


def left_no_versions(root: Path) -> bool:
    """Whether the last going back (or putting back) itself left the bot without past versions: every one
    from before that save had been dropped as it trained on. Else an empty pool/ was lost some other way."""
    return bool(lines := history(root)) and lines[-1].get("pool") == 0


def _versions(root: Path) -> set[int]:
    return {int(p.stem) for p in (root / "pool").glob("*.pt") if p.stem.isdigit()}


# ---------- whether it can be done now ----------
def unfinished(root: Path) -> str:
    """What was cut short and waits to be finished, in words ("" for nothing)."""
    journal = _read_json(root / JOURNAL)
    try:
        to = int(journal["record"]["to"]) if journal is not None else None
    except (KeyError, TypeError, ValueError):
        to = None
    if journal is None or to is None:
        return f"{JOURNAL} in its folder cannot be read" if (root / JOURNAL).exists() else ""
    if journal["what"] == "go back":
        return f"Going back to its save at {_short(to)} steps was cut short"
    return f"Putting back its training after {_short(to)} steps was cut short"


def going_on(root: Path) -> bool:
    """Whether a going back or putting back holds the bot this moment."""
    from nitro.dashboard import bots

    state = bots.running(RunFolder(root))
    return state is not None and state.get("command") == [COMMAND]


def _taken(root: Path) -> str:
    if going_on(root):
        return f"{root.name} is going back to a save, or having training put back, just now: wait a moment"
    return f"{root.name} is training: stop it first"


def refusal(root: Path) -> str:
    """Why the bot's saves must stay as they are now ("" when nothing speaks against going back)."""
    from nitro import keeper
    from nitro.dashboard import bots

    folder, name = RunFolder(root), root.name
    if not folder.info.is_file():
        return f"There is no bot called {name}"
    if bots.running(folder) is not None:
        return _taken(root)
    return _refusal_held(root) or (
        f"{name} is kept training by its auto restart: stop it first" if keeper.alive(folder) else ""
    )


def _refusal_held(root: Path) -> str:
    """`refusal` but for who trains it (asked again once the bot's lock is held)."""
    folder, name = RunFolder(root), root.name
    if folder.copy_so_far() is not None:
        return f"{name} is still learning from replays: finish that first"
    for part in (folder.checkpoints, root / "pool", root / exploiter_folders.FOLDER, root / FOLDER):
        if part.is_dir() and part.stat().st_dev != root.stat().st_dev:
            return (
                f"{part} is on another drive than the bot's folder, so its saves cannot be moved in one "
                "step: move that folder back into the bot's folder first"
            )
    try:
        exploiter_folders.exploiters(root)
    except exploiter_folders.ExploiterError as err:
        return str(err)
    return ""


@contextlib.contextmanager
def _held(root: Path) -> Iterator[None]:
    """Holds the bot's lock, a trainer's own, so nothing trains, packs, renames or deletes it meanwhile. No
    "started" in it: a PC switched off now did not cut a training short."""
    from nitro.dashboard import bots

    got: list[bool] = []
    holder = {"pid": os.getpid(), "command": [COMMAND], "job": "", "bot": root.name}
    try:
        with _CLAIMING:  # patient: the dashboard may be reading a leftover lock this moment (Windows)
            _patient(lambda: got.append(bots.claim(RunFolder(root), holder)))
    except OSError as err:
        raise GoBackError(f"{root / bots.RUNNING} cannot be written ({err.strerror or err})") from None
    if not got[-1]:
        raise GoBackError(_taken(root))
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            _patient(lambda: (root / bots.RUNNING).unlink(missing_ok=True))


def went_elsewhere(root: Path, turns: int | None) -> str:
    """Asked by a trainer once it holds the bot: why the save it loaded may not be the one to train on from.
    `turns`: `len(history(root))` before it loaded it (None: not asked)."""
    if (root / JOURNAL).exists():
        return f"{unfinished(root)}. Start it again: that finishes it first"
    if turns is not None and turns != len(history(root)):
        return f"'{root.name}' went to another save while it was starting. Start it again"
    return ""


# ---------- what goes ----------
def _later(root: Path, to: int, stayed: Sequence[int] | None = None) -> list[str]:
    """The saves, past versions and exploiters made after `to`, newest first, by their paths in the run
    folder. `stayed`: the exploiters there were then (one begun at `to` itself since is of the training
    after it)."""
    out = []
    folder = RunFolder(root)
    if folder.checkpoints.is_dir():
        names = sorted((p.name for p in folder.checkpoints.iterdir() if _SAVE.match(p.name)), reverse=True)
        out += [f"checkpoints/{name}" for name in names if int(name) > to]
    pool = root / "pool"
    if pool.is_dir():
        found = sorted((p for p in pool.glob("*.pt") if p.stem.isdigit()), key=lambda p: -int(p.stem))
        out += [f"pool/{p.name}" for p in found if int(p.stem) > to]
    for e in reversed(exploiter_folders.exploiters(root)):
        if e.paused_at > to or (stayed is not None and e.number not in stayed):
            out.append(f"{exploiter_folders.FOLDER}/{e.folder.root.name}")
    return out


def _small(root: Path) -> list[str]:
    """The small files a set-aside folder keeps whole."""
    names = [name for name in (*_AS_IS, *_CUT) if (root / name).is_file()]
    return names + sorted(p.name for pattern in _CUT_TOO for p in root.glob(pattern) if p.is_file())


def _remade(root: Path, to: int) -> list[str]:
    names = [name for name in _REMADE if (root / name).is_file()]
    return names


def _cuts(root: Path, to: int) -> dict[str, int]:
    found = {}
    for name in _LOGS:
        if (root / name).is_file() and (cut := find_cut(root / name, to)) is not None:
            found[name] = cut
    return found


def _tail_bytes(root: Path, cuts: dict[str, int]) -> int:
    return sum((root / name).stat().st_size - cut for name, cut in cuts.items())


def _room(root: Path, need: int) -> None:
    free = shutil.disk_usage(root).free
    if free < need + _SPARE:
        raise GoBackError(
            f"It needs about {_gb(need + _SPARE)} free on this drive for a moment, and {_gb(free)} is free"
        )


def _gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def _writable(root: Path, names: Sequence[str]) -> None:
    """Refuses while another program holds one of the files (Excel on metrics.csv): nothing is changed yet."""
    for name in names:
        try:
            with (root / name).open("r+b"):
                pass
        except FileNotFoundError:
            continue
        except OSError as err:
            raise GoBackError(
                f"{root / name} cannot be written ({err.strerror or err}): close the program that has it "
                "open. Nothing was changed"
            ) from None


def _load(root: Path, to: int) -> dict[str, Any]:
    """The save at `to`, read whole (without PyTorch)."""
    folder = RunFolder(root)
    saves = [int(p.name) for p in folder.complete_checkpoints()]
    if to not in saves:
        raise GoBackError(f"{root.name} has no save at {to:,} steps")
    if to == saves[-1]:
        raise GoBackError(f"{root.name} is at that save already")
    return _whole(root, to)


def _whole(root: Path, to: int) -> dict[str, Any]:
    """The save at `to` without its numbers, once every byte of it was read: PyTorch's files hold a checksum
    of each part."""
    from nitro.dashboard import bots

    file = _save(root, to) / "state.pt"
    try:
        with zipfile.ZipFile(file) as archive:
            damaged = archive.testzip() is not None
    except OSError as err:
        raise GoBackError(
            f"The save at {to:,} steps cannot be opened now ({err.strerror or err}): another program may be "
            "using it. Try again in a moment, or pick another one"
        ) from None
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError):
        damaged = True
    state = {} if damaged else bots._state(file)
    if not {"agent_steps", "settings"} <= state.keys():
        raise GoBackError(f"The save at {to:,} steps is damaged or cut short. Pick another one")
    return state


# ---------- going back ----------
def plan(root: Path, to: int) -> dict[str, Any]:
    """What going back to the save at `to` would do, for the person to confirm. Reads that save whole."""
    from nitro import saved_settings

    if why := refusal(root) or unfinished(root):
        raise GoBackError(why)
    state = _load(root, to)
    choices = _choices(root, state)
    if choices.today and choices.saved:
        raise GoBackError(f"It could not train on from there. {choices.today}. {choices.saved}")
    moves = _later(root, to)
    going = [root / name for name in moves]
    size = sum(_size(path) if path.is_dir() else path.stat().st_size for path in going)
    rated = (state.get("selfplay") or {}).get("ratings") or {}
    versions = _versions(root)
    newest = _reached(root, to)
    return {
        "to": to,
        "from": newest,
        "steps": newest - to,
        "saves": sum(name.startswith("checkpoints/") for name in moves),
        "exploiters": sum(name.startswith(exploiter_folders.FOLDER) for name in moves),
        "bytes": size + _tail_bytes(root, _cuts(root, to)),
        "lost_versions": sum(int(steps) not in versions for steps in rated),
        "settings": saved_settings.as_json(choices),
    }


def _choices(root: Path, state: dict[str, Any]) -> Any:
    from nitro import saved_settings
    from nitro.config.loader import ConfigError

    try:
        return saved_settings.choices(RunFolder(root), state)
    except ConfigError as err:
        raise GoBackError(f"Its settings file has a mistake: fix that first. {err}") from None
    except (OSError, UnicodeDecodeError) as err:
        raise GoBackError(f"Its settings file cannot be read ({err}): fix that first") from None


def _reached(root: Path, to: int) -> int:
    """The newest save's steps, or with none after `to` its newest row's."""
    saves = RunFolder(root).complete_checkpoints()
    newest = int(saves[-1].name) if saves else to
    if newest > to or not (root / "metrics.csv").is_file():
        return newest
    from nitro.dashboard import bots

    return max(newest, int(bots.newest(RunFolder(root)).get("agent_steps", 0)))


def go_back(root: Path, to: int, settings: str = "") -> str:
    """Takes the stopped bot back to its save at `to`; returns the set-aside folder's id. `settings`:
    "today" or "save", which one it then trains with ("" only when they do not differ)."""
    root = Path(root)
    if why := refusal(root):
        raise GoBackError(why)
    with _held(root):
        _finish_held(root)
        if why := _refusal_held(root):
            raise GoBackError(why)
        choices = _choices(root, _load(root, to))
        if settings not in ("", "today", "save"):
            raise GoBackError(f"'{settings}' is no choice of settings: today or save")
        if choices.differences and not settings:
            raise GoBackError("Choose the settings it should train with: that save's or today's")
        if why := choices.saved if settings == "save" else choices.today:
            raise GoBackError(f"Those settings cannot be used. {why}")
        text = choices.restored.text if settings == "save" and choices.restored else None
        return _go_back_held(root, to, text)


def _go_back_held(root: Path, to: int, settings: str | None, stayed: Sequence[int] | None = None) -> str:
    try:
        record = _prepare(root, to, settings, stayed)
        _write_json(root / JOURNAL, {"what": "go back", "record": record})
        _settle(root)
    except OSError as err:
        if not (root / JOURNAL).exists():
            _tidy(root)
            raise GoBackError(f"The copies could not be written ({err}). Nothing was changed") from None
        raise
    _apply(root, record, fresh=True)
    return str(record["id"])


def _new_id(root: Path) -> str:
    used = {str(e.get("id")) for e in history(root)}
    now = ident = time.strftime("%Y%m%d-%H%M%S")
    k = 1
    while ident in used or any(root.glob(f"{FOLDER}/{ident}*")):
        k += 1
        ident = f"{now}-{k}"
    return ident


def _prepare(root: Path, to: int, settings: str | None, stayed: Sequence[int] | None) -> dict[str, Any]:
    """The set-aside folder with every copy and cut-off row in it, before anything of the bot is touched."""
    moves, files, small = _later(root, to, stayed), _remade(root, to), _small(root)
    cuts = _cuts(root, to)
    _writable(root, [*cuts, *small, *files])
    _room(root, _tail_bytes(root, cuts))
    ident = _new_id(root)
    partial = root / FOLDER / f"{ident}.partial"
    partial.mkdir(parents=True)
    for name, cut in cuts.items():
        _copy_tail(root / name, partial / name, cut)
    for name in small:
        _write(partial / name, (root / name).read_bytes())
    stay = []
    for e in exploiter_folders.exploiters(root):
        if f"{exploiter_folders.FOLDER}/{e.folder.root.name}" not in moves:
            stay.append(e.number)
            info = (e.folder.root / exploiter_folders.INFO).read_bytes()
            _write(partial / EXPLOITERS / f"{e.folder.root.name}.json", info)
    if settings is not None:
        _write(partial / NEW_SETTINGS, settings.encode("utf-8"))
    record = {
        "format": 1,
        "id": ident,
        "at": time.time(),
        "to": to,
        "from": _reached(root, to),
        "moves": moves,
        "files": files,
        "cuts": cuts,
        "copied": small,
        "exploiters": stay,
        "kept_here": not (_save(root, to) / _KEPT).exists(),
        "settings": "today" if settings is None else "save",
    }
    _write_json(partial / RECORD, record)
    _settle(partial)
    _settle(partial.parent)
    return record


def _save(root: Path, steps: int) -> Path:
    return RunFolder(root).checkpoints / f"{steps:012d}"


class _Refused(Exception):
    """A move Windows refused; every move before it was undone."""


def _move_all(pairs: list[tuple[Path, Path]], fresh: bool) -> None:
    """Moves every pair, or with `fresh` none of them: one refused then has the earlier ones moved back."""
    for source, target in pairs:
        try:
            _move(source, target)
        except OSError as err:
            why = f"{source} could not be moved ({err.strerror or err}). Another program may have it open"
            if not fresh:
                raise GoBackError(f"{why}: close that, then press Finish") from None
            try:
                for before, after in reversed(pairs):
                    if os.path.lexists(after) and not os.path.lexists(before):
                        _move(after, before)
            except OSError:
                raise GoBackError(f"{why}. It is part way: close that, then press Finish") from None
            raise _Refused(f"{why}: close that and try again. Nothing was changed") from None


def _copies(home: Path) -> list[str]:
    """What going back itself wrote into a set-aside folder but its record, by the record; without one (the
    PC went off before it was written, so nothing was moved yet) every file going back writes there."""
    if (record := _read_json(home / RECORD)) is not None:
        stayed = [f"{EXPLOITERS}/{number}.json" for number in record.get("exploiters", ())]
        names = [*record.get("cuts", ()), *record.get("copied", ()), *stayed, NEW_SETTINGS]
    elif home.name.endswith(".partial") and not any(home.rglob("*.pt")):
        patterns = [f"{p}{end}" for p in (*_CUT_TOO, f"{EXPLOITERS}/[0-9]*.json") for end in ("", ".partial")]
        found = [p.relative_to(home).as_posix() for pattern in patterns for p in home.glob(pattern)]
        names = [*_LOGS, *_AS_IS, *_CUT, NEW_SETTINGS, *found]
    else:
        return []
    return [*names, *(f"{name}.partial" for name in (*names, RECORD))]  # half written ones


def _delete(home: Path) -> None:
    """Takes away what going back itself wrote into a set-aside folder, and the folder once it is empty; not
    while anything of the bot that was moved into it is still there. Everything else is a person's own (the
    list opens the folder, and it works as a bot of its own) and stays."""
    record = _read_json(home / RECORD) or {}
    if any(os.path.lexists(home / name) for name in (*record.get("moves", ()), *record.get("files", ()))):
        return
    if names := _copies(home):
        for name in names:
            with contextlib.suppress(OSError):
                (home / name).unlink(missing_ok=True)
        if any(os.path.lexists(home / name) for name in names):
            return  # one is open in another program: the record says next time what is left to take
        with contextlib.suppress(OSError):
            (home / RECORD).unlink(missing_ok=True)
    emptied = [home / name for name in ("checkpoints", "pool", exploiter_folders.FOLDER, EXPLOITERS)]
    for folder in [*emptied, home, home.parent]:
        with contextlib.suppress(OSError):
            folder.rmdir()  # refused while something is in it


def _tidy(root: Path) -> None:
    """Deletes what a crash left of a folder being made, or already put back."""
    with contextlib.suppress(OSError):
        (root / f"{JOURNAL}.partial").unlink(missing_ok=True)
    folder = root / FOLDER
    back = {e["put_back"] for e in history(root) if "put_back" in e}
    for path in list(folder.iterdir()) if folder.is_dir() else []:
        if path.name.endswith(".partial") or path.name in back:
            _delete(path)


def _apply(root: Path, record: dict[str, Any], fresh: bool) -> None:
    home, to = root / FOLDER / record["id"], int(record["to"])
    partial = home.with_name(home.name + ".partial")
    try:
        _move_all([(partial, home), *((root / name, home / name) for name in record["moves"])], fresh)
    except _Refused as err:
        _patient(lambda: (root / JOURNAL).unlink(missing_ok=True))
        _delete(partial)
        raise GoBackError(str(err)) from None
    with _finishable():
        for name, cut in record["cuts"].items():
            _cut_log(root / name, home / name, int(cut))
        for name in record["copied"]:
            if name in _AS_IS:
                continue
            text = _cut_text(name, (home / name).read_bytes().decode("utf-8", errors="replace"), to)
            if text is not None:
                _write(root / name, text.encode("utf-8"))
        for name in record["files"]:
            _move(root / name, home / name, over=True)
        if record["settings"] == "save":
            _write(root / "settings.toml", (home / NEW_SETTINGS).read_bytes())
        if record["kept_here"]:  # or it is pruned as training goes on, and nothing can follow on from it
            _write(_save(root, to) / _KEPT, b"kept through pruning: the bot went back to this save\n")
        _on_ladder(root, root.name, f"{root.name}/{FOLDER}/{record['id']}", to)
        _done(
            root,
            {"id": record["id"], "at": record["at"], "to": to, "from": record["from"]},
            f"Went back to the save at {to:,} agent steps; the training after it is in {home}",
        )


@contextlib.contextmanager
def _finishable() -> Iterator[None]:
    """Past the moves nothing is undone: a file another program holds leaves the rest to `finish`."""
    try:
        yield
    except OSError as err:
        what = f"{err.filename} could not be written ({err.strerror})" if err.filename else str(err)
        raise GoBackError(f"{what}: close the program that has it open, then press Finish") from None


def _done(root: Path, entry: dict[str, Any], words: str) -> None:
    lines = history(root)
    entry = {**entry, "pool": len(_versions(root))}
    key = "put_back" if "put_back" in entry else "id"
    if not any(line.get(key) == entry[key] for line in lines):
        text = (root / HISTORY).read_bytes() if (root / HISTORY).is_file() else b""
        _write(root / HISTORY, text + json.dumps(entry).encode() + b"\n")
    _settle(root)
    _patient(lambda: (root / JOURNAL).unlink(missing_ok=True))
    with contextlib.suppress(OSError), RunFolder(root).log.open("a", encoding="utf-8") as out:
        out.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},000 INFO {words}\n")


def _on_ladder(root: Path, run: str, to_run: str, after: int = -1) -> None:
    """The local ladder's entries follow the saves they are of, or a new save at the same step count would
    take over the old one's matches."""
    try:
        ladder.move_run(root.parent / ladder.FILE, run, to_run, after)
    except ladder.LadderError as err:
        log.warning("%s", err)  # one that cannot be read is left as it is


# ---------- putting back ----------
def put_back_plan(root: Path, ident: str) -> dict[str, Any]:
    """What putting the training set aside as `ident` back would do, for the person to confirm."""
    if why := refusal(root) or unfinished(root) or _why_not(root, ident):
        raise GoBackError(why)
    record, home = _records(root)[ident], root / FOLDER / ident
    to, saves = int(record["to"]), _its_saves(home, record)
    reached, since = _reached(root, to), _since(root, record)
    now, then = (_bytes(folder / "settings.toml") for folder in (root, home))
    changed = then is not None and now != then
    given = _bytes(home / NEW_SETTINGS) if record["settings"] == "save" else then
    return {
        "id": ident,
        "to": to,
        "from": max(saves, default=int(record["from"])),
        "saves": len(saves),
        "deleted": _deleted(home, record),
        "since": max(0, reached - to) if since else 0,
        "since_saves": sum(int(p.name) > to for p in RunFolder(root).complete_checkpoints()),
        "settings_change": changed,
        # Or they are the ones of the save it went back to, untouched since: nothing to keep.
        "settings_kept": changed and (since or now != given),
    }


def _since(root: Path, record: dict[str, Any]) -> bool:
    """Whether the bot trained since it went back."""
    to = int(record["to"])
    return bool(_later(root, to, record.get("exploiters")) or _tail_bytes(root, _cuts(root, to)) > 0)


def put_back(root: Path, ident: str) -> str:
    """Puts the training set aside as `ident` back in place, with its settings. What the bot trained since is
    set aside instead, and can be put back the same way; returns that folder's id ("" for none)."""
    root = Path(root)
    if why := refusal(root):
        raise GoBackError(why)
    with _held(root):
        _finish_held(root)
        if why := _refusal_held(root) or _why_not(root, ident):
            raise GoBackError(why)
        record = _records(root)[ident]
        since = ""
        if _since(root, record):
            since = _go_back_held(root, int(record["to"]), None, record.get("exploiters"))
        else:
            _keep_replaced(root, record)
        try:
            _put_back_held(root, record)
        except GoBackError as err:
            if since and not (root / JOURNAL).exists():  # nothing came back: the bot as it was before
                try:
                    _put_back_held(root, _records(root)[since])
                except GoBackError:
                    raise GoBackError(f"{err}. What it trained since is set aside too, in the list") from None
            raise
        return since


def _keep_replaced(root: Path, record: dict[str, Any]) -> None:
    """A copy of each file putting back replaces that was changed since, in `set-aside/replaced-<time>`."""
    home, to = root / FOLDER / record["id"], int(record["to"])
    keep: dict[str, bytes] = {}
    for name in record["copied"]:
        now, was = _bytes(root / name), _bytes(home / name)
        if name == "run.json" or now is None or was is None:  # it stays as it is
            continue
        if name == "settings.toml" and record["settings"] == "save":
            was = _bytes(home / NEW_SETTINGS)
        elif name not in _AS_IS:
            text = _cut_text(name, was.decode("utf-8", errors="replace"), to)
            was = was if text is None else text.encode("utf-8")
        if now != was:
            keep[name] = now
    for name in record["files"]:
        if (now := _bytes(root / name)) is not None and (home / name).is_file():
            keep[name] = now
    for file in _exploiter_infos(root, home):
        if file.read_bytes() != (home / EXPLOITERS / f"{file.parent.name}.json").read_bytes():
            keep[f"{EXPLOITERS}/{file.parent.name}.json"] = file.read_bytes()
    folder = root / FOLDER / f"replaced-{_new_id(root)}"
    for name, data in keep.items():
        _write(folder / name, data)


def _exploiter_infos(root: Path, home: Path) -> list[Path]:
    """The present exploiter.json of each exploiter the set-aside folder `home` holds the earlier one of."""
    folder = root / exploiter_folders.FOLDER
    found = [folder / p.stem / exploiter_folders.INFO for p in sorted((home / EXPLOITERS).glob("*.json"))]
    return [file for file in found if file.is_file()]


def _put_back_held(root: Path, record: dict[str, Any]) -> None:
    home = root / FOLDER / record["id"]
    for name in record["moves"]:
        if os.path.lexists(root / name):
            raise GoBackError(f"{root / name} is there already, so the one set aside cannot come back")
    _writable(root, [*record["cuts"], *record["copied"], *record["files"]])
    tails = [name for name in record["cuts"] if (home / name).is_file()]
    need = sum((home / name).stat().st_size for name in tails)
    for name in tails:
        if (root / name).is_file() and _header(root / name)[0] != _header(home / name)[0]:
            need += (root / name).stat().st_size  # written anew under both sets of columns
    _room(root, need)
    try:
        _write_json(root / JOURNAL, {"what": "put back", "record": record})
        _settle(root)
    except OSError as err:
        if not (root / JOURNAL).exists():
            raise GoBackError(f"{JOURNAL} could not be written ({err}). Nothing was changed") from None
        raise
    _return(root, record, fresh=True)


def _return(root: Path, record: dict[str, Any], fresh: bool) -> None:
    home, to = root / FOLDER / record["id"], int(record["to"])
    try:
        _move_all([(home / name, root / name) for name in reversed(record["moves"])], fresh)
    except _Refused as err:
        _patient(lambda: (root / JOURNAL).unlink(missing_ok=True))
        raise GoBackError(str(err)) from None
    with _finishable():
        for name in record["cuts"]:
            _join_log(root / name, home / name, to)
        for name in record["copied"]:
            if name != "run.json":  # it says where the bot is now
                _restore(root / name, home / name)
        for name in record["files"]:
            _move(home / name, root / name, over=True)
        for file in _exploiter_infos(root, home):
            _restore(file, home / EXPLOITERS / f"{file.parent.name}.json")
        _let_go(root, record)
        _on_ladder(root, f"{root.name}/{FOLDER}/{record['id']}", root.name)
        _done(
            root,
            {"put_back": record["id"], "at": time.time()},
            f"Put back the training after the save at {to:,} agent steps, up to {_reached(root, to):,}",
        )
    _delete(home)


def _let_go(root: Path, record: dict[str, Any]) -> None:
    """The save it had gone back to may be pruned again if going back is why it was kept, unless other
    set-aside training follows on from it: then that one lets it go."""
    if not record["kept_here"]:
        return
    back = {e["put_back"] for e in history(root) if "put_back" in e}
    for ident, other in _records(root).items():
        if ident != record["id"] and ident not in back and int(other["to"]) == int(record["to"]):
            _write_json(root / FOLDER / ident / RECORD, {**other, "kept_here": True})
            return
    _patient(lambda: (_save(root, int(record["to"])) / _KEPT).unlink(missing_ok=True))


# ---------- finishing what was cut short ----------
def finish(root: Path) -> str:
    """Finishes a going back or putting back that was cut short; what it did, in words ("" for nothing to
    finish). Takes the bot's lock itself: one still under way in another window is refused, never joined."""
    root = Path(root)
    if not (root / JOURNAL).exists():
        return ""
    with _held(root):
        return _finish_held(root)


def _finish_held(root: Path) -> str:
    if not (root / JOURNAL).exists():
        _tidy(root)
        return ""
    journal = _read_json(root / JOURNAL)
    if journal is None or not isinstance(journal.get("record"), dict):
        raise GoBackError(f"{root / JOURNAL} cannot be read. Nothing was changed")
    record = journal["record"]
    what = unfinished(root)
    (_apply if journal["what"] == "go back" else _return)(root, record, fresh=False)
    return f"{what}: finished now"
