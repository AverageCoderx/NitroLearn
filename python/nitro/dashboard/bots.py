"""What the dashboard knows about the bots in a runs folder: their settings, saves, newest numbers, charts and
whether they are training now (from anywhere: the dashboard, a shortcut or a terminal)."""

from __future__ import annotations

import bisect
import contextlib
import csv
import json
import math
import os
import pickle
import re
import sys
import threading
import time
import zipfile
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nitro import ending, problems
from nitro import exploiter_folders as exploiters  # no PyTorch
from nitro.config.loader import NOT_UTF8, ConfigError
from nitro.config.schema import NitroConfig, StartFromConfig
from nitro.dashboard import livery
from nitro.dashboard.jobs import CONSOLE
from nitro.runs import PRETRAIN_COPY, RunFolder, read_copy_progress, source_paths

RUNNING = "running.json"  # written by `nitro train` / `nitro resume` while they run (nitro.cli._run)
STOP_REQUEST = "stop.request"  # asks a running bot to save and stop, as Ctrl+C once does
APPLY_RESTART = "apply_restart.json"  # how a trainer's start-again after an Apply went


def take_request(request: Path, wait: float = 0.0) -> str | None:
    """Reads and removes a stop.request ("stop" or "apply"); None while there is none. Also None while the
    dashboard is still writing it: Windows refuses to delete a file another process has open
    (PermissionError, WinError 32), and a file only just made can still be empty. The caller then asks again,
    so a Stop pressed at that moment is taken a moment later instead of being lost. `wait`: seconds to keep
    asking before giving up for now."""
    deadline = time.monotonic() + wait
    while True:
        what = _take_once(request)
        if what is not None or not request.exists() or time.monotonic() >= deadline:
            return what
        time.sleep(0.05)


def _take_once(request: Path) -> str | None:
    try:
        what = request.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError:
        return None  # open for writing elsewhere (Windows): next time
    if not what:
        try:
            fresh = time.time() - request.stat().st_mtime < 5.0
        except OSError:
            return None
        if fresh:
            return None  # made, not written yet
        what = "stop"  # an empty request left behind: a Stop, as an unreadable one always was
    try:
        request.unlink(missing_ok=True)
    except PermissionError:
        return None  # the writer still has it open (Windows): next time
    return what


def bot_folders(runs: Path) -> list[RunFolder]:
    """Every bot (run folder) in `runs`, newest first."""
    if not runs.is_dir():
        return []
    folders = [RunFolder(p) for p in runs.iterdir() if p.is_dir() and (p / "run.json").is_file()]
    return sorted(folders, key=_last_change, reverse=True)


def _modified(file: Path) -> float:
    try:
        return file.stat().st_mtime
    except OSError:
        return 0.0


def _last_change(folder: RunFolder) -> float:
    times = [p.stat().st_mtime for p in (folder.metrics, folder.settings, folder.info) if p.is_file()]
    return max(times, default=0.0)


def running(folder: RunFolder) -> dict[str, Any] | None:
    """What `running.json` says when its process is still alive, else None (a crash can leave the file; a
    process of another program that took its number after a restart is not taken for it)."""
    try:
        info: dict[str, Any] = json.loads((folder.root / RUNNING).read_text(encoding="utf-8"))
        pid, info["started"] = int(info["pid"]), float(info.get("started") or 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return info if pid_alive(pid) and _is_python(pid) else None


_TRAINED_SINCE = 60.0  # seconds after its noted ending from which a bot's files say it trained again


def unsaid(folder: RunFolder, training: bool = False) -> problems.Problem | None:
    """What the error means that the bot's console ends in, when nothing there says it in plain words (an
    earlier version's log); None for any other end. `training`: only when a training wrote it."""
    try:
        with (folder.root / CONSOLE).open("rb") as file:
            file.seek(max(0, os.fstat(file.fileno()).st_size - 20_000))
            text = file.read().decode("utf-8", errors="replace").replace("\r\n", "\n")
    except OSError:
        return None
    _, started, text = text.rpartition("$ nitro ")
    header, _, rest = text.partition("\n")
    # A long training's first line is far above what is read here: its reports tell it then.
    trained = header.startswith(("train ", "resume ")) if started else "| iteration " in text
    text = rest if started else text
    if (training and not trained) or not problems.ends_raw(text):
        return None
    return problems.from_output(text, 1, folder.root.name, training=trained)


def ended(folder: RunFolder, saves: Sequence[Path]) -> dict[str, Any] | None:
    """How the training of a bot that is not training last ended (`nitro.ending`): {"how", "at", "why",
    "save", "saved"}, the newest save it carries on from and when that was made. A running.json whose trainer
    is gone and wrote no ending is "cut_off" (the PC switched off, its program closed), at its newest numbers.
    None when nothing says: a bot not started yet, or one last trained before this file, or since it by an
    older NitroLearn that does not write it."""
    found = ending.read(folder.root)
    newest_change = max(_modified(folder.metrics), _modified(saves[-1] / "state.pt") if saves else 0.0)
    if found is not None and newest_change > found["at"] + _TRAINED_SINCE:
        found = None
    try:
        left = json.loads((folder.root / RUNNING).read_text(encoding="utf-8"))
        started = float(left.get("started", 0))
    except (OSError, ValueError, AttributeError, TypeError):
        started = 0.0
    if started and (found is None or found["at"] < started):
        found = {"how": "cut_off", "at": max(started, _modified(folder.metrics)), "why": ""}
    if found is None:
        # A version before last_end.json: its console may still end in the error that stopped it.
        at = _modified(folder.root / CONSOLE)
        if at + _TRAINED_SINCE < newest_change or (told := unsaid(folder, training=True)) is None:
            return None
        found = {"how": "problem", "at": at, **told.view("why")}
    elif found["how"] == "problem":
        told = problems.from_words(found["why"], folder.root.name)
        kept = found.pop("details", "") or told.details
        found |= problems.Problem(told.text, kept, told.actions).view("why")
    save = saves[-1] if saves else None
    made = _modified(save / "state.pt") if save is not None else None
    return {**found, "save": int(save.name) if save is not None else None, "saved": made}


def claim(folder: RunFolder, info: dict[str, Any]) -> bool:
    """Writes `running.json` for this process unless another trainer of the bot has: created exclusively, so
    of two starting at once (a double click) only one goes on. A file left by a trainer that ended (or one
    being written right now, a few seconds old) is told apart by whether its process still runs."""
    marker = folder.root / RUNNING
    for _ in range(2):
        try:
            handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                text = marker.read_text(encoding="utf-8")
                young = time.time() - marker.stat().st_mtime < 10
            except OSError:
                continue  # gone meanwhile: try again
            try:
                json.loads(text)
            except ValueError:  # being written by a trainer starting this moment (or left half-written)
                if young:
                    return False
            else:
                if running(folder) is not None:
                    return False
            marker.unlink(missing_ok=True)  # left behind by a trainer that ended
            continue
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(info))
        return True
    return False


def _is_python(pid: int) -> bool:
    """Whether process `pid` is a Python program (a trainer is); True when that cannot be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined, unused-ignore]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return True
        try:
            size = wintypes.DWORD(1024)
            name = ctypes.create_unicode_buffer(1024)
            if not kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)):
                return True
            return "python" in name.value.lower()
        finally:
            kernel32.CloseHandle(handle)
    try:
        return "python" in Path(f"/proc/{pid}/exe").resolve().name.lower()
    except OSError:
        return True


def pid_alive(pid: int) -> bool:
    """Whether process `pid` runs. Never `os.kill(pid, 0)` on Windows: there it ends the process."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined, unused-ignore]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = wintypes.DWORD()
        try:
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        finally:
            kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # an ended process its parent has not collected yet (a zombie) does not run
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True  # no /proc (macOS): taken as running
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def pid_born(pid: int) -> int | None:
    """When process `pid` started, in the system's own count: with its number, which process it is (an ended
    one's number is used again). None when that cannot be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined, unused-ignore]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        born, *others = (wintypes.FILETIME() for _ in range(4))
        try:
            ok = kernel32.GetProcessTimes(handle, ctypes.byref(born), *map(ctypes.byref, others))
        finally:
            kernel32.CloseHandle(handle)
        return (born.dwHighDateTime << 32 | born.dwLowDateTime) if ok else None
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


# The columns the dashboard reads whole besides the newest row: the steps and speed (training time), the
# home page's reward, the trend's, the reward shares' (raw_, paid_, own_abs_, fired_) and the copy steps'
# ([replay_mix]). Every other column is kept for the charts only: thinned, and whole over the newest rows.
_KEPT = {"agent_steps", "steps_per_second", "reward_per_step", "touches_per_minute"}
_THIN_ROWS = 2048  # at most this many rows of a long run, evenly spread
_TAIL_ROWS = 6000  # and at least this many of the newest, every one


def _kept(column: str) -> bool:
    return column in _KEPT or column.startswith(("raw_", "paid_", "own_abs_", "fired_", "replay_mix_"))


@dataclass
class Metrics:
    """A bot's metrics.csv as the dashboard needs it: the newest row whole, the columns its reward shares and
    training time read, as numbers (nan where empty), and every other column for the charts: every
    `stride`-th row (at most _THIN_ROWS, the stride doubling as the run grows) and every row from `tail_first`
    on, as single-precision numbers. Opening a bot finds only where each row starts (one streamed pass of the
    core over the bytes) and reads a row's numbers the first time something asks for them, a few rows at a
    time: reading a long run's whole file took many seconds and GB. Read again only from where it stopped as
    the file grows; read anew when it was written anew (a resume trims it)."""

    header: list[str] = field(default_factory=list)
    columns: dict[str, Column] = field(default_factory=dict)
    last: list[str] = field(default_factory=list)
    count: int = 0
    offset: int = 0  # bytes read: up to the end of the last whole line
    identity: tuple[int, int, float, int] = (0, 0, 0.0, 0)  # the file read: device, inode, mtime, size
    thin_rows: list[int] = field(default_factory=list)
    charted: dict[str, int] = field(default_factory=dict)  # a chart column -> its place in a row
    stride: int = 1
    tail_first: int = 0
    file: Path | None = None
    starts: array[int] = field(default_factory=lambda: array("q"))  # each counted row's first byte
    ends: array[int] = field(default_factory=lambda: array("q"))  # and the byte after its text
    parsed: dict[int, array[float]] = field(default_factory=dict)  # row -> its cells as numbers

    def value(self, column: str, row: int) -> float | None:
        """The column's number in `row`, None where empty, or where only a thinned copy is kept and `row`
        is not in it (`rows_from` lists the rows every column has)."""
        values = self.columns.get(column)
        if values is not None:
            value = values[row]
        elif column in self.charted and self._charted(row):
            value = _single(self.numbers(row)[self.charted[column]])
        else:
            return None
        return value if math.isfinite(value) else None

    def values(
        self, columns: Sequence[str], rows: Sequence[int], every: bool = False
    ) -> dict[str, list[float | None]]:
        """`value(column, row)` for each of `columns` and `rows`, worked out in one pass: each row's numbers
        fetched once (the charts ask for every chart's rows: millions of cells one by one took seconds).
        `every`: any row will do, also one the charts do not keep, read from the file for this call only."""
        with _PARSING:
            if every:
                parsed = self._parse(sorted(set(rows)))
                table = [parsed[row] for row in rows]
            else:
                self.prefetch(rows)
                table = [self.numbers(row) for row in rows]
        charted = [every or self._charted(row) for row in rows]
        out: dict[str, list[float | None]] = {}
        for column in columns:
            index = self.columns[column]._index if column in self.columns else self.charted.get(column)
            if index is None:
                out[column] = [None] * len(rows)
                continue
            found = [numbers[index] for numbers in table]
            if column in self.columns:
                out[column] = [v if math.isfinite(v) else None for v in found]
            else:  # a chart's column: single precision, on its kept rows only
                single = array("f", found).tolist()
                out[column] = [
                    v if ok and math.isfinite(v) else None for v, ok in zip(single, charted, strict=True)
                ]
        return out

    def _charted(self, row: int) -> bool:
        if row >= self.tail_first:
            return 0 <= row < self.count
        at = bisect.bisect_left(self.thin_rows, row)
        return at < len(self.thin_rows) and self.thin_rows[at] == row

    def rows_from(self, first: int) -> list[int]:
        """The rows from `first` on that every column has: the thinned ones, then every newest one."""
        older = self.thin_rows[bisect.bisect_left(self.thin_rows, first) :]
        newest = range(max(first, self.tail_first), self.count)
        return [r for r in older if r < self.tail_first] + list(newest)

    def numbers(self, row: int) -> array[float]:
        """Row `row`'s cells as numbers (0 = the oldest counted row)."""
        with _PARSING:  # another call's prefetch may clear `parsed` between the fetch and the read
            if not 0 <= row < self.count:
                raise IndexError(row)
            cells = self.parsed.get(row)
            if cells is None:
                near = row + 1 in self.parsed or row - 1 in self.parsed
                first, end = (max(0, row - _RUN + 1), min(self.count, row + _RUN)) if near else (row, row + 1)
                self.prefetch(range(first, end))
                cells = self.parsed[row]
            return cells

    def cells(self, row: int) -> list[str]:
        """Row `row`'s cells as written."""
        return self._read(row, row + 1)[0]

    def _read(self, first: int, end: int) -> list[list[str]]:
        if self.file is None:
            raise IndexError(first)
        width = len(self.header)
        with self.file.open("rb") as handle:
            handle.seek(self.starts[first])
            data = handle.read(self.ends[end - 1] - self.starts[first])
        base, out = self.starts[first], []
        for i in range(first, end):
            text = data[self.starts[i] - base : self.ends[i] - base].decode("utf-8", errors="replace")
            cells = next(csv.reader([text]), [])
            out.append(cells if len(cells) == width else [""] * width)  # rewritten under us: empty
        return out

    def prefetch(self, rows: Iterable[int]) -> None:
        """Reads the numbers of `rows` not read yet in one pass of the core; a row it leaves to Python (a
        quote, a cell that is not plain number text) is read by csv."""
        global _PARSED
        with _PARSING:  # one parse at a time: the window's calls run in threads of their own
            if self.file is None:
                raise IndexError(rows)
            if _PARSED is not self and _PARSED is not None:
                _PARSED.parsed.clear()  # one bot's rows at a time: a page shows one bot
            _PARSED = self
            wanted = sorted({r for r in rows if r not in self.parsed})
            if not wanted:
                return
            if len(self.parsed) + len(wanted) > _ROWS_KEPT:
                self.parsed.clear()
            self.parsed.update(self._parse(wanted))

    def _parse(self, wanted: list[int]) -> dict[int, array[float]]:
        """The numbers of the rows `wanted` (in order), read from the file."""
        from nitro import _core

        if self.file is None or not wanted:
            return {}
        width = len(self.header)
        starts = array("q", (self.starts[r] for r in wanted))
        ends = array("q", (self.ends[r] for r in wanted))
        values, unsure = _core.csv_numbers(self.file, starts.tobytes(), ends.tobytes(), width)
        numbers = array("d", values)
        parsed = {row: numbers[i * width : (i + 1) * width] for i, row in enumerate(wanted)}
        for i in unsure:
            parsed[wanted[i]] = array("d", map(_float, self._read(wanted[i], wanted[i] + 1)[0]))
        return parsed

    def after(self, steps: float) -> int:
        """The first row past `steps` agent steps (the rows' count when there is none yet)."""

        def reached(row: int) -> float:  # a damaged row counts as the one before it
            for at in range(row, -1, -1):
                value = self.values(["agent_steps"], [at], every=True)["agent_steps"][0]
                if value is not None:
                    return value
            return 0.0

        return bisect.bisect_right(range(self.count), steps, key=reached)

    def _keep(self, row: int) -> None:
        """Row `row` (the next one) is kept for the charts: thinned in on the stride, and among the newest."""
        if row % self.stride == 0:
            self.thin_rows.append(row)
            if len(self.thin_rows) > _THIN_ROWS:
                self.thin_rows = self.thin_rows[::2]
                self.stride *= 2
        if row + 1 - self.tail_first >= 2 * _TAIL_ROWS:
            self.tail_first += _TAIL_ROWS

    def _skip(self, row: int) -> None:
        """Row `row` (the next one) is not kept for the charts: the newest rows kept start after it."""
        self.tail_first = row + 1


class Column:
    """One kept column of a `Metrics`, every row: `column[row]` is the cell as a number, nan where empty or
    not a number."""

    def __init__(self, metrics: Metrics, index: int) -> None:
        self._metrics, self._index = metrics, index

    def __getitem__(self, row: int) -> float:
        return self._metrics.numbers(row)[self._index]

    def __len__(self) -> int:
        return self._metrics.count


_RUN = 16  # rows read at once on a miss next to a read row (the shares and time spans walk back)
# Rows' numbers kept, of the one file read last (the bot whose page is open): all the rows the charts read.
_ROWS_KEPT = _THIN_ROWS + 2 * _TAIL_ROWS + 2 * _RUN
_PARSED: Metrics | None = None
_CACHE: dict[Path, Metrics] = {}
# The window's calls run at once, each in a thread of its own: two reading on from the same place would both
# add the new rows. One reads a file at a time.
_READING: dict[Path, threading.Lock] = {}
_LOCKS = threading.Lock()
_PARSING = threading.RLock()  # parsed rows: read and cleared by one call at a time


def metrics(folder: RunFolder) -> Metrics:
    with _LOCKS:
        lock = _READING.setdefault(folder.metrics, threading.Lock())
    with lock:
        return _read(folder)


def _read(folder: RunFolder) -> Metrics:
    file = folder.metrics
    try:
        stat = file.stat()
    except OSError:
        return Metrics()
    found = _CACHE.get(file)
    identity = (stat.st_dev, stat.st_ino, stat.st_mtime, stat.st_size)
    if found and found.identity == identity:
        return found
    if found is None or found.identity[:2] != identity[:2] or stat.st_size < found.offset:
        found = Metrics(file=file)  # a new or rewritten file
    if not found.header and not _read_header(found, file):
        found.identity = identity
        _CACHE[file] = found
        return found
    from nitro import _core

    before = found.count
    starts, ends, quoted, found.offset = _core.csv_rows(file, found.offset, len(found.header))
    _add_rows(found, array("q", starts), array("q", ends), set(quoted))
    # A long file read at once: rows neither thinned in nor among the newest are not kept for the charts.
    newest = found.count - 2 * _TAIL_ROWS
    for row in range(before, found.count):
        if row < newest and row % found.stride:
            found._skip(row)
        else:
            found._keep(row)
    if found.count > before:
        found.last = found.cells(found.count - 1)
    found.identity = identity
    _CACHE[file] = found
    return found


def _text(line: bytes) -> str:
    return line.decode("utf-8", errors="replace").removesuffix("\r")


def _read_header(found: Metrics, file: Path) -> bool:
    """Reads the header line into `found` (False while the file has no whole line yet)."""
    with file.open("rb") as handle:
        line = handle.readline()
    if not line.endswith(b"\n"):
        return False
    found.header = next(csv.reader([_text(line[:-1])]), [])
    found.columns = {column: Column(found, i) for i, column in enumerate(found.header) if _kept(column)}
    found.charted = {
        column: i
        for i, column in enumerate(found.header)
        if column not in found.columns and column != "iteration"
    }
    found.offset = len(line)
    return True


def _add_rows(found: Metrics, starts: array[int], ends: array[int], quoted: set[int]) -> None:
    """Keeps the rows the core found (those with the header's width by their commas), and of those holding a
    quote, the ones csv reads with the header's width."""
    if quoted:
        assert found.file is not None
        width = len(found.header)
        with found.file.open("rb") as handle:
            kept = []
            for i in range(len(starts)):
                if i in quoted:
                    handle.seek(starts[i])
                    if len(next(csv.reader([_text(handle.read(ends[i] - starts[i]))]), [])) != width:
                        continue
                kept.append(i)
        starts = array("q", (starts[i] for i in kept))
        ends = array("q", (ends[i] for i in kept))
    found.starts.extend(starts)
    found.ends.extend(ends)
    found.count += len(starts)


def _single(value: float) -> float:
    """`value` as the charts keep it: in single precision."""
    return array("f", (value,))[0]


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def newest(folder: RunFolder) -> dict[str, float]:
    """The newest metrics row, numbers only. Read from the file's two ends (`ends`), not through `metrics`:
    the Bots page asks it of every bot, and a long file read whole took seconds a bot."""
    found = ends(folder)
    if not found.last:
        return {}
    return {k: v for k, v in zip(found.header, map(number, found.last), strict=True) if v is not None}


_CHUNK = 8 * 1024  # bytes read at a time from either end of a metrics file


@dataclass(frozen=True)
class Ends:
    """A metrics.csv's header and newest row as `metrics` reads them (whole lines only; a row of another
    width than the header's is passed over), read from the file's two ends only: `start` is where its rows
    begin, `end` where its last whole line ends and `last_at` where the newest row begins."""

    header: list[str] = field(default_factory=list)
    last: list[str] = field(default_factory=list)
    identity: tuple[int, int, float, int] = (0, 0, 0.0, 0)  # the file read: device, inode, mtime, size
    start: int = 0
    end: int = 0
    last_at: int = 0


_ENDS: dict[Path, Ends] = {}


def ends(folder: RunFolder) -> Ends:
    """The bot's metrics file's `Ends`, read again only when the file changed."""
    file = folder.metrics
    try:
        stat = file.stat()
    except OSError:
        return Ends()
    identity = (stat.st_dev, stat.st_ino, stat.st_mtime, stat.st_size)
    found = _ENDS.get(file)
    if found is not None and found.identity == identity:
        return found
    try:
        with file.open("rb") as handle:
            found = _read_ends(handle, stat.st_size, identity)
    except OSError:
        return Ends()
    _ENDS[file] = found
    return found


def _read_ends(handle: Any, size: int, identity: tuple[int, int, float, int]) -> Ends:
    head, start = b"", -1
    while start < 0 and len(head) < size:  # the header: the first whole line
        head += _read_at(handle, len(head), min(_CHUNK, size - len(head)))
        start = head.find(b"\n") + 1 or -1
    if start < 0:
        return Ends(identity=identity)
    header = _row(head[: start - 1])
    end, tail, at = start, b"", size
    while at > start:  # the newest whole row of the header's width, from the end back
        step = min(max(_CHUNK, len(tail)), at - start)  # doubling while no line ends in what was read
        at -= step
        tail = _read_at(handle, at, step) + tail
        if end == start:
            whole = tail.rfind(b"\n")
            if whole < 0:
                continue
            end, tail = at + whole + 1, tail[: whole + 1]
        lines = tail.split(b"\n")[:-1]  # `tail` is these lines, each ended by a newline
        first = 0 if at == start else 1  # a line cut at the chunk's start is read with the next chunk
        line_at = at + len(tail)
        for line in reversed(lines[first:]):
            line_at -= len(line) + 1
            row = _row(line)
            if len(row) == len(header):
                return Ends(header, row, identity, start, end, line_at)
        tail = lines[0] + b"\n" if first else b""
    return Ends(header, [], identity, start, end, end)


def spread_rows(folder: RunFolder, points: int) -> list[list[str]]:
    """About `points` rows of the bot's metrics file spread evenly through it, oldest first, the first and
    the newest always in (only rows of the header's width): the lines at `points` places spread evenly
    through its bytes, read with a few small reads each, so a long file is never read whole."""
    found = ends(folder)
    if not found.last:
        return []
    width, picked, rows = len(found.header), set(), []
    span = found.last_at - found.start
    places = [found.start + span * i // max(1, points - 1) for i in range(points - 1)]
    try:
        with folder.metrics.open("rb") as handle:
            reach = (found.end - found.last_at) * 5 // 4 + 64  # most lines are about as long as the newest
            for place in places:
                begin, line = _line_at(handle, place, found.start, found.end, reach)
                row = _row(line)
                if begin < found.last_at and begin not in picked and len(row) == width:
                    picked.add(begin)
                    rows.append(row)
    except OSError:
        return [found.last]
    return [*rows, found.last]


def _line_at(handle: Any, offset: int, start: int, end: int, reach: int) -> tuple[int, bytes]:
    """Where the line holding byte `offset` begins, and the line, in an open file whose lines from `start`
    to `end` are whole: read `reach` bytes either side of it, twice as far while that holds no whole line."""
    while True:
        low, high = max(start, offset - reach), min(end, offset + reach + 1)
        data = _read_at(handle, low, high - low)
        here = offset - low
        begin = data.rfind(b"\n", 0, here) + 1
        stop = data.find(b"\n", here)
        if (begin or low == start) and stop >= 0:
            return low + begin, data[begin:stop]
        reach *= 2


def _read_at(handle: Any, at: int, size: int) -> bytes:
    """`size` bytes from `at`; OSError when the file is shorter now (it was rewritten meanwhile)."""
    handle.seek(at)
    data: bytes = handle.read(size)
    if len(data) != size:
        raise OSError("the metrics file changed while it was read")
    return data


def _row(line: bytes) -> list[str]:
    """One line of a metrics file as its cells, as `metrics` reads it."""
    text = line.decode("utf-8", errors="replace").rstrip("\r")
    return next(csv.reader([text]), [])


def newest_rows(folder: RunFolder, rows: int) -> list[list[str]]:
    """The newest `rows` rows of the bot's metrics file of the header's width, oldest first, read from its
    end only (about `rows` times the newest row's length)."""
    found = ends(folder)
    if not found.last:
        return []
    size = min(found.end - found.start, (found.end - found.last_at) * rows * 5 // 4 + 64)
    try:
        with folder.metrics.open("rb") as handle:
            data = _read_at(handle, found.end - size, size)
    except OSError:
        return [found.last]
    lines = data.split(b"\n")[:-1]
    if found.end - size > found.start:
        lines = lines[1:]  # the read began inside a line
    picked = [row for row in map(_row, lines) if len(row) == len(found.header)]
    return picked[-rows:]


def whole_rows(folder: RunFolder) -> list[list[str]]:
    """Every row of the bot's metrics file of the header's width, read whole (for a short file only)."""
    found = ends(folder)
    if not found.last:
        return []
    try:
        with folder.metrics.open("rb") as handle:
            data = _read_at(handle, found.start, found.end - found.start)
    except OSError:
        return []
    rows = (_row(line) for line in data.split(b"\n")[:-1])
    return [row for row in rows if len(row) == len(found.header)]


LATEST_ROUNDS = 20


def latest_rounds(rounds: int) -> int:
    """How many of the newest of `rounds` rounds a number shown as "now" is the mean of: one alone jumps
    about, and more than a tenth would pull a bot that still climbs back to its start."""
    return min(LATEST_ROUNDS, max(1, rounds // 10))


_SPEEDS: dict[Path, tuple[tuple[int, int, float, int], float | None]] = {}


def recent_speed(folder: RunFolder) -> float | None:
    """The bot's steps a second now, as its chart's big number says it; worked out again only when its
    metrics file changed."""
    found = ends(folder)
    if "steps_per_second" not in found.header or not found.last:
        return None
    known = _SPEEDS.get(folder.metrics)
    if known is None or known[0] != found.identity:
        most = 10 * LATEST_ROUNDS
        long = found.end - found.start > 2 * most * (found.end - found.last_at)
        rows = newest_rows(folder, LATEST_ROUNDS if long else most)
        at = found.header.index("steps_per_second")
        newest = latest_rounds(most if long else len(rows))
        speeds = [v for row in rows[-newest:] if (v := number(row[at])) is not None]
        known = (found.identity, sum(speeds) / len(speeds) if speeds else None)
        _SPEEDS[folder.metrics] = known
    return known[1]


def number(text: str) -> float | None:
    """A metrics.csv cell as a finite number, None for an empty or broken one."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value == value and abs(value) != float("inf") else None


class _Any:
    """Whatever else a save's pickle names: built, never run."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


class _Dict(dict[Any, Any]):
    """An OrderedDict (a state dict): one that also takes the attributes PyTorch stores on it."""


class _Shape:
    def __init__(self, size: Any) -> None:
        self.size = tuple(int(n) for n in size)


def _tensor(storage: Any, offset: Any, size: Any, *rest: Any) -> _Shape:
    return _Shape(size)


_PLAIN = {"set": set, "frozenset": frozenset, "tuple": tuple, "list": list, "dict": dict, "int": int}


class _ShapesOnly(pickle.Unpickler):
    """Reads a PyTorch save's pickle for the shapes of its tensors only: no class of the save is loaded or
    run, and no tensor data is read, so the dashboard needs no PyTorch."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return _tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module == "collections" and name == "OrderedDict":
            return _Dict
        if module == "builtins" and name in _PLAIN:
            return _PLAIN[name]
        return _Any

    def persistent_load(self, pid: Any) -> Any:
        return None


_FACTS: dict[str, tuple[float, dict[str, Any]]] = {}  # save file -> (its mtime, save_facts)


def save_facts(file: Path) -> dict[str, Any]:
    """What the dashboard reads from a save (a checkpoint's state.pt) without PyTorch: its networks'
    parameters, its agent steps and where its run started from. Read once per version of the file; {} for
    one it cannot read."""
    try:
        mtime = file.stat().st_mtime
    except OSError:
        return {}
    known = _FACTS.get(str(file))
    if known is None or known[0] != mtime:
        try:
            known = (mtime, _facts(_state(file, held=True)))
        except OSError:  # held by another program: not kept, it can be over in a moment
            return {}
        _FACTS[str(file)] = known
    return known[1]


def readable(file: Path) -> bool:
    """Whether a save reads now, looked at afresh; an OSError (another program holds it) goes to the
    caller."""
    return bool(_state(file, held=True))


def unusable_saves(folder: RunFolder) -> str:
    """Why a pack of the bot would not work on another computer: none of its saves reads. Else ""."""
    saves = folder.complete_checkpoints()
    if not saves or any(save_facts(save / "state.pt") for save in reversed(saves)):
        return ""
    with contextlib.suppress(OSError):  # held by another program: not damaged
        if not any(readable(save / "state.pt") for save in saves):
            what = "Its only save is" if len(saves) == 1 else f"All of its {len(saves)} saves are"
            return f"{what} damaged, so the pack would not work. Set the damaged saves aside first"
    return ""


def _state(file: Path, held: bool = False) -> dict[str, Any]:
    """A save's plain values, its tensors as their shapes only; {} for one it cannot read. `held`: one that
    only cannot be opened now raises its OSError."""
    try:
        with zipfile.ZipFile(file) as archive:
            name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            state = _ShapesOnly(archive.open(name)).load()
    except OSError:
        if held:
            raise
        return {}
    except Exception:
        return {}
    return state if isinstance(state, dict) else {}


def _facts(state: dict[str, Any]) -> dict[str, Any]:
    if not state:
        return {}
    steps = state.get("agent_steps")
    return {
        "parameters": _count(state),
        "agent_steps": steps if isinstance(steps, int) else None,
        "started_from": state.get("started_from") if isinstance(state.get("started_from"), str) else "",
        "from_replays": state.get("started_from_replays") is True,
        "settings": state.get("settings") if isinstance(state.get("settings"), dict) else {},  # fixed ones
    }


def saved_settings(file: Path) -> dict[str, Any]:
    """Every setting a save (state.pt) was made with (`runs.all_settings`), read without PyTorch; {} for a
    save from before they were kept, or one it cannot read."""
    flat = _state(file).get("all_settings")
    return flat if isinstance(flat, dict) else {}


def network_size(folder: RunFolder) -> dict[str, int] | None:
    """The parameters of the networks in the bot's newest save: in all, and in the shared trunk (with the
    attention encoder), the policy and the value network. None without a save, or one it cannot read."""
    saves = folder.complete_checkpoints()
    if not saves:
        return None
    found: dict[str, int] | None = save_facts(saves[-1] / "state.pt").get("parameters")
    return found


def _count(state: dict[str, Any]) -> dict[str, int] | None:
    try:
        model = state["learner"]["model"]
        parts = {"total": 0, "shared": 0, "policy": 0, "value": 0}
        for key, shape in model.items():
            count = math.prod(shape.size) if isinstance(shape, _Shape) else 0
            parts["total"] += count
            part = str(key).split(".")[0]
            part = "value" if part == "value_heads" else part  # the value heads
            parts[part if part in parts else "shared"] += count
        return parts if parts["total"] else None
    except Exception:
        return None


# A transfer's label in a save (nitro.transfer.Source.label): "first at 1,000 agent steps".
_LABEL = re.compile(r"^(?P<name>.+?) (?:at |\()(?P<steps>[\d,]+) agent steps\)?$")


def _short(steps: int) -> str:
    """Agent steps as the page's numbers show them: 250.0M, 1.25B."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if steps >= size:
            return f"{steps / size:.{2 if unit == 'B' else 1}f}{unit}"
    return str(steps)


def find_source(name: str, at: int, runs: Path) -> dict[str, Any]:
    """The bot start_from.run names, as nitro.transfer finds it but without reading a network: its name for
    the page, the steps of the save it gives, and why it cannot be started from (or "")."""
    for path in source_paths(name, runs):
        if (path / "state.pt").is_file():
            steps = int(path.name) if path.name.isdigit() else None
            return {"source": path.parent.parent.name, "steps": steps, "problem": ""}
        folder = RunFolder(path)
        if folder.info.is_file():
            saves = [int(p.name) for p in folder.complete_checkpoints()]
            problem = ""
            if not saves:
                problem = f"It should start from {path.name}, but it has no save yet. Train that one first"
            elif at and at not in saves:
                kept = ", ".join(f"{s:,}" for s in reversed(saves))
                problem = (
                    f"It should start from {path.name}'s save at {at:,} steps, but that save is not there "
                    f"any more (it keeps {kept}). Pick another"
                )
            steps = at or (saves[-1] if saves else None)
            return {"source": path.name, "steps": steps, "problem": problem}
    problem = (
        f"It should start from {Path(name).name or name}, but there is no bot of that name any more. Pick "
        "another bot to start from, or start from zero"
    )
    return {"source": Path(name).name or name, "steps": at or None, "problem": problem}


def source_setting(name: str, at: int, runs: Path, path: str) -> Any:
    """A fixed setting (`path`) of the save start_from.run and at name, as nitro.transfer finds it, read
    without PyTorch; None for no save, or a save without it."""
    for where in source_paths(name, runs):
        if (where / "state.pt").is_file():
            return save_facts(where / "state.pt").get("settings", {}).get(path)
        folder = RunFolder(where)
        if folder.info.is_file():
            saves = [p for p in folder.complete_checkpoints() if not at or int(p.name) == at]
            return save_facts(saves[-1] / "state.pt").get("settings", {}).get(path) if saves else None
    return None


def start_state(
    folder: RunFolder, config: NitroConfig | None, saves: list[Path], agent_steps: int
) -> dict[str, Any]:
    """Where the bot starts from (before its first save) or started from (after), in plain words for its page:
    `kind` ("from", "scratch", "replays", or "imported" from another trainer), `done` (it has its own
    networks), the source and its save's steps, a short chip, a line, the start button's words and any
    problem."""
    out: dict[str, Any] = {"kind": "scratch", "done": bool(saves), "source": "", "steps": None}
    out |= {"problem": "", "run": ""}
    start = config.start_from if config is not None else None
    if saves:
        facts = save_facts(saves[-1] / "state.pt")
        label = facts.get("started_from", "")
        if facts.get("from_replays"):
            out["kind"] = "replays"
        elif label:
            match = _LABEL.match(label)
            out["kind"], out["source"] = "from", match.group("name") if match else label
            out["steps"] = int(match.group("steps").replace(",", "")) if match else None
        elif not facts and start is not None and start.source:  # a save it cannot read: the settings' word
            out["kind"], out["source"] = "from", Path(start.source).name
        elif (folder.root / "imported.txt").is_file():  # nitro.gigalearn_import's report
            out["kind"] = "imported"
    elif config is not None and config.pretrain.enabled:
        out["kind"] = "replays"
    elif start is not None and start.source:
        out |= find_source(start.source, start.at, folder.root.parent)
        out["kind"] = "from"
        if out["problem"]:
            who = {"bot": folder.root.name}
            pick = {"do": "open_setting", "path": "start_from.run", "label": "Pick another bot", **who}
            zero = {"do": "set_setting", "path": "start_from.enabled", "value": False, **who}
            out["problem_actions"] = [pick, {**zero, "label": "Start from zero"}]
    if start is not None:
        out["run"] = start.run
    models = len(config.selector.specialists) if config is not None else 0
    copied = out["kind"] == "replays" or (folder.root / PRETRAIN_COPY).is_dir()
    return out | _start_words(out, start, agent_steps, models, copied)


def _start_words(
    out: dict[str, Any], start: StartFromConfig | None, agent_steps: int, models: int, copied: bool
) -> dict[str, str]:
    """`models`: how many trained bots a multi-model bot is made of (0 for any other bot)."""
    source, steps, done = out["source"], out["steps"], out["done"]
    save = f"'s save at {steps:,} steps" if steps else ""
    if out["kind"] == "from":
        chip = ("Started from " if done else "Starts from ") + source
        if done or start is None:
            line = f"Started from {source}{save}."
        else:
            parts = start.parts
            took = (
                f"everything {source} learned (its policy, value network and scaling)"
                if parts == "all"
                else f"{source}'s policy whole and every part of its value network that fits, and its scaling"
                if parts == "matching"
                else f"only {source}'s policy, with a fresh value network"
            )
            line = f"Transfer learning is on: the first start takes {took}, from {source}{save}."
    elif out["kind"] == "replays":
        chip = "Started from your replays" if done else "Starts from your replays"
        line = (
            "Started from a copy of the players in your replays ([pretrain])."
            if done
            else "It copies the players in your replays first ([pretrain]), so transfer learning is not used."
        )
    elif out["kind"] == "imported":
        chip = "Brought over"
        line = (
            "Brought over from another trainer. The file imported.txt in its folder lists what came over and "
            "what did not."
        )
    elif models:
        chip = f"{'Started' if done else 'Starts'} from its {models} models"
        line = f"Its models are your trained bots; the selector {'started' if done else 'starts'} fresh."
    else:
        chip = "Started from scratch" if done else "Starts from scratch"
        line = "Started from scratch." if done else "Transfer learning is off: it starts from scratch."
        if not done and start is not None and start.run and not start.enabled:
            line += f" Switch it on to start from {Path(start.run).name} instead."
    if done and out["kind"] != "imported":
        line += (
            " It has its own trained networks now (its saves), so where it started from can no longer change;"
            " New bot from this one makes a bot that starts from somewhere else."
        )
    if done and agent_steps:
        word = "Carry on training"
    elif done and copied:
        word = "Start training from the copy"
    elif out["kind"] == "from":
        short = f" (save at {_short(steps)} steps)" if steps else ""
        word = f"Start from {source}{short}"
    elif out["kind"] == "replays":
        word = "Copy replays"
    else:
        word = "Start training"
    return {"chip": chip, "line": line, "word": word}


def copy_view(folder: RunFolder) -> dict[str, Any] | None:
    """The bot's copy of replays for its page: the progress the copy writes as it goes, or for a copy
    finished before it wrote one, what its pretrain.json kept; None when it has none."""
    work = folder.root / PRETRAIN_COPY
    data = read_copy_progress(work)
    if data is not None:
        return data
    try:
        details = json.loads((work / "pretrain.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(details, dict):
        return None
    large = details.get("large") or {}
    from nitro import pretrain  # loads PyTorch: only for a copy older than its progress file

    progress = {
        "history": details.get("epochs", []),
        "before": details.get("before"),
        "continued_replays": (details.get("continued_from") or {}).get("replays", 0),
    }
    return {
        "finished": True,
        "doing": "done",
        "learned": details.get("replays", 0),
        "limit": details.get("replays", 0),
        "held_back": details.get("held_out_replays", 0),
        "rounds": pretrain.chart_rounds(progress) if large else [],
        "skill": details.get("skill"),
        "skill_every": 0,
        "by_size": large.get("by_size", {}),
    }


def start_choices(runs: Path, own: str) -> list[dict[str, Any]]:
    """What a bot can start from: every other bot with a save (its saves, newest first)."""
    return [
        {"value": f.root.name, "label": f.root.name, "saves": [int(p.name) for p in reversed(saves)]}
        for f in sorted(bot_folders(runs), key=lambda f: f.root.name.lower())
        if f.root.name != own and (saves := f.complete_checkpoints())
    ]


def damaged(folder: RunFolder) -> str:
    """Which of the files a bot cannot be read without is missing or damaged (its settings file gone, its
    run.json cut short, as by a power cut), in plain words; "" when both are there."""
    if not folder.settings.is_file():
        what = f"Its file {folder.settings.name} is missing."
    else:
        try:
            Path(json.loads(folder.info.read_text(encoding="utf-8"))["settings_dir"])
            return ""
        except (OSError, ValueError, KeyError, TypeError):
            kept = "settings and saves are" if folder.complete_checkpoints() else "settings are"
            return (
                f"Its file {folder.info.name}, which says where its settings came from, is damaged. Its "
                f"{kept} still here. Repair this bot: that writes the file anew."
            )
    kept = " Its saves are still in its folder." if folder.complete_checkpoints() else ""
    return f"{what}{kept} If you have a copy of that file, put it back in its folder."


def settings_words(folder: RunFolder, err: ConfigError) -> str:
    """The mistakes in the bot's settings file for its page: each line as it is written there, then what is
    wrong with it."""
    try:
        lines = folder.settings.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        lines = []
    out = []
    for issue in err.issues:
        written = lines[issue.line - 1].strip() if issue.line and issue.line <= len(lines) else ""
        written = re.split(r"\s+#", written)[0]  # without the comment after it
        name = "" if not issue.path or issue.path.rpartition(".")[2] in written else f"{issue.path}: "
        said = issue.message.replace("this is not valid TOML: ", "NitroLearn cannot read this line: ")
        out.append((f"Line {issue.line}:  {written}\n    " if written else "") + name + said)
        if issue.hint:
            out.append(f"    {issue.hint}")
    return "\n".join(out)


UNREADABLE = "One of its files is damaged, so NitroLearn cannot show it."
_LOCKED = "NitroLearn cannot open "


def locked(err: OSError) -> str:
    """A file that cannot be opened now (an antivirus or an editor holds it), in plain words."""
    name = Path(str(err.filename)).name if err.filename else "one of its files"
    return f"{_LOCKED}{name} right now; another program may be using it. It tries again by itself."


# A bot's folder -> its settings file's and run.json's versions, its settings and why they cannot be read.
_SETTINGS: dict[Path, tuple[Any, NitroConfig | None, str]] = {}
_WORDS: dict[Path, str] = {}  # and its settings file's mistakes line by line, for "Show details"
_MENDS: dict[Path, list[problems.Action]] = {}  # and the buttons that put the first of them right


def listed_settings(folder: RunFolder) -> tuple[NitroConfig | None, str]:
    """The bot's settings as the Bots page lists it, or None and why they cannot be read; read again only when
    its settings file or run.json changed (reading them took most of a refresh of many bots)."""
    try:
        files = (folder.settings.stat(), folder.info.stat())
        version = tuple((s.st_ino, s.st_mtime_ns, s.st_size) for s in files)
    except OSError:
        version = None
    known = _SETTINGS.get(folder.root)
    if version is not None and known is not None and known[0] == version:
        return known[1], known[2]
    config, problem = None, ""
    try:
        config = folder.load_settings()
    except ConfigError as err:
        found = problems.from_error(err)
        problem = found.text if NOT_UTF8 in str(err) else problems.mistakes(str(err))
        _WORDS[folder.root] = settings_words(folder, err)
        _MENDS[folder.root] = _mends(folder, err)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        if isinstance(err, OSError) and not isinstance(err, FileNotFoundError):
            return None, locked(err)  # not kept: it can be over in a moment
        problem = damaged(folder)
        if not problem:
            problem = problems.from_error(err).text
            _WORDS[folder.root] = NOT_UTF8 if isinstance(err, UnicodeDecodeError) else str(err)
    if version is not None:
        _SETTINGS[folder.root] = (version, config, problem)
    return config, problem


def _mends(folder: RunFolder, err: ConfigError) -> list[problems.Action]:
    from nitro.dashboard import fixing

    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        return fixing.mends(folder, err.issues, _settings_dir(folder))
    return []


def _settings_dir(folder: RunFolder) -> Path:
    return Path(json.loads(folder.info.read_text(encoding="utf-8"))["settings_dir"])


def _saved_settings_usable(folder: RunFolder) -> bool:
    """Whether a save of the bot can give its settings back (`fixing.last_good`)."""
    from nitro.dashboard import fixing

    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        return fixing.last_good(folder, _settings_dir(folder)) is not None
    return False


def problem_parts(folder: RunFolder, problem: str) -> dict[str, Any]:
    """The details of a bot's `problem` and the buttons that put it right."""
    who = {"bot": folder.root.name}
    back = {"do": "last_settings", "label": "Go back to the settings of its last save", **who}
    look = {"do": "open_settings_file", "label": "Open the settings file", **who}
    if problem.startswith(_LOCKED):
        return {}
    if damaged(folder):
        from nitro.dashboard import fixing

        folder_button = {"do": "open_bot_folder", "label": "Open its folder", **who}
        if folder.settings.is_file():
            repair = {"do": "repair_bot", "label": "Repair this bot", **who}
            return {"problem_actions": [repair, folder_button]}
        take = {**back, "label": "Take the settings of its last save"}
        first = [take] if _saved_settings_usable(folder) else fixing.starter(folder)
        return {"problem_actions": [*first, folder_button]}
    words = _WORDS.get(folder.root, "")
    if NOT_UTF8 in words:
        return {"problem_actions": [{"do": "repair_settings", "label": "Repair the file", **who}]}
    actions = [*_MENDS.get(folder.root, []), *([back] if _saved_settings_usable(folder) else []), look]
    return {"problem_details": words, "problem_actions": actions}


def summary(folder: RunFolder) -> dict[str, Any]:
    """One bot as the dashboard lists it."""
    saves = folder.complete_checkpoints()
    speed = recent_speed(folder)
    row = newest(folder)
    state = running(folder)
    config, problem = listed_settings(folder)
    so_far = folder.copy_so_far() if saves else None
    own = [] if so_far is not None else saves  # a save of an unfinished copy is not its own networks
    copies = config is not None and config.pretrain.enabled
    copying = ((folder.root / "pretrained").is_dir() or copies) and not own
    agent_steps = int(row.get("agent_steps", 0)) or (int(saves[-1].name) if saves else 0)
    start = start_state(folder, config, own, agent_steps)
    status = "training" if state else ("problem" if problem else "stopped")
    if state and copying:
        status = "copying"
    out: dict[str, Any] = {
        "name": folder.root.name,
        "status": status,
        "problem": problem,
        **(problem_parts(folder, problem) if problem else {}),
        # Not a mistake in its settings: one of its files is missing, damaged or cannot be opened now.
        "damaged": bool(problem and (problem.startswith(_LOCKED) or damaged(folder))),
        "saves": len(saves),
        "newest_save": int(saves[-1].name) if saves else None,
        "agent_steps": agent_steps,
        "steps_per_second": speed,
        "reward_per_step": row.get("reward_per_step"),
        "touches": row.get("touches_per_minute"),
        "updated": _last_change(folder),
        "started_from": start["source"] if start["kind"] == "from" else "",
        "start": start,
        "start_word": start["word"],
        "copied_replays": (folder.root / "pretrained").is_dir(),
        # Its first start copies the replays, saves and stops; the next one trains.
        "copy_first": copies and not own,
        "copy_so_far": so_far,  # its save holds the copy part-way: {"learned", "limit"} replays
        "warmup": warmup(config, start, agent_steps) if own else None,
        "parameters": network_size(folder) if saves else None,
        "livery": livery.read(folder.root),  # its emblem: {mark, main, contrast, flip, chosen, number}
        # Which exploiter phase it is in; empty with exploiters off.
        "exploiters": exploiter_line(folder.root, config, int(saves[-1].name) if saves else 0)
        if config
        else "",
    }
    out["ended"] = None if state else ended(folder, saves)
    if state:
        out["running_since"] = state.get("started", 0)
        out["running_seconds"] = max(0.0, time.time() - float(state.get("started", time.time())))
        # Whether a round of training has ended since this start: until then its numbers are older ones, or
        # the file holds only its header.
        out["counted"] = bool(row) and _modified(folder.metrics) >= float(state.get("started", 0))
    if config is not None:
        out.update(
            {
                "team_size": config.env.team_size,
                "tick_skip": config.env.tick_skip,
                "observation": config.env.observation,
                "ball_prediction": list(config.env.ball_prediction),
                "encoder": config.model.encoder,
                "gco": config.model.value_heads_apart,  # the GCO design: a value side with heads of its own
                "obs_team_size": config.env.obs_team_size,
                "sizes": watch_sizes(config),
                "checkpoint_minutes": config.run.checkpoint_minutes,
                "checkpoint_steps": config.run.checkpoint_steps,  # above 0: saves go by steps
            }
        )
    return out


def warmup(config: NitroConfig | None, start: dict[str, Any], agent_steps: int) -> dict[str, Any] | None:
    """The value warm-up of a bot started from replays, for its Overview: its setting, its steps and
    how many are trained (the policy is held still until then, nitro.training); None when it has none."""
    if config is None or start["kind"] != "replays":
        return None
    steps = config.pretrain.value_warmup_steps
    if not steps:
        return None
    return {"path": "pretrain.value_warmup_steps", "steps": steps, "done": min(agent_steps, steps)}


# The most players a side the simulator plays (nitro_core::snapshot::MAX_CARS, 8 cars).
MOST_A_SIDE = 4


def watch_sizes(config: NitroConfig) -> list[int]:
    """The team sizes a bot can play: its own; with a padded observation every size up to its room;
    with an attention encoder every size the simulator plays, since it reads any number of cars (how well
    beyond the sizes it trained at is not measured). Other sizes would change what a network reads. A
    multi-model bot plays its own size: its models' views are of that game."""
    if config.selector.specialists:
        return [config.env.team_size]
    if config.model.uses_attention:
        return list(range(1, MOST_A_SIDE + 1))
    if config.env.obs_team_size:
        return list(range(1, config.env.obs_team_size + 1))
    return [config.env.team_size]


def wandb_url(folder: RunFolder) -> str:
    """The run's W&B page, when it has one (`nitro.tracking` keeps it in wandb_run.json)."""
    try:
        note = json.loads((folder.root / "wandb_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    url = note.get("url", "") if isinstance(note, dict) else ""
    return url if isinstance(url, str) and url.startswith("https://") else ""


def _goal_share(folder: RunFolder, column: str, rows: int = 100) -> float | None:
    """The share of the goals the training side scored in its last `rows` iterations' games against `column`
    ("exploiter" or "vs_main"), or None without any."""
    header = ends(folder).header
    names = (f"{column}_games", f"{column}_goal_share")
    places = [header.index(c) if c in header else -1 for c in names]
    if min(places) < 0:
        return None
    games = wins = 0.0
    for row in newest_rows(folder, rows):
        n, share = (number(row[i]) for i in places)
        if n and share is not None:
            games, wins = games + n, wins + n * share
    return wins / games if games else None


def exploiter_line(bot: Path, config: NitroConfig, saved_steps: int) -> str:
    """Which exploiter phase the bot (run folder `bot`, newest save at `saved_steps`) is in, for its page;
    empty with exploiters off."""
    x = config.exploiters
    if not x.enabled:
        return ""
    try:
        current = exploiters.pending(bot, saved_steps)
    except exploiters.ExploiterError as err:
        return f"Exploiters: {problems.from_error(err).text}"
    if current is not None:
        row = newest(current.folder)
        done = max(0, int(row.get("agent_steps", current.paused_at)) - current.paused_at)
        games, share, low, high = (row.get(c) for c in exploiters.RECENT_COLUMNS)
        scores = (
            f"; it takes {share:.0%} of the goals against the bot in its last {games:,.0f} games "
            f"({low:.0%}-{high:.0%}) and stops early at {x.target_share:.0%}"
            if games and share is not None and low is not None and high is not None
            else ""
        )
        return (
            f"Exploiter phase: exploiter {current.number} is learning to beat the bot as it was at "
            f"{_short(current.paused_at)} steps ({_short(done)} steps done, at least {_short(x.min_steps)}, "
            f"at most {_short(x.max_steps)}{scores}). The bot itself waits till then."
        )
    retiring = x.retire_share > 0
    try:
        playing = exploiters.playing(bot, saved_steps, x.keep, retiring)
        finished = [e for e in exploiters.exploiters(bot) if e.finished and e.paused_at <= saved_steps]
    except exploiters.ExploiterError as err:
        return f"Exploiters: {problems.from_error(err).text}"
    at = exploiters.read_next(bot)
    last = f" Last: {exploiters.result_text(finished[-1])}." if finished else ""
    stand = _standings(bot, finished, playing, saved_steps) if retiring else ""
    if not playing:
        phase = "the first phase" if not finished else "the next phase"
        when = f"begins at {_short(at)} steps" if at is not None else "is set when the bot next starts"
        none = "none yet" if not finished else "none playing"
        return f"Exploiters: {none}; {phase} {when}.{last}{stand}"
    share = _goal_share(RunFolder(bot), exploiters.MAIN_COLUMN)
    scores = f" (lately it scores {share:.0%} of the goals against them)" if share is not None else ""
    when = f" The next exploiter phase begins at {_short(at)} steps." if at is not None else ""
    who = "its exploiter plays" if len(playing) == 1 else f"its newest {len(playing)} exploiters play"
    return f"Main phase: {who} {x.share:.0%} of its games{scores}.{when}{last}{stand}"


def _standings(
    bot: Path, finished: list[exploiters.Exploiter], playing: list[exploiters.Exploiter], saved_steps: int
) -> str:
    """With exploiters.retire_share: each exploiter that plays, with the bot's share against it in the newest
    metrics row, and the newest 3 retired."""
    row = newest(RunFolder(bot))
    lines = []
    for e in playing:
        games, share, low = (row.get(c) for c in exploiters.score_columns(e.number))
        recent = (int(games), share, low) if games and share is not None and low is not None else None
        lines.append(exploiters.standing_text(e, True, recent))
    gone = [e for e in finished if e.plays and e.retired_by(saved_steps)]
    lines += [exploiters.standing_text(e, False) for e in gone[-3:]]
    return "".join(f" {line}." for line in lines)
