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
import zlib
from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast

from nitro import ending, first_hour, goback, problems, timeline
from nitro import exploiter_folders as exploiters  # no PyTorch
from nitro.config.loader import NOT_UTF8, ConfigError, ConfigIssue
from nitro.config.schema import NitroConfig, StartFromConfig
from nitro.dashboard import kept, livery, row_index
from nitro.dashboard.jobs import CONSOLE, JOB_TOKEN
from nitro.runs import _CHECKPOINT, PRETRAIN_COPY, RunFolder, read_copy_progress, source_paths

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
    if what.startswith("stop "):  # for a start by its job (ask_to_stop_start)
        what = "stop"
    try:
        request.unlink(missing_ok=True)
    except PermissionError:
        return None  # the writer still has it open (Windows): next time
    return what


def bot_folders(runs: Path) -> list[RunFolder]:
    """Every bot (run folder) in `runs`, newest first."""
    return [folder for folder, _ in dated_folders(runs)]


def dated_folders(runs: Path) -> list[tuple[RunFolder, float]]:
    """`bot_folders`, each with when it last changed."""
    if not runs.is_dir():
        return []
    found = (p for p in runs.iterdir() if p.is_dir())
    folders = [folder for p in found if (folder := RunFolder(p)).info.is_file() or lost_info(folder)]
    dated = [(folder, _last_change(folder)) for folder in folders]
    return sorted(dated, key=lambda one: one[1], reverse=True)


def lost_info(folder: RunFolder) -> bool:
    """Whether a folder without run.json is a bot that lost it (deleted by hand or by an antivirus): it has a
    settings file and a save. Its page offers to repair it; without this it would be gone from the list."""
    return (
        not folder.root.name.startswith(".")
        and not folder.info.exists()
        and folder.settings.is_file()
        and bool(saves_of(folder))
    )


def blank(file: Path) -> bool:
    """Whether a file is there and holds nothing, as a power cut can leave it. As a settings file it would
    read as every setting at its default."""
    try:
        with file.open("rb") as handle:
            return not handle.read(4096).strip(b"\0 \t\r\n\xef\xbb\xbf")
    except OSError:
        return False


def _modified(file: Path) -> float:
    try:
        return file.stat().st_mtime
    except OSError:
        return 0.0


def _last_change(folder: RunFolder) -> float:
    return max(_modified(file) for file in (folder.metrics, folder.settings, folder.info))


def running(folder: RunFolder) -> dict[str, Any] | None:
    """What `running.json` says when its process is still alive, else None (a crash can leave the file; a
    process of another program that took its number after a restart is not taken for it)."""
    try:
        info: dict[str, Any] = json.loads((folder.root / RUNNING).read_text(encoding="utf-8"))
        pid, info["started"] = int(info["pid"]), float(info.get("started") or 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if same_in_original(folder, info, RUNNING):
        return None
    return info if pid_alive(pid) and _is_python(pid) else None


def ask_to_stop_start(folder: RunFolder, token: str) -> None:
    """Asks the trainer started with the job `token`, which still loads, not to train."""
    (folder.root / STOP_REQUEST).write_text(f"stop {token}\n", encoding="utf-8")


def start_was_stopped(folder: RunFolder) -> bool:
    """Whether Stop was pressed for this very start before it trained: a request of its own job. Any other
    request there is older than this start and means nothing."""
    token = os.environ.get(JOB_TOKEN, "")
    try:
        return bool(token) and token in (folder.root / STOP_REQUEST).read_text(encoding="utf-8").split()
    except (OSError, ValueError):
        return False


def _original(folder: RunFolder, info: dict[str, Any]) -> Path | None:
    """The bot whose trainer wrote `info` (it names its folder in "bot"), when `folder` is a copy made of that
    bot's folder; None otherwise, also when that bot is not there (this one was renamed)."""
    name = info.get("bot")
    if not isinstance(name, str) or name == folder.root.name:
        return None
    try:
        other = folder.root.with_name(name)
        # The same folder under another name: Windows takes capitals and small letters alike.
        return other if (other / "run.json").is_file() and not other.samefile(folder.root) else None
    except (OSError, ValueError):
        return None


def same_in_original(folder: RunFolder, info: dict[str, Any], file: str) -> bool:
    """Whether `info`, read from the `file` in `folder`, came there with a copy of the bot's folder made while
    it trained: the process it names is the original's, whose own `file` says so too."""
    original = _original(folder, info)
    if original is None:
        return False
    try:
        theirs = json.loads((original / file).read_text(encoding="utf-8"))
        return all(theirs.get(key) == info.get(key) for key in ("pid", "bot")) and (
            float(theirs.get("started") or 0) == float(info.get("started") or 0)
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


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


def _last_trained(folder: RunFolder, saves: Sequence[Path]) -> float:
    """When training last wrote the bot's metrics or its newest save. Going back to a save cuts the metrics
    too, and notes itself after that: no training."""
    metrics = _modified(folder.metrics)
    if metrics <= _modified(folder.root / goback.HISTORY):
        metrics = 0.0
    return max(metrics, _modified(saves[-1] / "state.pt") if saves else 0.0)


def ended(folder: RunFolder, saves: Sequence[Path]) -> dict[str, Any] | None:
    """How the training of a bot that is not training last ended (`nitro.ending`): {"how", "at", "why",
    "save", "saved"}, the newest save it carries on from and when that was made. A running.json whose trainer
    is gone and wrote no ending is "cut_off" (the PC switched off, its program closed), at its newest numbers.
    None when nothing says: a bot not started yet, or one last trained before this file, or since it by an
    older NitroLearn that does not write it."""
    found = ending.read(folder.root)
    newest_change = _last_trained(folder, saves)
    if found is not None and newest_change > found["at"] + _TRAINED_SINCE:
        found = None
    try:
        left = json.loads((folder.root / RUNNING).read_text(encoding="utf-8"))
        # A copy made while the bot trained: that training was not this one's.
        started = 0.0 if _original(folder, left) is not None else float(left.get("started", 0))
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


def _went_back(folder: RunFolder) -> bool:
    """Whether it went back to a save (or got its training back) and has not trained since."""
    turns = goback.history(folder.root)
    starts = [line["at"] for line in timeline.read(folder.root) if line["what"] == timeline.START]
    return bool(turns) and float(turns[-1]["at"]) > (starts[-1] if starts else 0.0) and "to" in turns[-1]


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
            # Left behind by a trainer that ended. Taken away by renaming it: another one starting now may
            # have done that already and written its own, which is then given back.
            taken = marker.with_name(f"{RUNNING}.{os.getpid()}-{threading.get_ident()}")
            try:
                os.replace(marker, taken)
            except FileNotFoundError:
                continue
            if taken.read_text(encoding="utf-8") != text:
                os.replace(taken, marker)
                return False
            taken.unlink(missing_ok=True)
            continue
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(info))
        for taken in folder.root.glob(f"{RUNNING}.*"):  # the PC went off before one of these was deleted
            pid = taken.name.removeprefix(f"{RUNNING}.").partition("-")[0]
            if pid.isdigit() and not pid_alive(int(pid)):
                with contextlib.suppress(OSError):
                    taken.unlink()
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


_ANSWERS_KEPT = 8  # of one file (`Metrics.once`)
T = TypeVar("T")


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
    seen: bytes = b""  # the last bytes read (`_before`)
    header_mark: int = 0  # the header line's checksum
    marks: list[tuple[int, int, int]] = field(default_factory=list)  # a long file's (`row_index.Rows`)
    thin: dict[int, array[float]] = field(default_factory=dict)  # and its thinned rows' numbers
    worked: dict[Any, tuple[Any, Any]] = field(default_factory=dict)  # answers from it as it is now (`once`)

    def once(self, name: Any, about: Any, work: Callable[[], T]) -> T:
        """What `work` makes of these rows and of `about`, kept under `name` until the file or `about`
        changes: the page of a bot that does not train asks the same every few seconds. Not to be changed by
        who gets it."""
        mark = (self.identity, self.count, about)
        held = self.worked.get(name)
        if held is None or held[0] != mark:
            if len(self.worked) >= _ANSWERS_KEPT:
                self.worked.clear()
            held = self.worked[name] = (mark, work())
        found: T = held[1]
        return found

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
            if not every:
                self.prefetch(rows)
            parsed = self._parse(sorted(set(rows))) if every else self.parsed
            table = [parsed[row] for row in rows]
        thin, tail = set(self.thin_rows), range(self.tail_first, self.count)
        charted = [every or row in tail or row in thin for row in rows]
        whole, width = all(charted), len(self.header)
        # Many columns: every number side by side, so a column is one slice of them.
        cells = array("d", b"".join(map(array.tobytes, table))) if len(columns) > 16 else None
        out: dict[str, list[float | None]] = {}
        for column in columns:
            index = self.columns[column]._index if column in self.columns else self.charted.get(column)
            if index is None:
                out[column] = [None] * len(rows)
                continue
            found = cells[index::width] if cells else array("d", [numbers[index] for numbers in table])
            numbers = (found if column in self.columns else array("f", found)).tolist()
            if column not in self.columns and not whole:  # a chart's column: on its kept rows only
                numbers = [v if ok else math.nan for v, ok in zip(numbers, charted, strict=True)]
            # One that is no number makes the sum none; a sum past the largest number only looks closer.
            if math.isfinite(sum(numbers)):
                out[column] = cast(list[float | None], numbers)
            else:
                out[column] = [v if math.isfinite(v) else None for v in numbers]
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

    def keep_new(self, before: int) -> None:
        """Chooses the rows kept for the charts among those from `before` on (0: among all of them, anew): of
        a long file read at once, the rows neither thinned in nor among the newest are not."""
        if not before:
            self.stride, self.tail_first = _kept_at(self.count)
            self.thin_rows = list(range(0, self.count, self.stride))
            return
        newest = self.count - 2 * _TAIL_ROWS
        for row in range(before, self.count):
            if row < newest and row % self.stride:
                self._skip(row)
            else:
                self._keep(row)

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
                wanted = sorted(set(rows))  # those that were there too
            self.parsed.update(self._parse(wanted))

    def _parse(self, wanted: list[int]) -> dict[int, array[float]]:
        """The numbers of the rows `wanted` (in order), read from the file."""
        from nitro import _core

        if self.file is None or not wanted:
            return {}
        if self.thin and any(row in self.thin for row in wanted):
            known = {row: self.thin[row] for row in wanted if row in self.thin}
            return known | self._parse([row for row in wanted if row not in known])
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
    found, fresh = _CACHE.get(file), False
    identity = (stat.st_dev, stat.st_ino, stat.st_mtime, stat.st_size)
    if found and found.identity == identity:
        return found
    if (
        found is None
        or found.identity[:2] != identity[:2]
        or stat.st_size < found.offset
        or _before(file, found.offset) != found.seen
        or (found.header and _header_mark(file) != found.header_mark)
    ):
        before, found, fresh = found, Metrics(file=file), True  # a new or rewritten file
        if _read_header(found, file) and stat.st_size >= row_index.FROM:
            _carry_on(found, before)
    if not found.header and not _read_header(found, file):
        found.identity = identity
        _CACHE[file] = found
        return found
    from nitro import _core

    count, offset = found.count, found.offset
    starts, ends, quoted, found.offset = _core.csv_rows(file, offset, len(found.header))
    _add_rows(found, array("q", starts), array("q", ends), set(quoted))
    if fresh:
        found.keep_new(0)
    elif found.count > count:
        found.keep_new(count)
    if found.count and (found.count > count or not found.last):
        found.last = found.cells(found.count - 1)
    found.seen = _before(file, found.offset)
    if found.offset - offset >= row_index.FROM:
        _keep_rows(found, file)
    found.identity = identity
    _CACHE[file] = found
    return found


def _kept_at(count: int) -> tuple[int, int]:
    """The stride and the first of the newest rows kept (`Metrics.stride`, `tail_first`) once `count` rows
    were read at once: what keeping or skipping them one by one comes to."""

    def stride(rows: int) -> int:
        found = 1
        while -(-rows // found) > _THIN_ROWS:
            found *= 2
        return found

    row = count - 2 * _TAIL_ROWS - 1  # the last one that may be skipped
    while row > 0 and row % stride(row) == 0:
        row -= 1
    first = row + 1 if row > 0 else 0
    while count - first >= 2 * _TAIL_ROWS:
        first += _TAIL_ROWS
    return stride(count), first


def _carry_on(found: Metrics, before: Metrics | None) -> None:
    """Takes over into `found` (its header read) the rows known of its file, from `before` or kept on disk,
    that are still there, so only what follows them is read."""
    assert found.file is not None
    known: Metrics | row_index.Rows | None = before
    count = 0
    if before is not None and before.marks and before.header_mark == found.header_mark:
        count = row_index.valid_rows(found.file, before.marks)
    if not count:
        known = row_index.load(found.file, found.header_mark, len(found.header))
        count = row_index.valid_rows(found.file, known.marks) if known is not None else 0
    if known is None or not count:
        return
    found.count, found.offset = count, next(at for row, at, _ in known.marks if row == count)
    found.starts, found.ends = known.starts[:count], known.ends[:count]
    found.marks = [mark for mark in known.marks if mark[0] <= count]
    found.thin = {row: numbers for row, numbers in known.thin.items() if row < count}


def _keep_rows(found: Metrics, file: Path) -> None:
    """Marks the long file just read, reads the numbers of its thinned rows (the charts ask for them next) and
    keeps all of it for the next start."""
    found.marks = row_index.marks(file, found.starts, found.offset)
    if not found.marks:  # cut meanwhile: the next call sees another file
        return
    found.thin = found._parse(found.thin_rows)
    rows = row_index.Rows(found.header_mark, found.offset, found.starts, found.ends, found.marks, found.thin)
    row_index.save(file, rows, len(found.header))


def _before(file: Path, offset: int) -> bytes:
    """The bytes just before `offset`: about the last row read, whose numbers no other training repeats."""
    size = min(offset, 4096)
    with file.open("rb") as handle:
        handle.seek(offset - size)
        return handle.read(size)


def _text(line: bytes) -> str:
    return line.decode("utf-8", errors="replace").removesuffix("\r")


def _header_mark(file: Path) -> int:
    """The checksum of the header line."""
    with file.open("rb") as handle:
        return zlib.crc32(handle.readline())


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
    found.header_mark = zlib.crc32(line)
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
_TOUCHES: dict[Path, tuple[Any, float | None]] = {}


def recent_touches(folder: RunFolder) -> float | None:
    """Ball touches a minute over the newest rounds: after every start and save all games begin anew at once,
    and in the round after that hardly a car has reached the ball. Read again when the metrics changed."""
    found = ends(folder)
    if "touches_per_minute" not in found.header or not found.last:
        return None
    known = _TOUCHES.get(folder.metrics)
    if known is None or known[0] != found.identity:
        at = found.header.index("touches_per_minute")
        touches = [v for row in newest_rows(folder, LATEST_ROUNDS) if (v := number(row[at])) is not None]
        known = _TOUCHES[folder.metrics] = (found.identity, sum(touches) / len(touches) if touches else None)
    return known[1]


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


_SAVES: dict[Path, tuple[float, dict[str, Path]]] = {}  # checkpoints folder -> (when looked into, its saves)
_LOOK_AGAIN = 60.0  # seconds after which every save of a bot is looked into again


def saves_of(folder: RunFolder) -> list[Path]:
    """`folder.complete_checkpoints()` for what the pages show and ask for every few seconds: a bot has
    hundreds of saves, and a finished save stays finished. The folder is listed each time, so a new save and a
    deleted one show at once, and the newest save is looked into each time; an older one only every
    `_LOOK_AGAIN` seconds (its folder still there, but its state.pt taken out by hand: it shows until then).
    Not for work on the saves."""
    place, now = folder.checkpoints, time.monotonic()
    try:
        names = sorted(name for name in os.listdir(place) if _CHECKPOINT.match(name))
    except (FileNotFoundError, NotADirectoryError):
        return []
    at, known = _SAVES.get(place, (now, {}))
    if now - at >= _LOOK_AGAIN:
        at, known = now, {}
    found: list[Path] = []
    for name in reversed(names):
        path = known.get(name) if found else None
        if path is None:
            path = place / name
            if not (path / "state.pt").is_file():
                continue
        found.append(path)
    found.reverse()
    _SAVES[place] = (at, {path.name: path for path in found})
    return found


_FACTS: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}  # save file -> (its time and size, save_facts)


def save_facts(file: Path, settings: bool = False) -> dict[str, Any]:
    """What the dashboard reads from a save (a checkpoint's state.pt) without PyTorch: its networks'
    parameters, its agent steps and where its run started from. With `settings` also the fixed
    settings it was made with. Read once per version of the file, those of a bot's save kept for the next
    start; {} for one it cannot read."""
    try:
        stat = file.stat()
    except OSError:
        return {}
    mark = (stat.st_mtime_ns, stat.st_size)
    known = _FACTS.get(str(file))
    if known is None or known[0] != mark or (settings and "settings" not in known[1]):
        bot = file.parents[2] if file.name == "state.pt" and file.parents[1].name == "checkpoints" else None
        place = kept.place(bot, "saves") if bot is not None and not settings else None
        made_from = [file.parent.name, *mark, kept.code(sys.modules[__name__])]
        facts = kept.read_json(place, made_from)
        if facts is None:
            try:
                facts = _facts(_state(file, held=True))
            except OSError:  # held by another program: not kept, it can be over in a moment
                return {}
            if facts:
                kept.write_json(place, made_from, {k: v for k, v in facts.items() if k != "settings"})
        known = _FACTS[str(file)] = (mark, facts)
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


def network_size(folder: RunFolder, saves: Sequence[Path] | None = None) -> dict[str, int] | None:
    """The parameters of the networks in the bot's newest save: in all, and in the shared trunk (with the
    attention encoder), the policy and the value network. None without a save, or one it cannot read. `saves`:
    its `complete_checkpoints` when known."""
    saves = folder.complete_checkpoints() if saves is None else saves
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
            return save_facts(where / "state.pt", True).get("settings", {}).get(path)
        folder = RunFolder(where)
        if folder.info.is_file():
            saves = [p for p in folder.complete_checkpoints() if not at or int(p.name) == at]
            return save_facts(saves[-1] / "state.pt", True).get("settings", {}).get(path) if saves else None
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
        if f.root.name != own and (saves := saves_of(f))
    ]


def damaged(folder: RunFolder, saves: Sequence[Path] | None = None) -> str:
    """Which of the files a bot cannot be read without is missing or damaged (its settings file gone, its
    run.json cut short, as by a power cut), in plain words; "" when both are there. `saves`: its
    `complete_checkpoints` when known."""
    if saves is None:
        saves = folder.complete_checkpoints()
    if not folder.settings.is_file():
        what = f"Its file {folder.settings.name} is missing."
    elif blank(folder.settings):
        what = f"Its file {folder.settings.name} is empty, as a power cut can leave it."
    else:
        try:
            Path(json.loads(folder.info.read_text(encoding="utf-8"))["settings_dir"])
            return ""
        except (OSError, ValueError, KeyError, TypeError):
            kept = "settings and saves are" if saves else "settings are"
            return (
                f"Its file {folder.info.name}, which says where its settings came from, is "
                f"{'damaged' if folder.info.exists() else 'missing'}. Its "
                f"{kept} still here. Repair this bot: that writes the file anew."
            )
    kept = " Its saves are still in its folder." if saves else ""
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
        if slip := _slip(lines, issue):
            said = f"{slip}. {said}"
        out.append((f"Line {issue.line}:  {written}\n    " if written else "") + name + said)
        if issue.hint:
            out.append(f"    {issue.hint}")
    return "\n".join(out)


def _slip(lines: list[str], issue: ConfigIssue) -> str:
    """What to do about a line that cannot be read, when it is one of the usual slips of the pen; "" else."""
    if "TOML says" not in issue.message or not issue.line or issue.line > len(lines):
        return ""
    if "Unclosed array" in issue.message:
        return "a list in the lines before it misses its closing ]"
    if "Cannot declare" in issue.message or "Cannot overwrite" in issue.message:
        return "this is in the file twice: take one of the two out"
    line = lines[issue.line - 1]
    value = re.split(r"\s+#", line.partition("=")[2])[0].strip()
    if re.fullmatch(r"-?\d+,\d+", value):
        return f"use a dot for the decimal point: {value.replace(',', '.')}"
    if re.search("[\u201c\u201d\u201e\u2018\u2019]", value):
        return 'use straight quotes: "'
    if value.count('"') % 2:
        return 'a quote " is missing'
    return ""


def _with_slip(folder: RunFolder, err: ConfigError, said: str) -> str:
    """`said` (`problems.mistakes`) with the answer to a usual slip in the line it names."""
    try:
        lines = folder.settings.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        return said
    for issue in err.issues:
        unreadable = f"Line {issue.line} is not written the way a settings file is"
        if unreadable in said and (slip := _slip(lines, issue)):
            said = said.replace(unreadable, f"{unreadable}: {slip}", 1)
    return said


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
        if blank(folder.settings):
            problem = damaged(folder)
        else:
            config = folder.load_settings()
    except ConfigError as err:
        found = problems.from_error(err)
        words = _with_slip(folder, err, problems.mistakes(str(err)))
        problem = found.text if NOT_UTF8 in str(err) else words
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
        if folder.settings.is_file() and not blank(folder.settings):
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


def summary(folder: RunFolder, changed: float | None = None) -> dict[str, Any]:
    """One bot as the dashboard lists it. `changed`: when it last changed, when known (`dated_folders`)."""
    saves = saves_of(folder)
    speed = recent_speed(folder)
    row = newest(folder)
    state = running(folder)
    going_back = state is not None and state.get("command") == [goback.COMMAND]  # its saves move
    if going_back:
        state = None
    config, problem = listed_settings(folder)
    so_far = folder.copy_so_far(saves) if saves else None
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
        "damaged": bool(problem and (problem.startswith(_LOCKED) or damaged(folder, saves))),
        "saves": len(saves),
        "newest_save": int(saves[-1].name) if saves else None,
        "agent_steps": agent_steps,
        "steps_per_second": speed,
        "reward_per_step": row.get("reward_per_step"),
        "touches": recent_touches(folder),
        "updated": _last_change(folder) if changed is None else changed,
        "started_from": start["source"] if start["kind"] == "from" else "",
        "start": start,
        "start_word": start["word"],
        "copied_replays": (folder.root / "pretrained").is_dir(),
        "going_back": going_back,
        "set_aside": (folder.root / goback.FOLDER).is_dir(),
        # Its first start copies the replays, saves and stops; the next one trains.
        "copy_first": copies and not own,
        "copy_so_far": so_far,  # its save holds the copy part-way: {"learned", "limit"} replays
        "warmup": warmup(config, start, agent_steps) if own else None,
        "parameters": network_size(folder, saves) if saves else None,
        "livery": livery.read(folder.root),  # its emblem: {mark, main, contrast, flip, chosen, number}
        # Which exploiter phase it is in; empty with exploiters off.
        "exploiters": exploiter_line(folder.root, config, int(saves[-1].name) if saves else 0)
        if config
        else "",
    }
    out["ended"] = None if state else ended(folder, saves)
    out["went_back"] = not state and _went_back(folder)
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
                # The layers of a plain network, the policy's and the value's alike.
                "brain": list(config.model.policy)
                if config.model.encoder == "mlp"
                and not config.model.shared
                and config.model.policy == config.model.value
                else None,
                "gco": config.model.value_heads_apart,  # the GCO design: a value side with heads of its own
                "obs_team_size": config.env.obs_team_size,
                "sizes": watch_sizes(config),
                "checkpoint_minutes": first_hour.save_minutes(config, any(int(p.name) > 0 for p in saves)),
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
