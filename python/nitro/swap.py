"""Puts a downloaded release's files in place all at once (`nitro.update`): everything is made ready beside
NitroLearn first and written through to the disk, then each file is swapped in. What it replaces is kept until
NitroLearn has started once with the new files. A file another program holds takes everything back; a PC that
goes off in the middle finishes at the next start of NitroLearn (`finish_cut_short`, called by
`nitro/__init__.py`), so no start ever meets two versions mixed. A file whose contents the disk lost (a power
cut can leave the name with nothing in it) brings the version before back whole.

Only the standard library, and nothing of NitroLearn: at that start its other files may be of two versions."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

WORK = Path(".tmp") / "update"
UNDO, LIST = "undo", "swap.json"  # in WORK: what the release replaced, what is to be done
LAST = "swapped.json"  # the list of a finished swap, until NitroLearn has started with its files
LOST = b"\0" * 64  # how the end of a file reads whose contents never reached the disk
TRIES, WAIT = 20, 0.25  # a file a scanner looks at is free again within seconds
YOUNG = 3600.0  # seconds: a swap begun longer ago is surely cut short, whoever has its process number now


FIRST = ("python/nitro/swap.py", "python/nitro/__init__.py")  # what the next start finishes the rest with


def _move(source: Path, target: Path) -> None:
    """`os.replace`, tried again while another program holds one of the two (Windows)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(TRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == TRIES - 1:
                raise
            time.sleep(WAIT)


def _sum(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _on_disk(release: Path, files: Iterable[str]) -> dict[str, str]:
    """Writes the release's files through to the disk, so that a power cut after the swap cannot leave a name
    without its contents; the sum of each."""
    sums = {}
    for rel in files:
        with (release / rel).open("rb+") as file:  # Windows writes through only what is open for writing
            os.fsync(file.fileno())
        sums[rel] = _sum(release / rel)
    _names_on_disk(release, files)
    return sums


def _names_on_disk(root: Path, files: Iterable[str]) -> None:
    """The same for the folders the files stand in, where the system knows it (Windows does it by itself)."""
    if sys.platform == "win32":
        return
    for folder in {(root / rel).parent for rel in files}:
        with contextlib.suppress(OSError):
            known = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(known)
            finally:
                os.close(known)


def _whole(root: Path, release: Path, sums: Mapping[str, str]) -> bool:
    """Whether every file is there as the release has it, in place already or still beside it."""
    for rel, known in sums.items():
        file = release / rel if (release / rel).is_file() else root / rel
        try:
            if _sum(file) != known:
                return False
        except OSError:
            return False
    return True


def _lost(file: Path, known: str) -> bool:
    """Whether the disk lost the contents of a file that was in place: it is empty, or zeros at its end. One
    that only differs, or is gone, was changed by someone since."""
    try:
        data = file.read_bytes()
    except OSError:
        return False
    if hashlib.sha256(data).hexdigest() == known:
        return False
    return not data.strip(b"\0") or data.endswith(LOST)


def _swap_in(root: Path, release: Path, rel: str) -> None:
    new, target, undo = release / rel, root / rel, root / WORK / UNDO / rel
    if not new.is_file():
        return  # in already, before it was cut short
    if target.is_file():
        _move(target, undo)
    _move(new, target)


def _take_back(root: Path, release: Path, files: Sequence[str], dropped: Sequence[str] = ()) -> bool:
    """Puts what was replaced (and `dropped`) back, and the release's files back beside it, so that the swap
    could still be finished later. False when a file could not be put back."""
    whole = True
    for rel in reversed(files):
        target, undo, new = root / rel, root / WORK / UNDO / rel, release / rel
        try:
            if target.is_file() and not new.is_file():
                _move(target, new)
            if undo.is_file():
                _move(undo, target)
        except OSError:
            whole = False
    for rel in dropped:
        try:
            if (root / WORK / UNDO / rel).is_file() and not (root / rel).exists():
                _move(root / WORK / UNDO / rel, root / rel)
        except OSError:
            whole = False
    return whole


def swap(root: Path, release: Path, files: Sequence[str], dropped: Sequence[str]) -> list[str]:
    """Swaps in `files` of the folder `release` (on the same disk; the file that says the version last) and
    takes the `dropped` ones out; returns those that went. An OSError means that everything is as it was, but
    for a file held so hard that it could not even be put back: then `cut_short` says so, and the next start
    finishes the swap."""
    work = root / WORK
    files = [rel for rel in FIRST if rel in files] + [rel for rel in files if rel not in FIRST]
    _forget(root)  # what the update before this one replaced
    work.mkdir(parents=True, exist_ok=True)
    todo = {"pid": os.getpid(), "at": time.time(), "release": str(release), "sums": _on_disk(release, files)}
    todo |= {"files": list(files), "dropped": list(dropped)}
    partial = work / (LIST + ".partial")
    with partial.open("w", encoding="utf-8") as out:
        json.dump(todo, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(partial, work / LIST)
    try:
        for rel in files:
            _swap_in(root, release, rel)
    except OSError:
        if _take_back(root, release, files):
            _forget(root)
        raise
    gone = _drop(root, dropped)
    _names_on_disk(root, files)
    _done(root)
    return gone


def _drop(root: Path, dropped: Sequence[str]) -> list[str]:
    gone = []
    for rel in dropped:
        target = root / rel
        if not target.is_file():
            continue
        try:
            _move(target, root / WORK / UNDO / rel)
        except OSError:
            continue  # in use: it stays, and does no harm
        gone.append(rel)
        for folder in target.parents:
            if folder == root or root not in folder.parents:
                break
            try:
                folder.rmdir()  # only an empty one
            except OSError:
                break
    return gone


def cut_short(root: Path) -> bool:
    """Whether a swap is still to be finished."""
    return (root / WORK / LIST).is_file()


def _done(root: Path) -> None:
    """The swap is over; what it replaced stays until `_forget`."""
    with contextlib.suppress(OSError):
        os.replace(root / WORK / LIST, root / WORK / LAST)


def _forget(root: Path) -> None:
    for name in (LIST, LAST):
        with contextlib.suppress(OSError):
            (root / WORK / name).unlink(missing_ok=True)
    shutil.rmtree(root / WORK / UNDO, ignore_errors=True)


def _up_since() -> float:
    """When this PC was started (time.time()); 0.0 when it does not say."""
    try:
        if sys.platform == "win32":
            import ctypes

            ticks = ctypes.windll.kernel32.GetTickCount64
            ticks.restype = ctypes.c_ulonglong
            return time.time() - ticks() / 1000
        return time.time() - float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
    except (OSError, ValueError, AttributeError, IndexError):
        return 0.0


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        known = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(known) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


ROOT = Path(__file__).resolve().parents[2]


def _look_after(root: Path) -> bool:
    """The first start after a finished swap: what it replaced goes. True when the disk lost one of the new
    files: the swap then counts as cut short again, and `finish_cut_short` brings the old version back."""
    work = root / WORK
    try:
        todo = json.loads((work / LAST).read_text(encoding="utf-8"))
        lost = any(_lost(root / rel, known) for rel, known in dict(todo["sums"]).items())
        release = Path(todo["release"])
    except FileNotFoundError:
        return False
    except (OSError, ValueError, KeyError, TypeError):
        lost = False
    if not lost:
        _forget(root)
        return False
    shutil.rmtree(release, ignore_errors=True)
    os.replace(work / LAST, work / LIST)
    return True


def finish_cut_short(root: Path = ROOT) -> bool:
    """Finishes a swap the PC's end cut short; True when there was one. One still going on is left alone. When
    the disk lost one of the new files, the version before comes back instead."""
    work = root / WORK
    if not cut_short(root) and not _look_after(root):
        return False
    try:
        todo = json.loads((work / LIST).read_text(encoding="utf-8"))
        files, dropped = [str(f) for f in todo["files"]], [str(f) for f in todo["dropped"]]
        pid, at, release = int(todo["pid"]), float(todo["at"]), Path(todo["release"])
        sums = dict(todo.get("sums", {}))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if pid == os.getpid():
        return False
    if at > _up_since() and 0 <= time.time() - at < YOUNG and _alive(pid):
        return False  # still at it
    if not _whole(root, release, sums):
        if _take_back(root, release, files, dropped):
            _forget(root)
            shutil.rmtree(release, ignore_errors=True)
        return True
    try:
        for rel in files:
            _swap_in(root, release, rel)
    except OSError:
        return False  # a program holds a file: the next start tries again
    _drop(root, dropped)
    _names_on_disk(root, files)
    _done(root)
    _forget(root)  # just read, every one of them
    shutil.rmtree(release, ignore_errors=True)
    return True
