"""`nitro get-replays`: ready-made high-level replays for replay copying, without a ballchasing.com key.

The replays are ranked 1v1 and 2v2 games from 2024 or newer in which every player was Supersonic Legend,
picked from Rolv Arild's High-Level Rocket League Replay Dataset
(kaggle.com/datasets/rolvarild/high-level-rocket-league-replay-dataset) and Auro's sets of SSL duels and
doubles. They are published as the assets of one GitHub release: a manifest.json and chunks, each a zip of a
few hundred .replay files, the best-scored games first. Only the chunks needed for the number of replays
asked for are downloaded, each resumable (HTTP Range) and checked against its SHA-256; replays already
downloaded or converted are skipped.
They land in replays/dataset/<size>, the most skilled game newest (so a copy limited to N replays takes the
best N), and are converted into the store (with the timing fit) the way `nitro convert-replays` does.
With --converted the same games come from a second release, already converted and with no player's name or
account in them, straight into the store: nothing is left to convert. Its manifest names the converter they
were made with; a NitroLearn with another one is told so, as it would never read them.
Plain HTTPS through Python's own client, which on Windows trusts the system certificate store (so it works
behind antivirus HTTPS scanning); nothing listens on a port.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from nitro import replays

REPO = "AverageCoderx/NitroLearn-replays"
TAG = "dataset-v1"
MANIFEST_URL = f"https://github.com/{REPO}/releases/download/{TAG}/manifest.json"
FORMAT = 1
CONVERTED_TAG = "converted-v1"
CONVERTED_URL = f"https://github.com/{REPO}/releases/download/{CONVERTED_TAG}/manifest.json"
CONVERTED_FORMAT = 2  # as FORMAT, with the `store` its conversions belong to
SIZES = ("1v1", "2v2", "3v3")
PUBLISHED = ("1v1", "2v2")  # the sizes there are replays of, until the list is fetched
CREDIT = (
    "Replays: from Rolv Arild's High-Level Rocket League Replay Dataset "
    "(kaggle.com/datasets/rolvarild/high-level-rocket-league-replay-dataset) and Auro's sets of SSL duels "
    "and doubles, games from ballchasing.com. Thank you, Rolv and Auro!"
)
# What the replays are, as the end of "Downloads ..."; the manifest's own words win once it is fetched.
ABOUT = "ranked games from 2024 or newer in which every player was Supersonic Legend (SSL)"
ABOUT_CONVERTED = f"{ABOUT}, already converted, with no player names in them"
CONVERTED_BYTES = 10 * 2**20  # a converted replay in the store, about (8-10 MB a 5-minute game)
CHUNK_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}\.zip$")
REPLAY_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
STORE_NAME = re.compile(r"^replicar-([0-9.]{1,20}?)(?:-timing-fit-([0-9]{1,4}))?$")  # replays.store_folder's
# Unpacked replays are dated from here back, a second per rank, the same on every run: the game folders'
# "newest first" then means best first.
NEWEST = 1_600_000_000
ATTEMPTS = 6  # tries in a row that bring no byte more, before a chunk is given up (what came is kept)
READ = 1 << 20

Opener = Callable[[urllib.request.Request, float], IO[bytes]]
Say = Callable[[str], None]


class DatasetError(RuntimeError):
    """The replays could not be downloaded; the message says in plain words why, what stays and which button
    to press. `details` is the technical text, for whoever helps."""

    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


class Busy(DatasetError):
    """Another download is running on this PC: its progress is left alone."""


BUSY = (
    "Replays are being downloaded already, here or in another NitroLearn window. Resources, Download replays "
    "shows how far it is: let it finish, or press Stop there first."
)
AGAIN = "What was downloaded stays. Press Download again to carry on."
NOT_SAVED = (
    "The download could not be saved on this PC. What was downloaded stays. Press Download again to carry "
    "on. If it happens again, allow NitroLearn in your antivirus."
)
NO_ARENA = (
    "The arena files are missing on this PC. NitroLearn needs them to convert replays and to teach a bot "
    "with them, converted already or not. On Check this PC, press Get the arena files."
)
DISK_FULL = (
    "The disk is full, so the download stopped. What was downloaded stays: free some space on the disk, then "
    "press Download again to carry on."
)


class NotPublished(DatasetError):
    """The server has no such list of replays."""


NOT_YET = (
    "The replays to download are not there right now. Try again later. Until then, replays you have yourself "
    "can be converted and copied as before."
)
CONVERTED_NOT_YET = (
    "There are no converted replays to download right now. Choose the replays themselves: NitroLearn "
    "converts them on this PC."
)


def folder() -> Path:
    return replays.OUT / "dataset"


def size_folder(size: str) -> Path:
    """Where the downloaded replays of one game size are kept (a replay folder for `[pretrain]`)."""
    return folder() / size


def progress_file() -> Path:
    return folder() / "downloading.json"


_mine = threading.local()  # whether this thread holds the download already
STOP_SECONDS = 10.0  # how long a window waits for another one's download to end


def _stop_file() -> Path:
    return folder() / "stop.request"


def _end_when_asked(over: threading.Event) -> None:
    while not over.wait(0.3):
        if _stop_file().is_file():
            note_state("stopped")
            os._exit(1)


def ask_to_stop() -> bool:
    """Asks the download that runs in another window to end, and says whether it did. It ends itself: no
    window ends a process by a number it read somewhere, which may be another program's by now."""
    try:
        _stop_file().touch()
        until = time.monotonic() + STOP_SECONDS
        while busy() and time.monotonic() < until:
            time.sleep(0.1)
        return not busy()
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            _stop_file().unlink()


@contextlib.contextmanager
def only_one(wait: Callable[[float], None] = time.sleep, stoppable: bool = False) -> Iterator[None]:
    """Held for a whole download and the converting after it: one at a time on this PC, whatever window
    started it. The system lets go of it when the process ends, however it ends. `stoppable`, for a process
    of its own: another window may end it (`ask_to_stop`)."""
    if getattr(_mine, "held", False):
        yield
        return
    for left in range(9, -1, -1):
        hold = replays._one_pass(folder() / "downloading.lock", BUSY)
        try:
            hold.__enter__()
            break
        except replays.ReplayError:
            if not left:
                raise Busy(BUSY) from None
            wait(0.3)  # a window that only looks (`busy`) holds it for a moment
        except OSError as err:
            raise DatasetError(DISK_FULL if _disk_is_full(err) else NOT_SAVED, _details(err)) from None
    over = threading.Event()
    if stoppable:
        with contextlib.suppress(OSError):
            _stop_file().unlink()  # one that came too late for the download before
        threading.Thread(target=_end_when_asked, args=(over,), daemon=True).start()
    _mine.held = True
    try:
        yield
    finally:
        over.set()
        _mine.held = False
        hold.__exit__(None, None, None)


def busy() -> bool:
    """Whether a download, or the converting after it, is running, in this window or another."""
    lock = folder() / "downloading.lock"
    if not lock.is_file():
        return False
    try:
        with replays._one_pass(lock):
            return False
    except replays.ReplayError:
        return True
    except OSError:
        return False


def progress() -> dict[str, Any] | None:
    """The newest download as it was last written down."""
    try:
        view = json.loads(progress_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return view if isinstance(view, dict) else None


def unfinished(view: dict[str, Any] | None) -> bool:
    """Whether a download that is not running any more has something left to do."""
    if view is None:
        return False
    cut = view.get("state") in ("starting", "downloading", "stopped", "failed", "disk_full")
    return cut or (view.get("state") == "downloaded" and bool(view.get("convert")))


@dataclass(frozen=True)
class Chunk:
    name: str
    size: str  # "1v1"
    bytes: int  # the zip
    unpacked: int  # its replays
    sha256: str
    replays: tuple[tuple[str, float], ...]  # (id, skill score; 0 = it has none), best first


@dataclass(frozen=True)
class Manifest:
    credit: str
    chunks: tuple[Chunk, ...]
    about: str = ABOUT
    store: str = ""  # the store folder its conversions belong to, by name; empty: they are .replay files

    def of_size(self, size: str) -> list[Chunk]:
        return [c for c in self.chunks if c.size == size]

    def available(self) -> dict[str, dict[str, int]]:
        """Per game size: replays and gigabytes (of zips) published."""
        out: dict[str, dict[str, int]] = {}
        for c in self.chunks:
            row = out.setdefault(c.size, {"replays": 0, "bytes": 0, "chunks": 0})
            row["replays"] += len(c.replays)
            row["bytes"] += c.bytes
            row["chunks"] += 1
        return out

    def made_with(self) -> str:
        return _converter(self.store)


def _converter(store: str) -> str:
    """A store folder's name in words."""
    found = STORE_NAME.match(store)
    if found is None:
        return store
    return f"replicar {found[1]} " + (f"and timing fit {found[2]}" if found[2] else "without the timing fit")


def read_manifest(data: bytes, converted: bool = False) -> Manifest:
    """The manifest (of the conversions with `converted`), every field checked (its names become file names
    here)."""
    wanted = CONVERTED_FORMAT if converted else FORMAT
    try:
        raw = json.loads(data.decode("utf-8"))
        if not isinstance(raw["format"], int):
            raise ValueError("no format number")
        if raw["format"] != wanted:
            kinds = {FORMAT: "the replays themselves", CONVERTED_FORMAT: "the converted replays"}
            raise DatasetError(
                f"This list (format {raw['format']}) is of {kinds[raw['format']]}, not of {kinds[wanted]}."
                if raw["format"] in kinds
                else f"This NitroLearn does not know the new list of replays (format {raw['format']}). "
                "Update NitroLearn, then try again."
            )
        store = str(raw["store"]) if converted else ""
        if converted and not STORE_NAME.match(store):
            raise ValueError(f"bad store name {store[:60]!r}")
        chunks = []
        for c in raw["chunks"]:
            name, size, sha = str(c["name"]), str(c["size"]), str(c["sha256"]).lower()
            ids = tuple((str(i), float(s)) for i, s in c["replays"])
            if not CHUNK_NAME.match(name) or size not in SIZES or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"bad chunk entry {name!r}")
            if not ids or not all(REPLAY_ID.match(i) for i, _ in ids):
                raise ValueError(f"bad replay id in {name}")
            chunks.append(Chunk(name, size, int(c["bytes"]), int(c["unpacked"]), sha, ids))
        about = str(raw.get("about", ABOUT_CONVERTED if converted else ABOUT))[:300]
        return Manifest(str(raw.get("credit", CREDIT)), tuple(chunks), about, store)
    except DatasetError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as err:
        raise DatasetError(
            "The list of replays did not arrive whole, so nothing new was downloaded. Try again in a few "
            "minutes.",
            f"{type(err).__name__}: {err}",
        ) from None


def _kept_file(converted: bool) -> Path:
    return folder() / ("converted-manifest.json" if converted else "manifest.json")


def kept_manifest(converted: bool = False) -> Manifest | None:
    """The published list (of the conversions with `converted`) as last fetched; None when there is none that
    can be read."""
    kept = _kept_file(converted)
    try:
        return _read_kept(kept, kept.stat().st_mtime_ns, converted)
    except (OSError, DatasetError):
        return None


@functools.lru_cache(maxsize=2)
def _read_kept(kept: Path, _changed: int, converted: bool) -> Manifest:
    """Read once until it changes: the dashboard asks every second or two while it downloads."""
    return read_manifest(kept.read_bytes(), converted)


def offered() -> list[str]:
    """The game sizes that can be downloaded, as far as this PC knows."""
    kept = kept_manifest()
    return sorted(kept.available() if kept else ()) or list(PUBLISHED)


def _request(url: str, start: int = 0) -> urllib.request.Request:
    headers = {"User-Agent": "NitroLearn-get-replays"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.Request(url, headers=headers)


def _open(request: urllib.request.Request, seconds: float) -> IO[bytes]:
    answer: IO[bytes] = urllib.request.urlopen(request, timeout=seconds)
    return answer


NETWORK_HINT = (
    "Check that this PC is on the internet. If other pages open, an antivirus or a company network may be "
    "holding the download back: allow NitroLearn in the antivirus."
)


def fetch_manifest(
    url: str = MANIFEST_URL, opener: Opener = _open, say: Say = print, converted: bool = False
) -> Manifest:
    """The published list, kept in replays/dataset/manifest.json (converted-manifest.json for the
    conversions'); the kept copy when offline."""
    kept = _kept_file(converted)
    try:
        with opener(_request(url), 60) as answer:
            data = answer.read()
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        if kept.is_file():
            say(
                f"The list of replays could not be fetched ({_reason(err)}), so the copy downloaded before "
                "is used."
            )
            return read_manifest(kept.read_bytes(), converted)
        missing = isinstance(err, urllib.error.HTTPError) and err.code in (404, 410)
        if missing and (converted or url == MANIFEST_URL):
            raise NotPublished(CONVERTED_NOT_YET if converted else NOT_YET) from None
        raise DatasetError(
            f"The list of replays could not be fetched: {_reason(err)}. {NETWORK_HINT}", _details(err)
        ) from None
    manifest = read_manifest(data, converted)
    partial = kept.with_name(kept.name + ".partial")
    with contextlib.suppress(OSError):  # only kept for the next time: a full disk is no reason to stop here
        kept.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        partial.replace(kept)
    return manifest


def _reason(err: BaseException | None) -> str:
    """Why nothing more came, in plain words."""
    inner = err.reason if isinstance(err, urllib.error.URLError) else err
    if isinstance(err, urllib.error.HTTPError):
        return "GitHub is busy or has a problem right now"
    if isinstance(inner, socket.gaierror):
        return "this PC could not reach GitHub"
    if isinstance(inner, ssl.SSLError):
        return "the safe connection to GitHub was refused"
    if isinstance(inner, TimeoutError):
        return "GitHub did not answer in time"
    return "the connection was lost"


def _details(err: BaseException | None) -> str:
    return f"{type(err).__name__}: {str(err)[:300]}" if err is not None else ""


def _disk_is_full(err: BaseException) -> bool:
    return isinstance(err, OSError) and err.errno == errno.ENOSPC


def download(
    url: str,
    target: Path,
    size: int,
    sha256: str,
    opener: Opener = _open,
    seen: Callable[[int], None] | None = None,
    attempts: int = ATTEMPTS,
    wait: Callable[[float], None] = time.sleep,
) -> None:
    """`url` into `target` (`size` bytes), carrying on from a `.part` file left by an earlier try or a cut
    connection; checked against `sha256` before it is kept, and fetched once more by itself when it arrived
    damaged. `seen` hears the bytes held so far. A whole `target` from a run that stopped after the download
    is only checked."""
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        target.replace(part)
    for _ in range(2):
        _fetch(url, part, size, opener, seen, attempts, wait)
        digest = hashlib.sha256()
        with part.open("rb") as file:
            while block := file.read(READ):
                digest.update(block)
        if digest.hexdigest() == sha256:
            part.replace(target)
            return
        part.unlink()
    raise DatasetError(
        f"A part of the download ({target.name}) arrived damaged twice, so it was thrown away. Everything "
        "downloaded before it stays. Press Download again in a while to carry on.",
        f"its SHA-256 is {digest.hexdigest()}, not {sha256}",
    )


def _fetch(
    url: str,
    part: Path,
    size: int,
    opener: Opener,
    seen: Callable[[int], None] | None,
    attempts: int,
    wait: Callable[[float], None],
) -> None:
    """`url` into `part` until it holds `size` bytes, from what is there already."""
    name = part.name.removesuffix(".part")
    problem: BaseException | None = None
    failures = 0  # in a row without a byte more: a slow, often cut connection still gets there
    while failures < attempts:
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        before = have
        try:
            with opener(_request(url, have), 60) as answer:
                status = getattr(answer, "status", 200)
                if have and status != 206:  # the server sent the whole file again
                    have = before = 0
                with part.open("ab" if have else "wb") as out:
                    while block := answer.read(READ):
                        out.write(block)
                        have += len(block)
                        if seen:
                            seen(have)
            if have >= size:
                break
            problem = OSError(f"the connection ended at {have:,} of {size:,} bytes")
        except urllib.error.HTTPError as err:
            if err.code in (403, 404, 410):
                raise DatasetError(
                    f"A part of the download ({name}) is not on the server right now. {AGAIN}", _details(err)
                ) from None
            problem = err
        except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
            if _disk_is_full(err):
                raise DatasetError(DISK_FULL, _details(err)) from None
            problem = err
        have = part.stat().st_size if part.is_file() else 0
        failures = 0 if have > before else failures + 1
        if failures < attempts:
            wait(min(60.0, 2.0 * 2**failures))
    have = part.stat().st_size if part.is_file() else 0
    if have != size:
        raise DatasetError(
            f"The download stopped: {_reason(problem)}. {NETWORK_HINT} {AGAIN}",
            f"{name}: {_details(problem)}",
        )


def unpack(
    zip_path: Path,
    chunk: Chunk,
    into: Path,
    newest: float,
    suffix: str = ".replay",
    wrote: Callable[[], None] = lambda: None,
) -> int:
    """The chunk's listed replays from `zip_path` into `into` (nothing else in it is read), the best one
    dated `newest` and each next one a second older. Returns how many were written; `wrote` hears of each. A
    replay that is there already stays; a conversion (`suffix`) that is there keeps its date too, as it may
    be this PC's own. Each file is on the disk before it gets its name, so a power cut leaves none half
    written."""
    wanted = {f"{i}{suffix}": rank for rank, (i, _) in enumerate(chunk.replays)}
    into.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            rank = wanted.get(info.filename)
            if rank is None or info.is_dir():
                continue
            target = into / info.filename
            if not target.is_file():
                partial = target.with_name(target.name + ".partial")
                try:
                    with archive.open(info) as source, partial.open("wb") as out:
                        shutil.copyfileobj(source, out, READ)
                        out.flush()
                        os.fsync(out.fileno())
                    partial.replace(target)
                except BaseException:
                    with contextlib.suppress(OSError):
                        partial.unlink()
                    raise
                written += 1
                wrote()
            elif suffix != ".replay":
                continue
            stamp = newest - rank
            os.utime(target, (stamp, stamp))
    return written


def note_order(into: Path, manifest: Manifest, size: str) -> None:
    """Writes down in the store's folder `into` which games are published, best first: a copy takes those that
    are there in this order (`replays.to_copy`), also the ones this PC had converted before. Written before
    the first of them comes, so a stop in between loses none."""
    listed = into / replays.DOWNLOADED
    before = listed.read_text(encoding="utf-8").split() if listed.is_file() else []
    order = [i for chunk in manifest.of_size(size) for i, _ in chunk.replays]
    there = set(order)
    order += [i for i in before if i not in there]  # games the list does not have any more
    if order == before:
        return
    partial = listed.with_name(listed.name + ".partial")
    partial.write_text("".join(f"{i}\n" for i in order), encoding="utf-8")
    partial.replace(listed)


def already_here(size: str, store: Path | None = None) -> set[str]:
    """The replays of `size` on this PC, by id: conversions in `store`, or without one those downloaded before
    or converted into either store (whatever size that was)."""
    places = [(store / size, replays.STORED)] if store else [(size_folder(size), ".replay")]
    if store is None:
        for fitted in (True, False):
            places += [(f, replays.STORED) for f in replays.store_folder(fitted).glob("*v*")]
    found: set[str] = set()
    for place, suffix in places:
        if place.is_dir():
            found |= {n.removesuffix(suffix) for n in os.listdir(place) if n.endswith(suffix)}
    return found


def store_for(manifest: Manifest) -> Path:
    """The store of this NitroLearn its conversions belong in; refused when it converts with another version,
    as it would never read them."""
    for fitted in (True, False):
        if (store := replays.store_folder(fitted)).name == manifest.store:
            return store
    raise DatasetError(
        "Your NitroLearn converts replays in another way than these were converted, so your bots could not "
        "use them. Choose the replays themselves: NitroLearn converts them on this PC. (These: "
        f"{manifest.made_with()}. Yours: {_converter(replays.store_folder(True).name)}.)"
    )


def lacking(view: dict[str, Any] | None, size: str, converted: bool, asked: int) -> float | None:
    """How many replays a download that stopped still lacks when it is asked for again (inf: every one that is
    not here); None when `view` is not that download."""
    if view is None or not unfinished(view):
        return None
    if (view.get("size"), view.get("converted"), view.get("asked")) != (size, converted, asked):
        return None
    return max(0, asked - int(view.get("replays_new", 0))) if asked else math.inf


def plan(manifest: Manifest, size: str, wanted: float, have: set[str]) -> list[Chunk]:
    """The chunks to fetch for `wanted` replays of `size` not in `have` (inf: all), best first."""
    chosen: list[Chunk] = []
    new = 0
    for chunk in manifest.of_size(size):
        if new >= wanted:
            break
        missing = sum(i not in have for i, _ in chunk.replays)
        if missing:
            chosen.append(chunk)
            new += missing
    return chosen


def space_needed(chunk: Chunk, missing: int, convert: bool, converted: bool = False) -> int:
    """Disk a chunk needs for its `missing` replays: its zip, the replays, and (converting) their conversions;
    the store's margin too when it gets anything."""
    unpacked = chunk.unpacked * missing // len(chunk.replays)
    extra = missing * CONVERTED_BYTES if convert else 0
    margin = replays.STORE_MIN_FREE if convert or converted else 0
    return chunk.bytes + unpacked + extra + margin


def estimate(
    manifest: Manifest, size: str, wanted: float, convert: bool = True, each: int = CONVERTED_BYTES
) -> dict[str, Any]:
    """What `get_replays` would bring for `wanted` replays of `size` (inf: all): the new replays in the chunks
    it takes, the bytes to download, the bytes they take once ready (`each`: a conversion's), and the free
    bytes that needs."""
    store = store_for(manifest) if manifest.store else None
    have = already_here(size, store)
    chunks = plan(manifest, size, wanted, have)
    convert = convert and store is None
    stays = sum(c.unpacked + (len(c.replays) * each if convert else 0) for c in chunks)
    margin = replays.STORE_MIN_FREE if convert or store else 0
    return {
        "replays": sum(i not in have for c in chunks for i, _ in c.replays),
        "parts": len(chunks),
        "bytes": sum(c.bytes for c in chunks),
        "stays": stays,
        "needs": stays + max((c.bytes for c in chunks), default=0) + margin,
    }


def free_space(folder: Path) -> int:
    """The free bytes of the disk `folder` is on, or will be."""
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def places(size: str, converted: bool = False) -> list[Path]:
    """The folders on this PC a bot copies the downloaded games of `size` from: the replays themselves, then
    the store where converted ones were downloaded into it."""
    found = [] if converted or not any(size_folder(size).glob("*.replay")) else [size_folder(size)]
    for fitted in (True, False):
        store = replays.store_folder(fitted) / size
        if replays.downloaded_in(store):
            found.append(store)
    return found


def how_to_use(size: str, converted: bool = False) -> str:
    """Where the games asked for are, and how a bot learns from them; empty when there are none."""
    there = places(size, converted)
    if not there:
        return ""
    return (
        f"The {size} games are in {' and '.join(map(str, there))}. To teach a bot with them, open "
        "NitroLearn, press New bot, choose Learn from my replays first, and add "
        + ("that folder as its replay folder." if len(there) == 1 else "those folders as its replay folders.")
    )


@dataclass
class Fetching:
    """A download so far, for the dashboard."""

    size: str
    into: Path  # the folder the replays go to
    converted: bool = False
    convert: bool = False  # converting follows
    asked: int = 0  # new replays wanted (0 = all)
    chunks: int = 0
    chunk: int = 0  # the one being fetched, from 1
    bytes_total: int = 0
    bytes_done: int = 0  # of the chunks fetched now
    replays_new: int = 0
    began: float = field(default_factory=time.time)

    def view(self, state: str, note: str = "") -> dict[str, Any]:
        seconds = max(time.time() - self.began, 1.0)
        rate = self.bytes_done / seconds
        left = (self.bytes_total - self.bytes_done) / rate if rate > 0 else None
        return {
            "state": state,
            "size": self.size,
            "converted": self.converted,
            "convert": self.convert,
            "asked": self.asked,
            "chunks": self.chunks,
            "chunk": self.chunk,
            "bytes_total": self.bytes_total,
            "bytes_done": self.bytes_done,
            "replays_new": self.replays_new,
            "mb_per_second": round(rate / 2**20, 1),
            "seconds_left": round(left) if left is not None else None,
            "note": note,
            "updated": time.time(),
        }


def _write_progress(view: dict[str, Any]) -> None:
    """The progress for the dashboard, never a reason to stop: where the new file cannot be made or put in
    place (a full disk, a window reading it), the old one is written over, which needs no more room."""
    live, text = progress_file(), json.dumps(view)
    partial = live.with_name(live.name + ".partial")
    try:
        live.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(text, encoding="utf-8")
        partial.replace(live)
    except OSError:
        with contextlib.suppress(OSError), live.open("r+", encoding="utf-8") as file:
            file.write(text)
            file.truncate()
        with contextlib.suppress(OSError):
            partial.unlink()


def note_state(state: str, note: str = "") -> None:
    """How the download ended after `get_replays`: "ready" (converted too), "stopped", or "failed" and why."""
    _write_progress((progress() or {}) | {"state": state, "note": note, "updated": time.time()})


def get_replays(
    size: str,
    count: int,
    url: str = MANIFEST_URL,
    opener: Opener = _open,
    say: Say = print,
    convert: bool = True,
    converted: bool = False,
    carry_on: bool = False,
    free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    wait: Callable[[float], None] = time.sleep,
) -> Fetching:
    """Downloads and unpacks the chunks holding `count` replays of `size` not had yet (0 = every one
    published), best first. Converting is left to the caller (`convert` only sizes the disk check). With
    `converted`, `url` lists conversions: they go straight into the store and nothing is left to convert.
    With `carry_on`, only what the last download still lacked, when it was asked for the same."""
    if size not in SIZES:
        raise DatasetError(f"The game size is one of {', '.join(SIZES)}, not {size!r}")
    status = Fetching(size, size_folder(size), converted, convert and not converted, count)
    with only_one(wait):
        last = progress()
        if carry_on and last and lacking(last, size, converted, count) is not None:
            status.replays_new = int(last["replays_new"])
        _write_progress(status.view("starting"))
        try:
            _bring(status, url, opener, say, free_bytes, wait)
        except DatasetError as err:
            _write_progress(status.view("failed", str(err)))
            raise
        except (OSError, zipfile.BadZipFile) as err:
            note = DISK_FULL if _disk_is_full(err) else NOT_SAVED
            _write_progress(status.view("failed", note))
            raise DatasetError(note, _details(err)) from None
    return status


def _bring(
    status: Fetching,
    url: str,
    opener: Opener,
    say: Say,
    free_bytes: Callable[[Path], int],
    wait: Callable[[float], None],
) -> None:
    size, converted, convert = status.size, status.converted, status.convert
    try:
        manifest = fetch_manifest(url, opener, say, converted)
    except NotPublished:
        raise
    except DatasetError as err:
        raise DatasetError(f"{err} {AGAIN}", err.details) from None
    suffix, store = ".replay", None
    if converted:
        suffix, store = replays.STORED, store_for(manifest)
        status.into = store / size
    into = status.into
    published = manifest.available().get(size)
    if not published:
        there = ", ".join(f"{k} {v['replays']:,}" for k, v in sorted(manifest.available().items()))
        raise DatasetError(f"There are no {size} replays to download (there are: {there or 'none'}).")
    say(f"These are {manifest.about}.")
    say(manifest.credit)
    have = already_here(size, store)
    downloads = folder() / "downloads"
    for chunk in manifest.of_size(size):  # a zip that was unpacked whole just before the end of a run
        if all(i in have for i, _ in chunk.replays):
            with contextlib.suppress(OSError):
                (downloads / chunk.name).unlink()
    wanted = max(0, status.asked - status.replays_new) if status.asked else math.inf
    chunks = plan(manifest, size, wanted, have)
    status.chunks, status.bytes_total = len(chunks), sum(c.bytes for c in chunks)
    if not chunks:
        if converted and into.is_dir():
            note_order(into, manifest, size)
        if status.replays_new:
            say(f"The {status.replays_new:,} new {size} replays asked for are on this PC.")
        else:
            say(f"Every {size} replay asked for is on this PC already (there are {published['replays']:,}).")
        _write_progress(status.view("downloaded" if convert else "done", "Everything is on this PC already."))
        return
    say(
        f"Downloading {len(chunks)} of {published['chunks']} {size} parts "
        f"({status.bytes_total / 2**30:.1f} GB) into {Path(*into.parts[-3:])}."
    )
    base = url.rsplit("/", 1)[0]
    ranks: dict[str, int] = {}
    seen_before = 0
    for c in manifest.of_size(size):
        ranks[c.name], seen_before = seen_before, seen_before + len(c.replays)
    done_before = 0
    told = 0.0

    def tell() -> None:
        nonlocal told
        if time.time() - told >= 2:
            told = time.time()
            _write_progress(status.view("downloading"))

    def wrote() -> None:
        status.replays_new += 1
        tell()

    for number, chunk in enumerate(chunks, 1):
        status.chunk = number
        for place in (downloads, into):
            place.mkdir(parents=True, exist_ok=True)
        zip_path = downloads / chunk.name
        held = sum(p.stat().st_size for p in (zip_path, downloads / f"{chunk.name}.part") if p.is_file())
        missing = sum(i not in have for i, _ in chunk.replays)
        need = space_needed(chunk, missing, convert, converted) - held
        # The store may be on another disk.
        free = min(free_bytes(downloads), free_bytes(into)) if converted else free_bytes(downloads)
        if free < need:
            keeps = replays.STORE_MIN_FREE // 2**30 if convert or converted else 0
            note = (
                f"The disk is nearly full: it has {free / 2**30:.1f} GB free, and the next part needs "
                f"{need / 2**30:.1f} GB"
                + (f" ({keeps} GB of that stay free for the rest of your PC)" if keeps else "")
                + f". The {status.replays_new:,} new replays downloaded so far stay: free some space on the "
                "disk, then press Download again to carry on."
            )
            say(note)
            _write_progress(status.view("disk_full", note))
            return

        def seen(have: int, before: int = done_before) -> None:
            status.bytes_done = before + have
            tell()

        say(f"Part {number} of {len(chunks)}: {chunk.name} ({chunk.bytes / 2**20:,.0f} MB)")
        download(f"{base}/{chunk.name}", zip_path, chunk.bytes, chunk.sha256, opener, seen, wait=wait)
        if converted:
            note_order(into, manifest, size)
        try:
            unpack(zip_path, chunk, into, float(NEWEST) - ranks[chunk.name], suffix, wrote)
        except zipfile.BadZipFile:
            zip_path.unlink()  # whole and as published, but not a zip: carrying on with it would not help
            raise
        with contextlib.suppress(OSError):  # only now: a stop or a full disk while unpacking loses nothing
            zip_path.unlink()
        done_before += chunk.bytes
        status.bytes_done = done_before
        _write_progress(status.view("downloading"))
    say(f"Downloaded {status.replays_new:,} new {size} replays.")
    _write_progress(status.view("downloaded"))
