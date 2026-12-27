"""Teach a bot with replays (Resources): which replays there are, what is in them (`nitro.replay_look`),
and from there to a new bot that copies them first. Loads no PyTorch; nothing is converted or started here."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import replay_look, replays
from nitro.dashboard import machine
from nitro.dashboard.safe import safe as _safe
from nitro.dashboard.safe import told

SIZES = ("1v1", "2v2", "3v3")
NESTED_MOST = 200  # folders inside the chosen ones that are named; a deeper tree is no replay folder
SECONDS_EACH = 5.0  # one replay on one processor thread, with the timing fit (measured: 4.6 s, 1v1)


ROUND = 100  # replays converted and learned from at a time
# Seconds one processor core takes to learn once from a 1v1 replay with the starter's networks (measured: 0.7
# on four idle cores, 14 replays, 4 passes, 10 s; 8.5 while they had much other work). A graphics card
# does it in a small part of the time converting takes.
PASS_SECONDS = 1.5
BUILD_MINUTES = 3.0  # the converter, once on a PC (measured: 2 min 21 s on four cores)


def passes_for(count: int) -> int:
    """How often a copy goes through its replays: a few teach little in one pass, many need no second look
    (and each round is learned with the one before it, so twice as often). Fewer on the processor alone."""
    if count > ROUND:
        return 2
    return 10 if machine.graphics_card() is not False else 4


class Looking:
    """One look through some folders, on a thread of its own."""

    def __init__(self, folders: list[Path]) -> None:
        self.folders = folders
        self.done = self.total = 0
        self.began = time.monotonic()
        self.state = "looking"
        self.error = ""
        self.looks: list[replay_look.Look] = []
        self.nested: list[dict[str, Any]] = []
        self.ready_made: dict[str, int] = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="look-through", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.nested = nested(self.folders)
            files = replays.newest_replays(self.folders)
            self.total = len(files)
            if not files:  # converted games alone, as a download brings them: their folder says their size
                for folder in self.folders:
                    if games := len(_converted_in(folder)):
                        self.ready_made[folder.name] = self.ready_made.get(folder.name, 0) + games

            def tell(done: int) -> None:
                self.done = done

            self.looks = replay_look.look_through(files, replay_look.seen(), tell, self.stop)
            self.state = "stopped" if self.stop.is_set() else "done"
        except Exception as err:  # shown on the page; the window goes on
            self.error, self.state = told(err, "looking through replays"), "failed"


def nested(folders: list[Path]) -> list[dict[str, Any]]:
    """The folders inside `folders` that hold replays, which a copy does not look into by itself."""
    found: list[dict[str, Any]] = []
    chosen = {os.path.normcase(folder) for folder in folders}
    for folder in folders:
        for here, _, names in os.walk(folder):
            count = sum(name.lower().endswith(".replay") for name in names)
            if count and os.path.normcase(here) not in chosen:
                found.append({"folder": here, "name": os.path.relpath(here, folder), "replays": count})
                if len(found) >= NESTED_MOST:
                    return found
    return found


def pace() -> tuple[float, bool]:
    """Replays a copy makes ready in a minute here, and whether that was measured (by the last converting
    pass, which has every thread; a copy takes half of them)."""
    half = max((os.cpu_count() or 2) // 2, 1)
    with suppress(OSError, ValueError, KeyError, TypeError):
        last = json.loads(replays.converting_file().read_text(encoding="utf-8"))
        if last["done"] >= 20 and last["per_minute"] > 0:
            return float(last["per_minute"]) * half / (os.cpu_count() or 2), True
    return half * 60 / SECONDS_EACH, False


class ReplayPage:
    """Mixed into `Api`: every public method is callable from the page."""

    _looking: Looking | None = None

    if TYPE_CHECKING:

        def create_bot(self, name: str, preset: str, values: dict[str, Any]) -> dict[str, Any]: ...

    @_safe
    def replays_own(self) -> dict[str, Any]:
        """The game's own replay folders that are here, and the downloaded games' (Resources, Download
        replays), each with how many replays it holds."""
        from nitro import replay_dataset

        def counted(folders: list[Path]) -> list[dict[str, Any]]:
            return [
                {"folder": str(folder), "replays": sum(1 for _ in folder.glob("*.replay"))}
                for folder in folders
                if folder.is_dir()
            ]

        return {
            "folders": counted(replays.game_folders(replays.documents())),
            "downloaded": counted([replay_dataset.size_folder(size) for size in replay_dataset.SIZES]),
        }

    @_safe
    def replays_look(self, folders: list[str]) -> dict[str, Any]:
        """Starts looking through `folders`; a look still going is stopped (what it saw is kept)."""
        paths = [Path(folder) for folder in folders]
        gone = [path.name for path in paths if not path.is_dir()]
        if gone:
            return {"error": f"Not there any more: {', '.join(gone)}. Take it off the list, or add it again"}
        if self._looking is not None:
            self._looking.stop.set()
        self._looking = Looking(paths)
        now: dict[str, Any] = self.replays_looking()
        return now

    @_safe
    def replays_stop(self) -> dict[str, Any]:
        if self._looking is not None:
            self._looking.stop.set()
        return {}

    @_safe
    def replays_looking(self) -> dict[str, Any]:
        """How the look goes, and once it is over what is in the folders: `replay_look.summary`, with for each
        game size how many are converted already ("ready")."""
        look = self._looking
        if look is None:
            return {"state": "none"}
        seconds = time.monotonic() - look.began
        left = seconds / look.done * (look.total - look.done) if look.done else None
        out: dict[str, Any] = {
            "state": look.state,
            "folders": [str(folder) for folder in look.folders],
            "done": look.done,
            "total": look.total,
            "seconds_left": round(left) if left is not None and seconds > 2 else None,
        }
        if look.state == "failed":
            return out | {"why": look.error}
        if look.state != "done":
            return out
        out |= replay_look.summary(look.looks)
        if made := {size: n for size, n in look.ready_made.items() if size in SIZES}:
            count = sum(made.values())
            hours = dict.fromkeys(made, 0)
            return out | {
                **{"found": count, "good": count, "sizes": made, "ready": made, "hours": hours, "nested": []}
            }
        again = replay_look.copies(look.looks)
        kept: dict[str, set[str]] = {}
        ready: dict[str, int] = {}
        for one in look.looks:
            if one.why or one.file in again:
                continue
            size = f"{one.size}v{one.size}"
            names = kept.setdefault(size, _converted_in(replays.store_folder(True) / size))
            ready[size] = ready.get(size, 0) + (one.file.stem in names)
        return out | {"ready": ready, "nested": look.nested}

    @_safe
    def teach_plan(self, size: str, count: int) -> dict[str, Any]:
        """How a new bot would learn from `count` of the replays looked through: how often it goes through
        them ("passes") and about how long the copy takes ("minutes"; "guess" when this PC's own pace is not
        known)."""
        seen = self.replays_looking()
        there = max(int(seen.get("sizes", {}).get(size, 0)), 1)
        fresh = (there - int(seen.get("ready", {}).get(size, 0))) * count / there
        per_minute, measured = pace()
        passes = passes_for(count)
        minutes = fresh / per_minute
        if not machine.graphics_card():  # learned on the processor: that takes most of the time
            again = 2 if count > ROUND else 1  # each round is learned with the one before it
            cores = max(os.cpu_count() or 2, 1)
            minutes += count * passes * again * PASS_SECONDS * int(size[0]) / cores / 60
        building = bool(fresh) and not replays.converter_built()
        return {
            "passes": passes,
            "minutes": round(minutes + BUILD_MINUTES * building, 1),
            "building": building,
            "guess": bool(fresh) and not measured,
            "slow": machine.graphics_card() is False,
        }

    @_safe
    def teach_new_bot(
        self, name: str, size: str, folders: list[str], limit: int, brain: list[int] | None = None
    ) -> dict[str, Any]:
        """A new bot of the game size `size` ("1v1") that copies `limit` replays of `folders` at its first
        start. It is made, not started. `brain`: its networks' layers, else the starter's."""
        if size not in SIZES:
            raise ValueError("Pick 1v1, 2v2 or 3v3")
        values = {
            "pretrain.enabled": True,
            "pretrain.replays": folders,
            "pretrain.limit": max(int(limit), 1),
            "pretrain.batch_replays": ROUND,  # rounds: any number of replays fits in memory
            "pretrain.passes": passes_for(int(limit)),
        }
        if brain:
            values |= {"model.policy": brain, "model.value": brain}
        out = self.create_bot(name, f"{size}_starter", values)
        if errors := out.get("errors"):
            return {"error": "; ".join(errors.values())}
        return out


def _converted_in(folder: Path) -> set[str]:
    """The converted games straight in `folder`, by their id."""
    with suppress(OSError):
        names = os.listdir(folder)
        return {name.removesuffix(replays.STORED) for name in names if name.endswith(replays.STORED)}
    return set()
