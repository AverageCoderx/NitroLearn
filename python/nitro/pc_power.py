"""What can my PC do? (Check this PC): trains a throwaway 1v1 bot of each brain size for a few seconds, just
as + New bot would make it here, and says how many steps a day that is, whether it fits on the graphics card,
which size suits this PC and the one change that would help most.

It runs as a program of its own (`nitro pc-test`, started by the page's button). Each number says how it is
known: "measured" (timed here, now), "calculated" (from what was timed here) or "guess". Nothing is kept but
the answer; the bots' folder gets no bot from it."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from nitro import pc_state

FOLDER = "pc-test"  # in the bots folder's .dashboard
RESULT = "result.json"
PROGRESS = "progress.json"
VERSION = 1  # of the answer's form
PRESET = "1v1_starter"
DAY = 86_400

SECONDS = 45.0  # for all brain sizes together, once PyTorch is loaded
TIMED_SECONDS = 4.0  # a size is timed at least this long ...
TIMED = 2  # ... and at least this many rounds of training
WARM_CARD, WARM_PROCESSOR = 2, 1  # rounds not counted: the first ones also set everything up

# From how many steps a day a brain suits a PC: a judgement, not a measurement. Below MEDIUM a new bot shows
# more with the Small one in its first days.
MEDIUM_FROM = 3e9
LARGE_FROM = 5e9
# Agent steps after which the small 1v1 starters measured here went for the ball (12-27: 2.1 and 2.9 million).
FINDS_BALL = (2_000_000, 4_000_000)

BUSY = 0.25  # other programs use this much of the processor or the card: said, and the first thing to change
CARD_TAKEN = 0.35  # of the card's memory held by other programs

How = Literal["measured", "calculated", "guess"]


@dataclass(frozen=True)
class Brain:
    key: str
    title: str
    layers: tuple[int, ...]  # of the policy and of the value network each, as + New bot offers them


BRAINS = (
    Brain("small", "Small", (256, 256, 256)),
    Brain("medium", "Medium", (512, 512, 512)),
    Brain("large", "Large", (1024, 1024, 1024, 1024)),
    Brain("xl", "Extra large", (1280, 1280, 1280, 1280)),
)


@dataclass
class Row:
    """One brain size on this PC."""

    key: str
    title: str
    parameters: int
    steps_per_second: float | None = None
    how: How = "measured"
    fits: bool = True  # on the graphics card
    card_gb: float | None = None  # what the whole program takes of the card's memory
    waits: float | None = None  # the share of the time the graphics card waits for the games


# ---------- the arithmetic ----------


def calculated(rows: Sequence[Row]) -> None:
    """Fills in the sizes there was no time for: seconds a step grow evenly with the network's size, a line
    through the two biggest sizes timed. With one size timed, in proportion to it: a guess."""
    timed = [r for r in rows if r.steps_per_second and r.how == "measured"]
    if not timed:
        return
    for row in rows:
        if row.steps_per_second is not None or not row.fits:
            continue
        if len(timed) > 1:
            a, b = timed[-2:]
            assert a.steps_per_second and b.steps_per_second
            each = (1 / b.steps_per_second - 1 / a.steps_per_second) / (b.parameters - a.parameters)
            seconds = 1 / b.steps_per_second + max(0.0, each) * (row.parameters - b.parameters)
            row.steps_per_second, row.how = 1 / seconds, "calculated"
        else:
            only = timed[0]
            assert only.steps_per_second
            row.steps_per_second = only.steps_per_second * only.parameters / row.parameters
            row.how = "guess"


def suits(rows: Sequence[Row]) -> tuple[str, str]:
    """The size a new bot should have on this PC, and the bigger one that is worth it for a long run ("" for
    none)."""
    a_day = {r.key: (r.steps_per_second or 0.0) * DAY if r.fits else 0.0 for r in rows}
    best = "medium" if a_day.get("medium", 0.0) >= MEDIUM_FROM else "small"
    return best, "large" if best == "medium" and a_day.get("large", 0.0) >= LARGE_FROM else ""


def change(facts: dict[str, Any], rows: Sequence[Row], best: str) -> dict[str, Any]:
    """The one change that would help most: {"title", "text", "how", "actions"?}. The first that applies."""
    speeds = {r.key: r.steps_per_second for r in rows if r.steps_per_second and r.fits}
    others, card_busy = facts.get("others"), facts.get("card_busy")
    if facts.get("card_unused"):
        return {
            "title": "Let NitroLearn use the graphics card",
            "text": f"This PC has an NVIDIA card ({facts['card']}), but this test ran on the processor. "
            "Check this PC, below, says why. Repair NitroLearn puts in what is missing.",
            "how": "measured",
            "actions": [{"do": "repair", "part": "", "label": "Repair NitroLearn"}],
        }
    if facts.get("on_battery"):
        return {
            "title": "Plug in the charger",
            "text": "This PC runs on its battery now, and laptops slow down a lot to save it. Plug it in and "
            "test again: the two results stand side by side.",
            "how": "measured",
        }
    if facts.get("battery_saver"):
        return {
            "title": "Switch the battery saver off",
            "text": "Windows' battery saver is on and slows this PC down. It is in Windows' settings, under "
            "Power & battery.",
            "how": "measured",
        }
    if others is not None and others >= BUSY:
        return {
            "title": "Close other programs while it trains",
            "text": f"Before the test began, other programs used {others:.0%} of the processor. A bot gets "
            "only what they leave.",
            "how": "measured",
        }
    if card_busy is not None and card_busy >= BUSY:
        return {
            "title": "Close what uses the graphics card",
            "text": f"Before the test began, other programs kept the card busy {card_busy:.0%} of the time. "
            "A game or a video beside the training costs it that much.",
            "how": "measured",
        }
    taken = facts.get("card_taken")
    if taken is not None and taken >= CARD_TAKEN:
        return {
            "title": "Free the graphics card's memory",
            "text": f"Other programs hold {taken:.0%} of the card's memory. Close games and browsers before "
            "a bot trains: a full card gets very slow.",
            "how": "measured",
        }
    small, medium = speeds.get("small"), speeds.get("medium")
    if not facts.get("on_card"):
        if small and medium and best == "small" and small > 1.2 * medium:
            how = next(r.how for r in rows if r.key == "medium")
            return {
                "title": "Pick the Small brain",
                "text": f"It trains {small / medium:.1f} times as many steps a day here as Medium. Beyond "
                "that, only an NVIDIA graphics card makes a big difference.",
                "how": how,
            }
        return {
            "title": "An NVIDIA graphics card",
            "text": "This PC trains on its processor. A PC with an NVIDIA card trains many times faster.",
            "how": "guess",
        }
    waits = next((r.waits for r in rows if r.key == best), None)
    if waits is not None and waits >= 0.5:
        return {
            "title": "Leave the processor to the bot",
            "text": f"The graphics card waits {waits:.0%} of the time for the games, which the processor "
            "plays. Close programs that use the processor; a faster card would change little here.",
            "how": "measured",
        }
    return {
        "title": "More hours",
        "text": "Nothing holds this PC back: it was free and gave what it can. What helps a bot most from "
        "here is time.",
        "how": "measured",
    }


# ---------- the test ----------


class _Bots:
    """New bots as the page would make them, in a folder of the test's own."""

    def __init__(self, project: Path, folder: Path) -> None:
        from nitro.dashboard.api import Api

        self._api = Api(project, folder)
        self._folder = folder
        self._project = project

    def make(self, brain: Brain) -> Any:
        from nitro.dashboard import edits
        from nitro.runs import RunFolder

        _, text, changes, errors, _ = self._api._bot_changes(PRESET, _layers(brain))
        if errors:
            raise ValueError("; ".join(errors.values()))
        folder = RunFolder(self._folder / f"{brain.key}-{time.monotonic_ns()}")
        folder.checkpoints.mkdir(parents=True)
        info = {"settings_dir": str(self._project / "configs" / "presets")}
        folder.info.write_text(json.dumps(info), encoding="utf-8")
        folder.settings.write_text(edits.written(text, changes), encoding="utf-8")
        return folder


def _layers(brain: Brain) -> dict[str, Any]:
    return {"model.policy": list(brain.layers), "model.value": list(brain.layers)}


def _count(brain: Brain) -> int:
    """About how many numbers its two networks hold: 160 inputs, 90 actions to choose from (within 1% of the
    starters' count)."""
    inside = sum(a * b for a, b in zip((160, *brain.layers), brain.layers, strict=False))
    return 2 * inside + 90 * brain.layers[-1]


def _timed(folder: Any, left: float) -> tuple[float, float | None]:
    """Trains the bot in `folder` for a few rounds: its steps a second and, on a card, the share of the time
    the card waited for the games. `left`: the seconds there are for it."""
    from nitro import tracking
    from nitro.trainer import release_memory
    from nitro.training import TrainingRun

    began = time.monotonic()
    config = folder.load_settings(None)
    training = TrainingRun(config, folder, None, advise=False)
    device = training.trainer.device
    try:
        warm = WARM_CARD if device.type == "cuda" else WARM_PROCESSOR
        speeds: list[float] = []
        waits: list[float] = []
        timed, seconds = 0.0, 0.0
        for number in range(1000):
            if speeds and time.monotonic() - began + seconds > left:
                break  # another round would take longer than there is time
            steps, tick = training.agent_steps, time.perf_counter()
            row = training.iteration()
            seconds = time.perf_counter() - tick
            if number < warm and time.monotonic() - began + seconds < left:
                continue
            speeds.append((training.agent_steps - steps) / seconds)
            waits.append(float(row.get("env_wait_seconds") or 0.0) / seconds)
            timed += seconds
            if timed >= TIMED_SECONDS and len(speeds) >= TIMED:
                break
        return statistics.median(speeds), statistics.median(waits) if device.type == "cuda" else None
    finally:
        with contextlib.suppress(Exception):
            training._finish(tracking.Tracker(), quietly=True)
        del training
        release_memory(device)


Say = Callable[[str, float], None]  # what it does now, and how much of the test is done (0 to 1)


def measure(
    project: Path, folder: Path, say: Say, clock: Callable[[], float] = time.monotonic
) -> dict[str, Any]:
    """The whole test. `folder`: for its throwaway bots, emptied by the caller."""
    say("Looking at what this PC is doing now", 0.0)
    power, others = pc_state.power(), pc_state.processor_busy()
    cards = pc_state.cards()
    say("Loading the learning engine", 0.05)
    import torch

    on_card = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if on_card else ""
    before = pc_state.card(name, cards)
    bots = _Bots(project, folder)
    rows = [Row(b.key, b.title, _count(b)) for b in BRAINS]
    began = clock()
    for at, (brain, row) in enumerate(zip(BRAINS, rows, strict=True)):
        left = SECONDS - (clock() - began)
        if at and not _time_for(rows, at, left):
            break
        say(f"Training a bot with the {brain.title} brain", 0.15 + 0.8 * min(1.0, 1 - left / SECONDS))
        try:
            row.steps_per_second, row.waits = _timed(bots.make(brain), left)
        except Exception as err:
            if not on_card or not _is_oom(f"{type(err).__name__}: {err}"):
                raise
            row.fits = False
            for larger in rows[at + 1 :]:
                larger.fits = False
            break
        if on_card and (now := pc_state.card(name)).used is not None:
            row.card_gb = _peak(torch, before, now)
    calculated(rows)
    best, bigger = suits(rows)
    taken = before.used / before.total if before.used is not None and before.total else None
    facts = {
        "card": before.name or name,
        "card_total_gb": round(before.total / 2**30, 1) if before.total else None,
        "on_card": on_card,
        "card_unused": bool(cards) and not on_card,
        "threads": threads(),
        "laptop": power.laptop,
        "on_battery": power.on_battery,
        "battery_saver": power.saver,
        "others": others,
        "card_busy": before.busy,
        "card_taken": taken,
    }
    speed = next((r.steps_per_second for r in rows if r.key == best), None)
    return {
        "version": VERSION,
        "at": time.time(),
        "facts": facts,
        "rows": [dataclasses.asdict(r) for r in rows],
        "best": best,
        "bigger": bigger,
        "finds_ball": [max(1, round(steps / speed / 60)) for steps in FINDS_BALL] if speed else None,
        "change": change(facts, rows, best),
    }


def threads() -> int:
    """The processor threads this program may use."""
    allowed = getattr(os, "sched_getaffinity", None)
    return len(allowed(0)) if allowed else os.cpu_count() or 1


def _is_oom(text: str) -> bool:
    lowered = text.lower()
    return "out of memory" in lowered or "cublas_status_alloc_failed" in lowered


def _time_for(rows: Sequence[Row], at: int, left: float) -> bool:
    """Whether size number `at` can still be timed in the `left` seconds: its rounds are as long as the sizes
    timed so far say, and none is started that would take the test far over its time."""
    trial = [dataclasses.replace(r) for r in rows]
    calculated(trial)
    speed = trial[at].steps_per_second
    if not speed or not rows[at].fits:
        return False
    rounds = WARM_PROCESSOR + TIMED
    return rounds * ROUND_STEPS / speed + 2.0 < left


ROUND_STEPS = 50_000  # the starter's ppo.steps_per_iteration


def _peak(torch: Any, before: pc_state.Card, now: pc_state.Card) -> float | None:
    """What the whole program takes of the card, in GB: what is in use now beyond what was before it, or what
    PyTorch held at most if that is more."""
    beyond = (now.used or 0.0) - (before.used or 0.0)
    held = float(torch.cuda.max_memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    return round(max(beyond, held) / 2**30, 1)


# ---------- the command and its files ----------


def folder_of(runs: Path) -> Path:
    return runs / ".dashboard" / FOLDER


def _write(file: Path, data: dict[str, Any]) -> None:
    partial = file.with_name(f"{file.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(data), encoding="utf-8")
    os.replace(partial, file)


def _read(file: Path) -> dict[str, Any]:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def result(runs: Path) -> dict[str, Any] | None:
    """The newest answer, None when there is none (or an older version wrote it)."""
    found = _read(folder_of(runs) / RESULT)
    return found if found.get("version") == VERSION and found.get("rows") else None


def progress(runs: Path) -> dict[str, Any]:
    return _read(folder_of(runs) / PROGRESS)


def test(project: Path, runs: Path) -> int:
    folder = folder_of(runs)
    folder.mkdir(parents=True, exist_ok=True)
    bots = folder / "bots"
    shutil.rmtree(bots, ignore_errors=True)  # of a test that was cut short
    bots.mkdir(parents=True, exist_ok=True)
    before = result(runs)

    def say(what: str, share: float) -> None:
        print(what, flush=True)
        with contextlib.suppress(OSError):
            _write(folder / PROGRESS, {"doing": what, "share": round(share, 2)})

    try:
        found = measure(project, bots, say)
        from nitro import update

        found["disturbed"] = bool(update.trainers(runs))  # a bot began to train beside it: too low
        if before is not None:
            speeds = {r["key"]: r["steps_per_second"] for r in before["rows"]}
            battery = before["facts"].get("on_battery")
            found["before"] = {"at": before["at"], "speeds": speeds, "on_battery": battery}
        _write(folder / RESULT, found)
    finally:
        shutil.rmtree(bots, ignore_errors=True)
        with contextlib.suppress(OSError):
            (folder / PROGRESS).unlink(missing_ok=True)
    return 0
