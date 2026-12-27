"""Shows what one reward pays for (`nitro reward-play`, the Rewards tab's "Show me a play" and "What is it
doing for this?"): plays in which the reward pays most, found in real recorded games or in a game of the bot
itself, and in words what the car does while it is paid.

The result is a recording for the match viewer, with `focus`: the reward's name, its best moments (time, car,
pay) and what was found, in words. Nothing is trained and nothing of the bot changes.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nitro import recordings
from nitro.config import NitroConfig
from nitro.runs import RunFolder
from nitro.viewer import recording as layouts

GAME_SECONDS = 330.0  # of each real game looked through
OWN_SECONDS = 120.0
MOMENTS = 5
WINDOW = 1.0  # seconds whose pay a moment adds up
APART = 5.0  # seconds between two moments
LEAD = 2.5  # seconds shown before a moment
SMALL = 0.1  # a moment paying less than this share of the best is not worth showing
_GROUND = 1  # the flag of a car with its wheels down (the viewer's 10_data.js)


@dataclasses.dataclass(frozen=True)
class Moment:
    """`seconds` into the game, `car` is paid `pay` within `WINDOW` around it."""

    seconds: float
    car: int
    pay: float


def moments(pay: np.ndarray, seconds: np.ndarray, count: int = MOMENTS) -> list[Moment]:
    """The `count` moments of `pay` ([steps, cars], the step ending at `seconds`) in which one car is paid
    most, best first, at least `APART` from each other. Each is placed at its biggest single step, so a touch
    or a goal is where the moment is and not at the edge of the window."""
    if not len(pay) or not pay.shape[1]:
        return []
    step = float(np.median(np.diff(seconds))) if len(seconds) > 1 else WINDOW
    wide = max(1, round(WINDOW / max(step, 1e-6)))
    sums = np.vstack([np.zeros((1, pay.shape[1])), np.cumsum(pay, axis=0, dtype=np.float64)])
    ends = np.minimum(np.arange(len(pay)) + wide, len(pay))
    window = sums[ends] - sums[:-1]  # the pay from step i on, for one window
    # A reward paid on every step fills many windows alike: then the one amid the most pay.
    around = min(len(pay), 5 * wide)
    more = np.minimum(np.arange(len(pay)) + around // 2 + 1, len(pay))
    less = np.maximum(np.arange(len(pay)) - around // 2, 0)
    left = window + 1e-3 * (sums[more] - sums[less]) / 5
    found: list[Moment] = []
    while len(found) < count:
        at, car = np.unravel_index(int(np.argmax(left)), left.shape)
        best = float(window[at, car]) if left[at, car] > -np.inf else 0.0
        if best <= 1e-9 or (found and best < SMALL * found[0].pay):
            break
        peak = int(at) + int(np.argmax(pay[at : ends[at], car]))
        found.append(Moment(float(seconds[peak]), int(car), best))
        left[np.abs(seconds - seconds[peak]) < APART] = -np.inf
    return found


def _frames_of(data: dict[str, Any]) -> np.ndarray:
    """A recording's frames as real numbers, [frames, width]."""
    width = layouts.width(int(data["cars"]))
    numbers = layouts.unpack(data["frames"], width).astype(np.float32)
    return numbers / np.asarray(data["scales"], dtype=np.float32)


def _pay_of(data: dict[str, Any], label: str) -> tuple[np.ndarray, np.ndarray]:
    """What the reward `label` paid each car in each step ([steps, cars]), and each step's last frame."""
    rewards = data["rewards"]
    at = rewards["labels"].index(label)
    frames = np.asarray(rewards["frames"], dtype=np.int64)
    pay = layouts.unpack_floats(rewards["pay"]).reshape(
        len(frames), len(rewards["labels"]), int(data["cars"])
    )
    return pay[:, at, :], frames


def _situations(frames: np.ndarray, cars: int) -> dict[str, np.ndarray]:
    """What each car is doing in each of `frames` ([frames, cars], true or false), by the words for it."""
    ball, ball_speed = frames[:, 1:4], np.linalg.norm(frames[:, 4:7], axis=1)
    out: dict[str, list[np.ndarray]] = {}
    for car in range(cars):
        block = frames[:, layouts.HEAD + car * layouts.CAR :][:, : layouts.CAR]
        place, speed = block[:, 1:4], np.linalg.norm(block[:, 4:7], axis=1)
        wheels = (block[:, 17].astype(np.int64) & _GROUND) > 0
        gap = np.linalg.norm(place - ball, axis=1)
        side = np.where(block[:, 0] > 0.5, -1.0, 1.0)  # Blue attacks +y
        for words, true in {
            "in the air": ~wheels,
            "driving on a wall": wheels & (place[:, 2] > 150),
            "on the floor": wheels & (place[:, 2] <= 150),
            "upside down": ~wheels & (block[:, 12] < -0.3),
            "right at the ball": gap < 350,
            "far from the ball": gap > 2500,
            "under a ball that is high up": (ball[:, 2] > 400) & (gap < 1500),
            "standing almost still": speed < 200,
            "at full speed": speed > 2150,
            "in its own half": place[:, 1] * side < 0,
            "near the other goal": place[:, 1] * side > 3000,
            "while the ball lies almost still": ball_speed < 150,
        }.items():
            out.setdefault(words, []).append(true)
    return {words: np.stack(columns, axis=1) for words, columns in out.items()}


def told(data: dict[str, Any], label: str) -> list[str]:
    """What stands out about the times the reward `label` pays, in plain sentences: the situations most of
    its pay comes from, though the cars are in them much less of the time. [] when nothing does."""
    pay, ends = _pay_of(data, label)
    gained = np.clip(pay, 0, None).astype(np.float64)
    whole = gained.sum()
    if whole <= 0:
        return []
    frames = _frames_of(data)[np.minimum(ends, _count(data) - 1)]
    found = []
    for words, true in _situations(frames, int(data["cars"])).items():
        paid, usual = float(gained[true].sum() / whole), float(true.mean())
        if paid >= 0.5 and paid - usual >= 0.2:
            found.append(
                (paid - usual, f"{paid:.0%} of its pay comes {_while(words)} ({usual:.0%} of the time).")
            )
    return [text for _, text in sorted(found, reverse=True)[:3]]


def _while(words: str) -> str:
    return words if words.startswith("while") else f"while the car is {words}"


def _steps_a_second(data: dict[str, Any]) -> float:
    return float(data["decisionsPerSecond"])


def _count(data: dict[str, Any]) -> int:
    width = layouts.width(int(data["cars"]))
    return len(layouts.unpack(data["frames"], width))


def signs(data: dict[str, Any], label: str) -> list[str]:
    """Signs that the cars collect the pay of `label` without playing, in plain sentences; [] without any.
    Read from the game alone: what a sign means is for the person who watches it."""
    pay, ends = _pay_of(data, label)
    gained = np.clip(pay, 0, None).astype(np.float64)
    whole = gained.sum()
    if whole <= 0:
        return []
    frames = _frames_of(data)[np.minimum(ends, _count(data) - 1)]
    rate = _steps_a_second(data)
    cars = int(data["cars"])
    found = []
    still = circling = kept = 0.0
    wide = max(1, round(4 * rate))  # steps in 4 seconds
    for car in range(cars):
        block = frames[:, layouts.HEAD + car * layouts.CAR :][:, : layouts.CAR]
        speed = np.linalg.norm(block[:, 4:7], axis=1)
        still += float(gained[speed < 200, car].sum())
        heading = np.unwrap(np.arctan2(block[:, 8], block[:, 7]))
        level = np.abs(block[:, 9]) < 0.5
        turned = np.zeros(len(frames))
        turned[wide:] = np.abs(heading[wide:] - heading[:-wide])
        round_and_round = (turned > 2 * np.pi) & level & ((block[:, 17].astype(np.int64) & _GROUND) > 0)
        circling += float(gained[round_and_round, car].sum())
        gap = np.linalg.norm(block[:, 1:4] - frames[:, 1:4], axis=1)
        moved = np.zeros(len(frames))
        moved[wide:] = np.linalg.norm(frames[wide:, 1:3] - frames[:-wide, 1:3], axis=1)
        parked = (gap < 500) & (moved < 400)
        parked[:wide] = False
        kept += float(gained[parked, car].sum())
    if still / whole > 0.4:
        found.append(f"{still / whole:.0%} of it is earned standing almost still.")
    if circling / whole > 0.3:
        found.append(f"{circling / whole:.0%} of it is earned driving in circles.")
    if kept / whole > 0.4:
        found.append(
            f"{kept / whole:.0%} of it is earned beside a ball that goes nowhere for 4 seconds or more."
        )
    return found


def focused(data: dict[str, Any], label: str, own: bool) -> dict[str, Any]:
    """`data` with what the viewer shows about the reward `label` (its `focus`)."""
    pay, ends = _pay_of(data, label)
    best = moments(pay, ends / float(data["fps"]))
    paid = float(np.mean(pay > 1e-9)) if len(pay) else 0.0
    focus = {
        "label": label,
        "paid": round(paid, 3),  # the share of the time a car is paid by it
        "lead": LEAD,
        "moments": [{"t": round(m.seconds, 3), "car": m.car, "pay": round(m.pay, 5)} for m in best],
        "words": told(data, label),
        "signs": signs(data, label) if own else [],
        "own": own,
    }
    return {**data, "focus": focus}


def in_real_games(
    config: NitroConfig, games: Sequence[Path], say: Callable[[str], None] = print
) -> tuple[dict[str, Any] | None, int, float]:
    """The game of `games` in which `config`'s one reward pays its best moment, how many
    could be read, and the seconds looked through. None when it never pays."""
    from nitro import replay_score

    best: tuple[float, dict[str, Any], str] | None = None
    read, seconds = 0, 0.0
    for done, game in enumerate(games, 1):
        say(f"  game {done} of {len(games)}")
        try:
            data = replay_score.score(config, game, GAME_SECONDS)
        except (replay_score.ScoreError, OSError):
            continue
        read += 1
        label = data["rewards"]["labels"][0]
        pay, ends = _pay_of(data, label)
        seconds += float(ends[-1]) / float(data["fps"])
        found = moments(pay, ends / float(data["fps"]))
        # One great moment decides; more of them break a tie, and fewer cars are easier to follow.
        if found:
            worth = sum(m.pay for m in found[:3]) / (1 + 0.05 * int(data["cars"]))
            if best is None or worth > best[0]:
                best = (worth, data, label)
    return (focused(best[1], best[2], own=False) if best else None), read, seconds


def in_own_game(
    config: NitroConfig, state: dict[str, Any], label: str, seconds: float = OWN_SECONDS, seed: int = 0
) -> dict[str, Any]:
    """A game the bot plays against itself, paid with `config`'s rewards, with its focus on `label`."""
    from nitro.watch import record

    recording = record(config, state, seconds, seed, 30, rewards=True, moments=True)
    return focused(recording.data(), label, own=True)


def show(
    folder: RunFolder,
    rewards_file: Path,
    label: str = "",
    own: bool = False,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Looks for plays of the reward in `rewards_file` (one reward, for real games; the bot's whole list with
    `label` the one asked about, for its `own` game), writes them for the viewer into the run's folder and
    returns what was found (also kept as JSON beside it)."""
    from nitro import reward_check

    began = time.perf_counter()
    text = reward_check.trial_settings(folder, rewards_file)
    state = folder.load_latest() if own else None
    if own and state is None:
        raise reward_check.CheckError(f"'{folder.root.name}' has no save yet, so it cannot play")
    config = folder.load_settings(state, text=text)
    out: dict[str, Any] = {"own": own, "found": False, "games": 1, "seconds": OWN_SECONDS}
    data: dict[str, Any] | None
    if own:
        assert state is not None
        say(f"'{folder.root.name}' plays {OWN_SECONDS / 60:g} minutes against itself")
        data = in_own_game(config, state, label, seed=time.time_ns() % 1_000_000)
        out["found"] = bool(data["focus"]["moments"])
    else:
        data, out["games"], out["seconds"] = in_real_games(config, recordings.real_games(), say)
        out["found"] = data is not None
    if data is not None:
        name = data["focus"]["label"].replace("_", " ")
        data["title"] = f"What {name} pays"
        data["subtitle"] = (
            f"{folder.root.name} plays against itself." if own else "A real recorded game, not your bot."
        )
        layouts.save(folder.root / recordings.PLAY, data)
        out["focus"] = data["focus"]
    out["took"] = round(time.perf_counter() - began, 1)
    (folder.root / recordings.PLAY_FOUND).write_text(json.dumps(out), encoding="utf-8")
    return out
