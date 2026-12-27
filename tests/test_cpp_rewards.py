"""GigaLearn's C++ rewards read into formulas (`nitro.reward_reader.cpp`): each class pays, on real
games, what it pays when a C++ compiler has built it."""

from __future__ import annotations

import shutil
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from nitro.reward_reader.check import CLOSE, STEPS, Games, check
from nitro.reward_reader.cpp import file_of
from nitro.reward_reader.translate import Project, Turned, translate
from test_python_rewards import games, needs_meshes

CODE = Path(__file__).parent / "fixtures" / "cpp_rewards"
NAMES = [
    "SpeedTowardBallReward",
    "AerialTouchReward",
    "PossessionReward",
    "SpacingReward",
    "FlipTouchReward",
    "DefendReward",
    "GoalSpeedReward",
    "LastTouchAirReward",
    "ClosestToBallReward",
    "ChaseOpponentReward",
]


@cache
def project() -> Project:
    text = (CODE / "MyRewards.h").read_text(encoding="utf-8")
    return Project(files=[file_of("MyRewards.h", text)])


@cache
def built() -> Path:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler here")
    folder = Path(__import__("tempfile").mkdtemp())
    # The header asks for GigaLearn's own; the stand-in answers.
    (folder / "RLGymCPP" / "Rewards").mkdir(parents=True)
    (folder / "RLGymCPP" / "Rewards" / "Reward.h").write_text("#pragma once\n")
    out = folder / "pay"
    subprocess.run(
        [compiler, "-std=c++20", "-O1", "-I", str(folder), str(CODE / "pay.cpp"), "-o", str(out)], check=True
    )
    return out


def recorded(played: Games, arena: int) -> bytes:
    """One arena's games as pay.cpp reads them."""

    def vector(word: str, past: bool) -> np.ndarray:
        return np.stack([value(f"{word}.{axis}", past) for axis in "xyz"], axis=-1)

    def value(word: str, past: bool) -> np.ndarray:
        name, _, axis = word.rpartition(".")
        formula = word if not past else f"prev({name}).{axis}" if name.count(".") else f"prev({word})"
        return played.value(formula)[:, arena]

    def state(past: bool) -> np.ndarray:
        none = np.zeros((STEPS, played.cars))
        goal = none if past else value("goal", False) + value("concede", False)
        toucher = none if past else value("me.last_touch", False)
        last = np.where(toucher.any(axis=1), toucher.argmax(axis=1) + 1, -1)
        ball = [vector("ball.pos", past)[:, 0], vector("ball.vel", past)[:, 0], np.zeros((STEPS, 3))]
        parts = [*ball, goal[:, :1], last[:, None]]
        for car in range(played.cars):
            parts += [vector(f"me.{w}", past)[:, car] for w in ("pos", "vel", "forward")]
            touch = none if past else value("me.touch", False)
            flags = [value("me.team", past), touch]
            flags += [value(f"me.{w}", past) for w in ("on_ground", "flipped", "has_flip")]
            parts.append(np.stack(flags, axis=-1)[:, car])
        return np.concatenate(parts, axis=1)

    fresh = np.concatenate([[1.0], played.ended[:-1, arena]])[:, None]
    head = np.array([played.cars, STEPS], dtype=np.float32)
    rows = np.concatenate([fresh, state(True), state(False)], axis=1).astype(np.float32)
    return head.tobytes() + rows.tobytes()


@cache
def compiled(size: int, skip: int) -> tuple[list[int], np.ndarray]:
    """What the compiled rewards pay: [arena, step, reward, car]."""
    played = games(size, skip)
    arenas = played.busiest()
    out = []
    for arena in arenas:
        run = subprocess.run([str(built())], input=recorded(played, arena), capture_output=True, check=True)
        out.append(np.frombuffer(run.stdout, dtype=np.float32).reshape(STEPS, len(NAMES), played.cars))
    return arenas, np.stack(out)


@needs_meshes
@pytest.mark.parametrize(("size", "skip"), [(1, 8), (2, 4)])
@pytest.mark.parametrize("name", NAMES)
def test_the_formula_pays_what_the_compiled_code_pays(name: str, size: int, skip: int) -> None:
    if name == "ChaseOpponentReward" and size > 1:
        pytest.skip("'the first opponent' is only the nearest one in 1v1")
    files, played = project(), games(size, skip)
    cls = files.find(name)
    assert cls is not None
    made = translate(files, cls, tick_skip=skip)
    assert made.block is not None, made.problem
    arenas, paid = compiled(size, skip)
    theirs = paid[:, :, NAMES.index(name)]
    ours = played.pay([{**made.block, "weight": 1.0}])[:, arenas].transpose(1, 0, 2)
    size_of = np.abs(theirs).max()
    assert size_of > 0, "the games never made it pay: nothing is shown"
    assert np.abs(ours - theirs).max() <= CLOSE * size_of
    found = check(played, files, cls, made)
    assert found.same, found


def turned(body: str, members: str = "") -> Turned:
    code = (
        f"class Mine : public Reward {{\npublic:\n{members}\n"
        "float GetReward(const Player& player, const GameState& state, bool isFinal) override {\n"
        f"{body}\n}}\n}};\n"
    )
    files = Project(files=[file_of("mine.h", code)])
    cls = files.find("Mine")
    assert cls is not None
    return translate(files, cls)


@pytest.mark.parametrize(
    ("body", "why", "line"),
    [
        ("return player.eventState.save;", "GigaLearn's save detection", 5),
        ("float x = 1;\nreturn player.prevAction.jump;", "the last controls", 6),
        ("auto f = [](float a) { return a; };\nreturn f(1);", "a small function", 5),
        ("return (int)(player.boost / 10);", "a value turned into 'int'", 5),
        ("while (true) {}\nreturn 0;", "a 'while' statement", 5),
        ("static int n = 0;\nreturn n;", "a 'static' value", 5),
        ("return state.boostPads[3];", "the boost pads one by one", 5),
        ("return isFinal;", "the last", 5),
        ("return MyOwnThing(player);", "'MyOwnThing' is not in your files", 5),
    ],
)
def test_what_has_no_formula_is_refused_with_its_line(body: str, why: str, line: int) -> None:
    got = turned(body)
    assert got.block is None and why in got.problem and got.line == line, got


def test_the_first_opponent_is_said_to_be_the_nearest() -> None:
    files = project()
    cls = files.find("ChaseOpponentReward")
    assert cls is not None
    assert any("the nearest one (the same car in 1v1)" in note for note in translate(files, cls).close)


def test_whole_numbers_divide_as_cpp_divides() -> None:
    got = turned("return 7 / 2 + 7 / 2.f;")
    assert got.block is not None and got.block["terms"] == [{"value": "1", "weight": 6.5}]


def test_members_start_as_cpp_starts_them() -> None:
    got = turned("return a + b.z + c.x;", "float a = 2.5f; Vec b = { 1, 2, 3 }; Vec c;")
    assert got.block is not None and got.block["terms"] == [{"value": "1", "weight": 5.5}]
