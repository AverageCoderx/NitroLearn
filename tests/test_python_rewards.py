"""Python rewards read into formulas (`nitro.reward_reader`): each class pays, on real games, what the
class itself pays when Python runs it; what has no formula is refused with its line; nothing is ever run."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest

import python_rewards as real
from nitro.reward_reader.check import CLOSE, Games, check
from nitro.reward_reader.project import file_of
from nitro.reward_reader.translate import Project, Turned, title_of, translate

ROOT = Path(__file__).parents[1]
CODE = Path(__file__).parent / "fixtures" / "python_rewards"
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
needs_meshes = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason="no collision meshes")
FIRST = [c.name for c in Project(CODE / "first").rewards()]
SECOND = [c.name for c in Project(CODE / "second").rewards()]


@cache
def games(size: int, skip: int) -> Games:
    return Games(size, skip, meshes=MESHES)


@cache
def names(kind: str) -> dict[str, type]:
    return real.load(CODE / kind / "rewards.py", kind == "second")


@needs_meshes
@pytest.mark.parametrize(("size", "skip"), [(1, 8), (2, 4)])
@pytest.mark.parametrize(("kind", "name"), [*(("first", n) for n in FIRST), *(("second", n) for n in SECOND)])
def test_the_formula_pays_what_python_pays(kind: str, name: str, size: int, skip: int) -> None:
    files, played = Project(CODE / kind), games(size, skip)
    cls = files.find(name)
    assert cls is not None
    turned = translate(files, cls, tick_skip=skip)
    assert turned.block is not None, turned.problem
    ours = played.pay([{**turned.block, "weight": 1.0}])
    arenas = played.busiest()[:4]
    theirs = real.run(played, names(kind)[name], kind == "second", arenas)
    fine = np.isfinite(theirs)
    size_of = np.abs(theirs[fine]).max()
    assert fine.sum() and size_of > 0, "the games never made it pay: nothing is shown"
    assert np.abs(ours - theirs)[fine].max() <= CLOSE * size_of
    found = check(played, files, cls, turned)
    assert found.same, found


def turned(code: str, name: str = "Mine") -> Turned:
    files = Project(files=[file_of("mine.py", code)])
    cls = files.find(name)
    assert cls is not None
    return translate(files, cls)


def reward(body: str, before: str = "") -> str:
    lines = "\n".join("        " + line for line in body.strip("\n").split("\n"))
    head = f"import numpy as np\n{before}\nclass Mine(RewardFunction):\n"
    return f"{head}    def get_reward(self, player, state, previous_action):\n{lines}\n"


@pytest.mark.parametrize(
    ("body", "why", "line"),
    [
        ("while True:\n    pass\nreturn 1", "a while loop", 5),
        ("x = 1\nreturn previous_action[6]", "the last controls", 6),
        ("return state.blue_score", "the score of the match", 5),
        ("return player.match_shots", "own shot detection", 5),
        ("return np.random.rand()", "chance", 5),
        ("return state.boost_pads[3]", "the boost pads one by one", 5),
        ("return player.car_data.pitch()", "pitch", 5),
        ("return other_module.value", "'other_module' is not in your files", 5),
        ("return player.car_data.position", "a direction or position is used where a number belongs", 5),
        ("return 0", "never pays anything", 5),
        ("raise ValueError", "a 'raise' statement", 5),
    ],
)
def test_what_has_no_formula_is_refused_with_its_line(body: str, why: str, line: int) -> None:
    got = turned(reward(body))
    assert got.block is None and why in got.problem and got.line == line, got


def test_a_car_cannot_change_another_cars_pay() -> None:
    code = """
class Mine:
    def reset(self, agents, initial_state, shared_info):
        pass
    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {agent: 0 for agent in agents}
        for agent in agents:
            for other in agents:
                if other != agent:
                    rewards[other] -= state.cars[agent].on_ground
        return rewards
"""
    assert "another car" in turned(code).problem


def test_code_is_read_and_never_run(tmp_path: Path) -> None:
    mark = tmp_path / "ran"
    code = f"open({str(mark)!r}, 'w').write('x')\n" + reward(f"open({str(mark)!r}, 'w')\nreturn 1")
    (tmp_path / "bad.py").write_text(code)
    files = Project(tmp_path)
    cls = files.find("Mine")
    assert cls is not None and "'open' is not in your files" in translate(files, cls).problem
    assert not mark.exists()


def test_the_words_a_formula_ends_up_with() -> None:
    got = turned(
        reward(
            "goal = ORANGE_GOAL_BACK if player.team_num == BLUE_TEAM else BLUE_GOAL_BACK\n"
            "to = np.array(goal) - state.ball.position\n"
            "if player.ball_touched:\n"
            "    return np.dot(state.ball.linear_velocity, to / np.linalg.norm(to)) / 6000\n"
            "return 0",
            "from rlgym.utils.common_values import *\n",
        )
    )
    assert got.block is not None and got.block["terms"] == [
        {"when": ["me.touch"], "value": "dot(ball.vel, norm(opp_net - ball.pos))", "weight": 0.000166666667}
    ]


def test_a_shared_memory_is_said() -> None:
    code = (
        "class Mine:\n    def reset(self, s):\n        self.last = 0\n"
        "    def get_reward(self, player, state, a):\n        d = player.boost_amount - self.last\n"
        "        self.last = player.boost_amount\n        return d\n"
    )
    got = turned(code)
    assert got.block is not None and "self.last is kept for each car on its own" in got.close[0]


@pytest.mark.parametrize(
    ("pay", "value"),
    [
        ("len([1, 2] + [3])", 3),  # lists join
        ("sum(np.array([1, 2]) + np.array([3, 4]))", 10),  # arrays add
        ("sum(np.array([1, 2]) * 3)", 9),
        ("len([1, 2] * 3)", 6),
        ("sum((1, 2) + (3,))", 6),
        ("np.linalg.norm(np.array([3, 4]))", 5),
        ("np.dot([1, 2, 3, 4], [1, 1, 1, 1])", 10),
        ("sum(x for x in range(5) if x % 2 == 0) if False else 7", 7),
        ("max(3, 1, 2) - min([4, 1])", 2),
        ("(lambda a, b=2: a * b)(4)", 8),
        ("np.clip(9, 0, 1) + abs(-2) + round_up", 4),
    ],
)
def test_plain_python_is_worked_out_as_python_does(pay: str, value: float) -> None:
    got = turned(reward(f"round_up = 1\nreturn {pay}"))
    assert got.block is not None, got.problem
    (term,) = got.block["terms"]
    assert term["value"] == "1" and term.get("weight", 1) == value


def test_titles_are_free_and_plain() -> None:
    assert title_of("FlipResetTouchV2") == "flip_reset_touch_v2"
    assert title_of("FaceBall") == "my_face_ball"
