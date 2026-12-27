"""Best plays: which moments are found in made-up games, which are picked, the recording made of them, two
saves in one watched game, and a search with a real tiny bot."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from nitro import best_plays as bp
from nitro.cli import main
from nitro.config import default_config
from nitro.viewer import recording as layouts
from test_dashboard_watch import NEEDS_MESHES, playing_bot


def game(seconds: float = 20.0) -> np.ndarray:
    """A 1v1 at rest, both cars on the ground."""
    frames = np.zeros((int(seconds * bp.FPS), layouts.width(2)), dtype=np.float32)
    frames[0, 0] = bp.RESTART
    frames[:, bp.TEAM + layouts.CAR] = 1
    frames[:, [bp.FLAGS, bp.FLAGS + layouts.CAR]] = bp.GROUND
    return frames


def does(frames: np.ndarray, at: float, car: int, mark: int = 0, *, air: bool = False) -> None:
    """At `at` seconds the car touches the ball and `mark` is noted."""
    column = bp.FLAGS + car * layouts.CAR
    frame = int(at * bp.FPS)
    frames[frame, column] = (0 if air else bp.GROUND) | bp.TOUCHED | mark << bp.MARKS_FROM


def scores(frames: np.ndarray, at: float, team: int, speed: float = 2000.0) -> None:
    frame = int(at * bp.FPS)
    frames[frame, 0] = bp.GOALS[team]
    frames[frame - 5 : frame + 1, 5] = speed
    frames[frame:, bp.SCORE_AT + team] += 1
    if frame + 1 < len(frames):
        frames[frame + 1, 0] = bp.RESTART


def test_a_goal_is_named_after_the_hardest_move_before_it() -> None:
    frames = game(40)
    does(frames, 3, 0, bp.RESET, air=True)
    does(frames, 4, 0, bp.AERIAL, air=True)
    scores(frames, 5, 0, 3000)
    does(frames, 14, 1, bp.FLICK)
    scores(frames, 15, 1)
    does(frames, 20, 1)
    scores(frames, 21, 0)  # Orange's own goal: not a play
    does(frames, 30, 0, bp.SAVE)
    plays = bp.find(frames)
    assert [play.kind for play in plays] == ["Flip reset goal", "Flick goal", "Save"]
    reset, flick, save = plays
    assert reset.words() == "Flip reset goal, 108 km/h" and (reset.car, reset.team) == (0, 0)
    assert reset.first == int(1.5 * 60) and reset.last == 300, "from a little before the reset to the goal"
    assert flick.first > 300 and flick.car == 1, "never back over the kick-off before it"
    entries = [(frames[one.first : one.last + 1], [], one) for one in plays]
    assert json.loads(json.dumps(bp.cut(entries)[2]))[2]["name"] == "Save", "it can be written to a file"
    assert not save.goal and save.words() == "Save" and reset.score > flick.score > save.score


def test_touches_in_one_flight_make_an_air_dribble() -> None:
    frames = game()
    frames[300:540, bp.FLAGS] = 0
    for at in (5.5, 6.2, 7.0, 7.8):
        does(frames, at, 0, bp.AERIAL, air=True)
    scores(frames, 8.5, 0)
    [play] = bp.find(frames)
    assert play.kind == "Air dribble goal" and play.touches == 4
    assert play.words().startswith("Air dribble goal, 4 touches in the air, ")


def test_the_list_is_not_one_move_over_and_over() -> None:
    def play(kind: str, score: float) -> bp.Play:
        return bp.Play(kind, 0, 1, 0, 0, score, True)

    many = [play("Double tap goal", 60 - n) for n in range(8)]
    picked = bp.best([*many, play("Flick goal", 40)], 4)
    assert [one.kind for one in picked[:3]] == ["Double tap goal", "Flick goal", "Double tap goal"]


def test_the_plays_become_one_recording_with_the_score_counted_on() -> None:
    frames = game()
    frames[:, bp.SCORE_AT] = 3
    does(frames, 4, 0, bp.FLICK)
    scores(frames, 5, 0)
    [play] = bp.find(frames)
    part = frames[play.first : play.last + 1]
    joined, decisions, shown = bp.cut([(part, [[2, [0.5]]], play), (part, [[2, [0.25]]], play)])
    assert joined[0, 0] == joined[len(part), 0] == bp.RESTART
    assert [joined[at, bp.SCORE_AT] for at in (0, len(part) - 1, len(part), -1)] == [0, 1, 1, 2]
    assert decisions == [[2, [0.5]], [len(part) + 2, [0.25]]]
    assert [(one["from"], one["to"]) for one in shown] == [(0, len(part) - 1), (len(part), 2 * len(part) - 1)]


@NEEDS_MESHES
def test_a_search_and_a_match_between_two_saves(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = playing_bot(tmp_path, 500, 1000)
    runs = ["--runs", str(tmp_path / "runs")]
    assert main(["best-plays", "my-bot", *runs, "--minutes", "1"]) == 0
    said = capsys.readouterr().out
    assert "Looked through 100%" in said and (folder.root / bp.SEEN).is_file()
    found = "The best plays" in said
    assert (folder.root / bp.FILE).is_file() == found

    watch = ["watch", "my-bot", *runs, "--no-open", "--seconds", "3", "--kickoffs", "--rewards", "--moments"]
    assert main([*watch, "--against", "my-bot@500"]) == 0
    data = layouts.load(folder.root / "watch.nlrec")
    assert data["names"] == ["my-bot 1k", "my-bot 500"] and data["short"] == "1v1, against my-bot 500"
    assert "from a kick-off" in data["subtitle"] and all(len(made) == 3 for made in data["decisions"])
    first = layouts.unpack(data["frames"], layouts.width(2))[0]
    assert abs(int(first[1])) < 5 and abs(int(first[2])) < 5, "the ball on the centre spot"
    assert main([*watch, "--against", "nobody"]) == 1
    assert main([*watch, "--against", "my-bot@500", "--vs-bot", "x"]) == 1


def test_a_new_search_adds_to_the_last_day_s_plays(tmp_path: Path) -> None:
    config = default_config(tmp_path)
    frames = game()
    does(frames, 4, 0, bp.FLICK)
    scores(frames, 5, 0)
    [play] = bp.find(frames)
    play.steps, play.time = 500, time.time()
    old = bp.Play(**{**vars(play), "time": time.time() - bp.DAY - 5})
    part = frames[play.first : play.last + 1]
    joined, decisions, shown = bp.cut([(part, [[2, [0.5]]], play), (part, [], old)])
    rate = 120 / config.env.tick_skip
    data = layouts.data(joined, fps=60, pads=[], decisions=decisions, decisions_per_second=rate)
    layouts.save(tmp_path / bp.FILE, {**data, "plays": shown})
    [(kept, made, again)] = bp.earlier(tmp_path, config)
    assert again == play and made == [[2, [0.5]]] and np.allclose(kept[1:], part[1:], atol=0.3)
    (tmp_path / bp.FILE).write_bytes(b"damaged")
    assert bp.earlier(tmp_path, config) == [] == bp.earlier(tmp_path / "none", config)
