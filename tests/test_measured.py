"""Is it getting better? The results file and what it says, the yardsticks kept, what the page gets, going
back, and the whole of `nitro measure` with a real tiny bot."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from nitro import goback, measured
from nitro.cli import main
from nitro.dashboard import measure
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import NEEDS_MESHES, ROOT, make_bot
from test_dashboard_watch import playing_bot


def played(steps: int, against: int | str, won: int, lost: int, at: float = 0.0) -> dict[str, Any]:
    own = isinstance(against, int)
    line = measured.match(
        steps,
        won,
        lost,
        won + lost,
        f"its save at {against}" if own else str(against),
        against_steps=against if own else None,
        script="" if own else str(against),
        kickoffs=True,
    )
    return {**line, "at": at or float(steps)}


def said(*lines: dict[str, Any]) -> dict[str, Any]:
    return measured.verdict(measured.strength(list(lines)))


def test_the_answer_is_yes_no_or_cannot_tell() -> None:
    anchor = played(1000, "chaser", 50, 50)
    assert said(anchor)["better"] is None and "first time" in said(anchor)["headline"]
    better = said(anchor, played(2000, 1000, 140, 60), played(2000, "chaser", 140, 60))
    assert better["better"] is True and "than at 1k steps" in better["text"]
    worse = said(anchor, played(2000, 1000, 60, 140), played(2000, "chaser", 60, 140))
    assert worse["better"] is False and "go back" in worse["text"]
    even = said(anchor, played(2000, 1000, 52, 48), played(2000, "chaser", 49, 51))
    assert even["better"] is None and "could be" not in even["headline"] and "luck" in even["text"]


def test_no_change_lately_still_says_what_it_has_passed() -> None:
    lines = [
        played(1000, "chaser", 20, 80),
        played(9000, "chaser", 60, 40),
        played(9000, 1000, 85, 15),
        played(9500, "chaser", 61, 39),
        played(9500, 9000, 50, 50),
        played(9500, 1000, 84, 16),
    ]
    points = measured.strength(lines)
    assert [point["steps"] for point in points] == [1000, 9000, 9500]
    assert points[0]["rating"] < points[1]["rating"] and points[-1].get("passed") is None
    assert all(point["low"] < point["rating"] < point["high"] for point in points)
    answer = measured.verdict(points)
    # The save of a moment ago is always too close to call: the answer goes by the one from long before.
    assert answer["better"] is True and answer["text"].startswith("It is clearly stronger than at 1k steps")
    assert answer["text"].endswith("Since 9k steps there is no clear change yet.")


def test_results_are_read_with_the_report_cards_and_damaged_lines_left_out(tmp_path: Path) -> None:
    measured.append(tmp_path, played(2000, 1000, 5, 5))
    with (tmp_path / measured.FILE).open("a", encoding="utf-8") as file:
        file.write('{"steps": "x"}\nnot json\n{"kind": "eval"}\n')
    card = {"opponent": "chaser", "points": 100, "won": 30, "lost": 20, "draws": 50, "share": 0.6}
    cards = [{"when": "2026-01-02 03:04", "agent_steps": 1000, "lines": [card, {"opponent": "goalie"}]}]
    (tmp_path / "gauntlet.json").write_text(json.dumps(cards), encoding="utf-8")
    lines = measured.read(tmp_path)
    assert sorted((line["kind"], line["steps"]) for line in lines) == [("eval", 2000), ("gauntlet", 1000)]
    assert measured.saves(lines) == [1000, 2000]
    assert measured.wilson(0, 0) == (None, None, None) and measured.read(tmp_path / "none") == []
    share, low, high = measured.wilson(60, 40)
    assert share == 0.6 and low == pytest.approx(0.502, abs=0.001) and high == pytest.approx(0.691, abs=0.001)


def test_a_yardstick_leaves_where_it_is_missed_least() -> None:
    from nitro.measuring import least_missed

    kept = list(range(1, 9))
    for steps in range(9, 60):
        kept.append(steps)
        kept.remove(least_missed(kept))
    assert kept[0] == 1 and kept[-2:] == [58, 59] and len(kept) == 8
    gaps = [b - a for a, b in itertools.pairwise(kept)]
    assert gaps == sorted(gaps, reverse=True) and gaps[-1] == 1, "close lately, further apart long ago"


def test_going_back_cuts_the_results_of_later_saves(tmp_path: Path) -> None:
    text = "".join(json.dumps(played(steps, 100, 1, 1)) + "\n" for steps in (1000, 2000, 3000))
    left = goback._cut_text(measured.FILE, text, 2000)
    assert left is not None and [json.loads(line)["steps"] for line in left.splitlines()] == [1000, 2000]
    assert measured.FILE in goback._CUT


def test_the_page_gets_the_answer_and_the_drills_beside_the_check_before(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "shown", saves=3)
    api = Api(ROOT, tmp_path / "runs")
    assert api.measured("shown") == {"measured": False, "drills": [], "matches": []}
    header = "when,agent_steps,task,metric,value,unit,bar,above_bar,games,seed\n"
    rows = [
        "x,1000,save,save_rate,0.40,,0.8,False,9,1",
        "x,2000,save,save_rate,0.60,,0.8,False,9,1",
        "x,1000,shot,goal_rate,0.50,,0.45,True,9,1",
        "x,2000,shot,goal_rate,0.4496,,0.45,False,9,1",
        "x,2000,ball_touch,time_to_touch,2.0,s,3.0,True,9,1",
    ]
    (folder.root / "skills.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    measured.append(folder.root, played(2000, 1000, 80, 20), played(2000, "chaser", 1, 1))
    seen = api.measured("shown")
    assert seen["measured"] and seen["steps"] == 2000 and seen["behind"] == 1000
    drills = {drill["task"]: drill for drill in seen["drills"]}
    assert (drills["save"]["was"], drills["save"]["now"], drills["save"]["better"]) == ("40%", "60%", True)
    assert drills["shot"]["now"] == "45.0%" or drills["shot"]["now"] == "44.96%", "not 45% under a 45% bar"
    assert drills["shot"]["better"] is False and "was" not in drills["ball_touch"]
    assert drills["ball_touch"]["lower"] and drills["ball_touch"]["has"]
    # A match played one at a time stays readable, and out of the strength chart.
    alone = {**played(3000, 1000, 70, 30), "kickoffs": False}
    measured.append(folder.root, alone)
    seen = api.measured("shown")
    assert seen["steps"] == 2000 and [one["steps"] for one in seen["matches"]] == [3000]
    tools = api.bot_tools("shown")
    assert tools["played"] == seen["matches"] and set(tools["saves_at"]) == {"1000", "2000", "3000"}
    plan = api.tool_command("shown", "measure", {})
    assert plan["command"].endswith("measure shown") or "measure shown" in plan["command"]


@NEEDS_MESHES
def test_measuring_a_real_bot_and_playing_a_save_that_is_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    from nitro.measuring import FOLDER, yardsticks
    from test_watch import save

    folder = playing_bot(tmp_path, 500, 1000)
    command = ["measure", "my-bot", "--runs", str(tmp_path / "runs"), "--points", "4", "--situations", "2"]
    assert main(command) == 0
    out = capsys.readouterr().out
    assert "a match against its save at 500 steps" in out and "Measured my-bot at 1k steps." in out
    assert (measured.last_took(folder.root) or 0) > 0
    assert yardsticks(folder) == [1000] and (folder.root / "skills.csv").is_file()
    size = (folder.root / FOLDER / "000000001000.pt").stat().st_size
    assert size < (folder.checkpoints / "000000001000" / "state.pt").stat().st_size

    save(folder, 2000)
    for steps in (500, 1000):  # as a long training loses its old saves
        shutil.rmtree(folder.checkpoints / f"{steps:012d}")
    assert main(command) == 0
    out = capsys.readouterr().out
    assert "a match against its save at 1k steps" in out and "left out" not in out, "from its yardstick"
    assert measured.saves(measured.read(folder.root)) == [1000, 2000]
    assert measure.view(RunFolder(folder.root))["steps"] == 2000
    before = [line for line in measured.read(folder.root) if line["steps"] == 2000]
    seeds = {card["seed"] for card in json.loads((folder.root / "gauntlet.json").read_text(encoding="utf-8"))}
    assert main(command) == 0, "measured again without training: other games, so more is known"
    again = [line for line in measured.read(folder.root) if line["steps"] == 2000]
    after = {card["seed"] for card in json.loads((folder.root / "gauntlet.json").read_text(encoding="utf-8"))}
    assert len(again) == 2 * len(before) and len(after) == len(seeds) + 1
    assert main(["measure", "nobody", "--runs", str(tmp_path / "runs")]) == 1


def test_which_save_the_answer_goes_by() -> None:
    def points(*passed: tuple[int, float]) -> list[dict[str, Any]]:
        return [{"steps": steps, "passed": sure} for steps, sure in passed] + [{"steps": 10_000}]

    # Much stronger than at the start, but the last fifth of the training or more changed nothing: not "yes".
    stands = measured.verdict(points((100, 1.0), (7000, 0.6), (9900, 0.5)))
    assert stands["better"] is None and stands["text"].startswith("Since 7k steps there is no clear change")
    assert "clearly stronger than at 100 steps" in stands["text"]
    # Worse than a moment ago is said first, whatever came before.
    fell = measured.verdict(points((100, 1.0), (9900, 0.01)))
    assert fell["better"] is False and "weaker than at 9.9k steps" in fell["text"]
    assert "still clearly stronger than at 100 steps" in fell["text"]
