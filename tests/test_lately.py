"""The report at the top of a bot's Overview (nitro.dashboard.lately), the notes of when it trained
(nitro.timeline), and what the Saves list does with one save."""

from __future__ import annotations

import csv
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import ending, goback, measured, timeline
from nitro.dashboard import charts, lately
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from nitro.settings_history import FILE as HISTORY
from test_dashboard import ROOT, make_bot
from test_dashboard_home import opened

STEP = 100_000  # agent steps a round: far more than all games beginning anew shows in (TINY's few games)


def rounds(folder: RunFolder, count: int, **columns: Any) -> None:
    """`count` rounds of training; each of `columns` is a function of the round's number, or a number."""
    rnd = random.Random(4)
    names = ["touches_per_minute", "shots_per_minute", "in_air_share", "paid_abs_goal", "paid_abs_air"]
    names += [name for name in columns if name not in names]
    base = {"touches_per_minute": 5.0, "shots_per_minute": 1.0, "in_air_share": 0.3}
    base |= {"paid_abs_goal": 0.8, "paid_abs_air": 0.2}
    with folder.metrics.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(["agent_steps", "iteration", "steps_per_second", *names])
        for k in range(1, count + 1):
            row = []
            for name in names:
                value = columns.get(name, base.get(name))
                value = value(k) if callable(value) else value
                row.append(f"{value * (1 + rnd.gauss(0, 0.1)):.6g}")
            out.writerow([k * STEP, k, 1000, *row])


def test_only_what_really_differs_is_named(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    rounds(folder, 400)
    found = lately.report(folder, "look", timeline.Point(time.time() - 9000, 200 * STEP))
    assert found["span"] == "look" and found["play"] == [] and found["pay"] == []
    assert found["headline"] == "No clear change in how it plays."
    assert found["steps"] == 200 * STEP and found["trained"] == pytest.approx(200 * 100, rel=0.01)

    rounds(
        folder,
        400,
        touches_per_minute=lambda k: 5 if k <= 200 else 9,
        shots_per_minute=lambda k: 1 if k <= 200 else 0.4,
        in_air_share=lambda k: 0.3 if k <= 200 else 0.5,
        paid_abs_air=lambda k: 0.2 if k <= 200 else 1.6,
    )
    found = lately.report(folder, "look", timeline.Point(time.time() - 9000, 200 * STEP))
    assert found["headline"] == "More ball touches and time in the air; fewer shots."
    shown = {x["name"]: x for x in found["play"]}
    assert shown["ball touches"]["was"] == pytest.approx(5, rel=0.05)
    assert shown["ball touches"]["now"] == pytest.approx(9, rel=0.05) and shown["ball touches"]["up"]
    assert shown["time in the air"]["now"] == pytest.approx(50, rel=0.05), "as its chart shows it"
    assert [(x["name"], x["up"]) for x in found["pay"]] == [("Air", True), ("Goal", False)]


def test_a_count_that_only_wanders_is_seldom_called_a_change() -> None:
    rnd = random.Random(8)

    def wandering(count: int) -> list[float | None]:
        x, out = 0.0, []
        for _ in range(count):
            x = 0.6 * x + rnd.gauss(0, 0.8)
            out.append(max(0.0, 5 * (1 + 0.5 * x)))
        return out

    named = sum(lately.differs(wandering(60), wandering(60), "/min") is not None for _ in range(500))
    assert named <= 5
    assert lately.differs([1.0] * 60, [1.05] * 60, "/min") is None, "sure, but too little to matter"
    assert lately.differs([0.0] * 60, [0.3] * 60, "/min") == (0.0, 0.3)
    assert lately.differs([None] * 60, [0.3] * 60, "/min") is None


def test_a_short_training_and_none_at_all_say_so(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    assert lately.report(folder, "", None) == {"none": True}
    rounds(folder, 20)
    assert lately.report(folder, "", None) == {"none": True}
    rounds(folder, 400)
    then = timeline.Point(time.time() - 9000, 390 * STEP)
    assert lately.report(folder, "look", then)["headline"] == "Too little training to tell."
    then = timeline.Point(time.time() - 9000, 400 * STEP)
    assert lately.report(folder, "look", then)["headline"] == "It has not trained since."
    assert lately.report(folder, "", then)["span"] == "start", "the first moment that says something"


def test_the_jump_after_every_start_is_left_out_of_the_charts_of_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All games begin anew together at a start or save: nobody has the ball, then everybody at once."""
    folder = make_bot(tmp_path / "runs", "one")
    begun, after = charts.begun_anew(folder)
    assert begun == [] and after > 0
    monkeypatch.setattr(charts, "WAVE", charts.WAVE * 4 * STEP / after)  # four rounds of these few games
    rounds(folder, 400, touches_per_minute=lambda k: 60 if 100 < k <= 104 else 5)
    for at, k in ((3.0, 50), (2.0, 100)):  # an earlier save made later: it went back
        line = {"at": at, "what": "save", "steps": k * STEP}
        with (folder.root / timeline.FILE).open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
    assert charts.begun_anew(folder)[0] == [50 * STEP, 100 * STEP]
    shown = charts.view(folder, 0, ["touches_per_minute", "steps_per_second"])["series"]
    assert max(y for _, y in shown["touches_per_minute"]) < 10
    assert charts.settled([1.0, 2.0], [0], 5.0) == [True, True], "all there is, is shown"


def test_goals_come_first_and_are_shown_also_when_they_stayed(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    rounds(folder, 400, touches_per_minute=lambda k: 5 if k <= 200 else 9)
    head, *rows = folder.metrics.read_text(encoding="utf-8").splitlines()
    text = "\n".join([f"{head},raw_goal,fired_goal", *(f"{row},0.001,0.001" for row in rows)])
    folder.metrics.write_text(text + "\n", encoding="utf-8")
    found = lately.report(folder, "look", timeline.Point(time.time() - 9000, 200 * STEP))
    assert [(x["name"], x["sure"]) for x in found["play"]] == [("ball touches", True), ("goals", False)]
    assert found["headline"] == "More ball touches.", "it hardly finds the ball yet: that is the news"
    assert len(found["chart"]["points"]) > 100

    rounds(folder, 400, touches_per_minute=lambda k: 15 if k <= 200 else 25)
    head, *rows = folder.metrics.read_text(encoding="utf-8").splitlines()
    text = "\n".join([f"{head},raw_goal,fired_goal", *(f"{row},0.001,0.001" for row in rows)])
    folder.metrics.write_text(text + "\n", encoding="utf-8")
    found = lately.report(folder, "look", timeline.Point(time.time() - 9000, 200 * STEP))
    assert [(x["name"], x["sure"]) for x in found["play"]] == [("goals", False), ("ball touches", True)]
    assert found["chart"]["id"] == "fired_goal"

    then = timeline.Point(time.time() - 3600, 395 * STEP)
    found = lately.report(folder, "", then)
    assert found["span"] == "start" and found["seen"]["at"] == then.at
    assert found["seen"]["trained"] == pytest.approx(500, rel=0.01), "said, but too little to report from"


def test_a_trick_by_accident_is_no_news_until_it_finds_the_ball(tmp_path: Path) -> None:
    for name, touches, news in (("new", 6, []), ("old", 30, ["flip resets"])):
        folder = make_bot(tmp_path / "runs", name)
        rounds(
            folder,
            400,
            touches_per_minute=lambda k, t=touches: t,
            flip_resets_per_minute=lambda k: 0.02 if k <= 200 else 0.3,
        )
        found = lately.report(folder, "look", timeline.Point(time.time() - 9000, 200 * STEP))
        assert [x["name"] for x in found["play"]] == news


def test_a_match_against_its_save_from_before_comes_first(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    rounds(folder, 400, touches_per_minute=lambda k: 15)
    then = timeline.Point(time.time() - 9000, 200 * STEP)
    measured.append(folder.root, measured.match(400 * STEP, 300, 200, 500, "x", against_steps=100 * STEP))
    found = lately.report(folder, "look", then)
    assert found["headline"] == "It got better."
    assert found["measured"][0]["text"].startswith(
        "60% of the goals (56% to 64% allowing for luck) against its save at"
    )
    measured.append(folder.root, measured.match(400 * STEP, 260, 240, 500, "x", against_steps=100 * STEP))
    assert lately.report(folder, "look", then)["measured"][0]["better"] is None
    measured.append(folder.root, measured.match(150 * STEP, 10, 240, 500, "x", against_steps=100 * STEP))
    assert len(lately.report(folder, "look", then)["measured"]) == 1, "an older save's match is not news"


def test_when_it_trained_is_noted_and_gives_where_it_was(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    for steps in (1000, 2000):
        folder.save_checkpoint({"agent_steps": steps}, steps, 5, 0)
    ending.clear(folder.root)
    ending.note(folder.root, "problem", "why")
    assert [(e["what"], e.get("steps")) for e in timeline.read(folder.root)] == [
        ("save", 1000),
        ("save", 2000),
        ("start", None),
        ("end", None),
    ]
    with (folder.root / timeline.FILE).open("a", encoding="utf-8") as file:
        file.write("{cut")
    assert len(timeline.read(folder.root)) == 4, "a damaged line costs only itself"

    known = [timeline.Point(100, 1000), timeline.Point(200, 3000), timeline.Point(300, 2000)]
    assert timeline.steps_at(known, 50) is None
    assert timeline.steps_at(known, 150) == 2000
    assert timeline.steps_at(known, 250) == 3000, "it went back to a save after that"
    assert timeline.steps_at(known, 900) == 2000


def test_yesterday_is_found_for_a_bot_without_notes(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "old", saves=0)
    rounds(folder, 400, touches_per_minute=lambda k: 5 if k <= 200 else 9)
    now = time.time()
    for hours, k in ((48, 100), (24, 200), (0, 400)):
        save = folder.checkpoints / f"{k * STEP:012d}"
        save.mkdir(parents=True)
        (save / "state.pt").write_bytes(b"x")
        os.utime(save / "state.pt", (now - hours * 3600 - 1, now - hours * 3600 - 1))
    found = lately.report(folder, "", None, now)
    assert found["span"] == "day" and abs(found["from"] - 200 * STEP) < STEP
    assert found["headline"] == "More ball touches." and found["against"] == 200 * STEP
    assert found["saves"] == 1


def test_a_look_after_a_pause_begins_a_new_report(tmp_path: Path) -> None:
    (tmp_path / "runs" / "one").mkdir(parents=True)
    looks = lately.Looks(tmp_path / "runs" / ".dashboard" / lately.FILE)
    assert looks.before("one", 10) is None
    looks.look("one", 1000, 10_000)
    looks.look("one", 1500, 10_900)
    assert looks.before("one", 1500) is None, "still the first look"
    looks.look("one", 9000, 50_000)
    assert looks.before("one", 9000) == timeline.Point(10_900, 1500)
    looks.look("one", 9500, 50_300)
    assert looks.before("one", 9500) == timeline.Point(10_900, 1500), "the same look goes on"
    assert looks.before("one", 1200) is None, "it went back since, or is another bot of that name"


def test_going_back_moves_the_moment_to_the_save_it_went_back_to(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    rounds(folder, 300)
    looked = timeline.Point(1000.0, 250 * STEP)
    line = {"id": "a", "at": 2000.0, "to": 100 * STEP, "from": 280 * STEP, "pool": 0}
    (folder.root / goback.HISTORY).write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert lately.moments(folder, 300 * STEP, looked, 9000.0)[0].steps == 100 * STEP
    with (folder.root / goback.HISTORY).open("a", encoding="utf-8") as file:
        file.write(json.dumps({"put_back": "a", "at": 2500.0, "pool": 0}) + "\n")
    assert lately.moments(folder, 300 * STEP, looked, 9000.0)[0].steps == 250 * STEP


def test_the_best_plays_since_then_are_named_firsts_first(tmp_path: Path) -> None:
    plays = [
        {"name": "Goal", "new": False, "steps": 900, "time": 1},
        {"name": "Old one", "new": True, "steps": 100, "time": 1},
        {"name": "Flip reset", "new": True, "steps": 900, "time": 1},
    ]
    (tmp_path / "best_plays.json").write_text(json.dumps({"plays": plays}), encoding="utf-8")
    assert lately.best_plays(tmp_path, 500) == [], "no recording to show them from"
    (tmp_path / "best_plays.nlrec").write_bytes(b"x")
    found = [(p["n"], p["name"], p["new"]) for p in lately.best_plays(tmp_path, 500)]
    assert found == [(2, "Flip reset", True), (0, "Goal", False)]
    (tmp_path / "best_plays.json").write_text("{cut", encoding="utf-8")
    assert lately.best_plays(tmp_path, 500) == []


def test_what_was_measured_comes_first(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    rounds(folder, 400, touches_per_minute=lambda k: 5 if k <= 200 else 9)
    anchor = {"anchor": 0, "won": 1, "lost": 1}
    ratings = [
        {"agent_steps": k * STEP, "rating": r, "low": r - 20, "high": r + 20, "matches": [anchor]}
        for k, r in ((100, 100), (350, 190))
    ]
    data = {"anchors": [{"agent_steps": 0, "rating": 0}], "ratings": ratings}
    (folder.root / "strength.json").write_text(json.dumps(data), encoding="utf-8")
    then = timeline.Point(time.time() - 9000, 200 * STEP)
    found = lately.report(folder, "look", then)
    assert (found["headline"], found["look"]) == ("It got better.", "good")
    assert found["measured"] == [{"text": "Strength 190, it was 100", "better": True}]
    ratings[1] |= {"rating": 110, "low": 90, "high": 130}
    (folder.root / "strength.json").write_text(json.dumps(data), encoding="utf-8")
    found = lately.report(folder, "look", then)
    assert found["measured"][0]["better"] is None and found["headline"] == "More ball touches."


def test_a_save_is_kept_with_your_words_and_let_go_again(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder, api = make_bot(runs, "one", saves=3), Api(ROOT, runs)
    first, *_ = [int(p.name) for p in folder.complete_checkpoints()]
    assert api.keep_save("one", first, "  before\nflicks ") == {"kept": True}
    folder.save_checkpoint({"agent_steps": 9000}, 9000, 1, 0)
    left = {save["steps"]: save["words"] for save in api.bot_saves("one")["saves"]}
    assert left == {9000: None, first: "before flicks"}, "newer saves pushed out the others only"
    assert api.keep_save("one", first, None) == {"kept": False}
    folder.save_checkpoint({"agent_steps": 9900}, 9900, 1, 0)
    assert [save["steps"] for save in api.bot_saves("one")["saves"]] == [9900]
    assert "gone" in api.keep_save("one", first, "")["error"]
    (folder.checkpoints / f"{9900:012d}" / "kept").write_text("kept through pruning\n", encoding="utf-8")
    assert "The training itself keeps" in api.keep_save("one", 9900, None)["error"]


def test_a_save_that_cannot_go_now_does_not_stop_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to delete a file another program reads: a game played by an older save, say."""
    folder = make_bot(tmp_path / "runs", "one", saves=2)
    unlink = os.unlink

    def held(path: Any, *args: Any, **kwargs: Any) -> None:
        if "state.pt" in str(path):
            raise PermissionError(13, "in use")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", held)
    folder.save_checkpoint({"agent_steps": 9000}, 9000, 1, 0)
    assert len(folder.complete_checkpoints()) == 3
    monkeypatch.undo()
    folder.save_checkpoint({"agent_steps": 9500}, 9500, 1, 0)
    assert len(folder.complete_checkpoints()) == 1, "gone with a later one"


def test_the_page_shows_the_report_and_sets_up_its_test(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer", saves=2)
    rounds(folder, 400, touches_per_minute=lambda k: 5 if k <= 200 else 9)
    saves = folder.complete_checkpoints()
    for save, k in zip(saves, (200, 400), strict=True):
        save.rename(save.with_name(f"{k * STEP:012d}"))
    line: dict[str, Any] = {"steps": 250 * STEP, "at": time.time() - 3600}
    line["changes"] = [{"key": "rewards.goal", "kind": "weight", "from": 10, "to": 40}]
    (folder.root / HISTORY).write_text(json.dumps(line) + "\n", encoding="utf-8")
    looked = {"racer": {"at": time.time() - 7200, "steps": 210 * STEP, "from": None}}
    (runs / ".dashboard").mkdir()
    (runs / ".dashboard" / lately.FILE).write_text(json.dumps(looked), encoding="utf-8")
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            open_bot(tab, "racer")
            tab.wait_for_selector("[data-save]", timeout=4000)  # at once, not with the next refresh
            tab.wait_for_selector(".lately h2 >> text=More ball touches.")
            words = tab.inner_text(".lately")
            assert "since you last looked, 2 h ago" in words.lower() and re.search(
                r"it was (4\.9|5\.\d)/min", words
            )
            assert "You changed: Goal 10 → 40." in words and "1 new save" in words
            assert tab.locator("[data-botstep]").count() == 0 and tab.locator(".board").count() == 1
            tab.click("[data-ltchart=touches_per_minute]")
            tab.wait_for_selector("#lc-canvas")
            tab.keyboard.press("Escape")
            said = "a line\\n---- one ---\\n Speed 1\\nWARNING: x\\n---- two ---\\n Speed 2"
            events = tab.evaluate(f"consoleEvents('{said}')")
            assert events == "a line\nWARNING: x\n\n---- two ---\n Speed 2", "only the newest report"
            tab.select_option("#lt-span", "change")
            tab.wait_for_selector(".lately[data-span=change]")
            tab.click("#lt-test")
            tab.wait_for_selector("#opt-save")
            assert tab.locator("#opt-save option:checked").text_content().startswith("Its oldest save")
            tab.click("#tool-foot [data-close]")

            tab.click(f"[data-save='{200 * STEP}'] [data-act=save-keep]")
            tab.fill("#sv-words", "the good one")
            tab.press("#sv-words", "Enter")
            tab.wait_for_selector(".sv-words >> text=the good one")
            assert folder.kept_words(folder.checkpoints / f"{200 * STEP:012d}") == "the good one"
            tab.click("[data-tab=rewards]")
            tab.evaluate("openSaves()")
            tab.wait_for_selector(".tabs [data-tab=overview][aria-selected=true]")
        finally:
            browser.close()
    assert errors == []


def test_starting_with_a_change_waiting_applies_it_and_starts(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    api = Api(ROOT, runs)
    errors: list[str] = []
    started: list[str] = []

    def start(name: str) -> dict[str, Any]:
        assert not api._pending.get(name)
        started.append(name)
        return {"started": True}

    api.start = start  # type: ignore[method-assign]
    assert api.stage("racer", "ppo.policy_lr", "0.0002")["pending"]
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "racer")
            tab.click("#bh-start")
            tab.click(".modal >> text=Apply and start")
            tab.wait_for_selector(".toast >> text=Starting racer")
        finally:
            browser.close()
    assert errors == [] and started == ["racer"]
