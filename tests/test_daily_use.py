"""What a person does with bots day by day in the window: a copied folder is no second trainer, a full disk
says so, a tool outlives the window, an edit in the settings file and one here do not mix, an Apply can be
taken back, and the pages that are open longest read each file once."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import subprocess
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import ending, keeper, ladder
from nitro.dashboard import bots, coach, machine, multimodel, tools
from nitro.dashboard.api import Api
from nitro.runs import RunFolder, all_settings
from test_dashboard import ROOT, TINY, make_bot
from test_dashboard_bot import opened
from test_dashboard_ladder import _playing

REWARDS = """
[[rewards]]
name = "goal"
weight = 10.0

[[rewards]]
name = "touch_ball"
weight = 1.0
"""


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[bytes]]:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    yield process
    process.kill()
    process.wait()


# ---------- a copy of a bot's folder ----------
def test_a_copy_of_a_training_bots_folder_does_not_train(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    api = Api(ROOT, tmp_path / "runs")
    info = {"pid": os.getpid(), "started": time.time() - 100, "command": ["resume"], "job": "", "bot": "one"}
    assert bots.claim(folder, info) and keeper._claim(folder)
    copy = RunFolder(folder.root.with_name("one - Copy"))
    shutil.copytree(folder.root, copy.root)
    assert bots.running(folder) is not None and keeper.alive(folder)
    assert bots.running(copy) is None and not keeper.alive(copy)
    listed = {bot["name"]: bot for bot in api.home()["bots"]}
    assert listed["one"]["status"] == "training"
    assert listed["one - Copy"]["status"] == "stopped" and listed["one - Copy"]["ended"] is None
    assert "is not training" in api.stop("one - Copy")["error"]
    (folder.root / bots.RUNNING).unlink()  # the original ends
    assert bots.ended(copy, copy.complete_checkpoints()) is None
    assert bots.claim(folder, info)
    assert bots.claim(copy, {**info, "bot": copy.root.name}), "the copy can be started"
    assert bots.running(copy) is not None and bots.running(folder) is not None
    (copy.root / bots.RUNNING).unlink()
    (copy.root / keeper.KEEPER).unlink()
    assert api.delete_bot("one - Copy")["deleted"] and folder.root.is_dir()


def test_running_json_without_a_bots_name_or_of_a_renamed_bot_reads_as_before(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    info: dict[str, Any] = {"pid": os.getpid(), "started": time.time() - 100}
    marker = folder.root / bots.RUNNING
    marker.write_text(json.dumps(info), encoding="utf-8")
    copy = RunFolder(folder.root.with_name("copy"))
    shutil.copytree(folder.root, copy.root)
    assert bots.running(folder) is not None and bots.running(copy) is not None
    for name in ("gone", "../one", "", 7):  # no such bot beside it, or no name at all
        marker.write_text(json.dumps({**info, "bot": name}), encoding="utf-8")
        assert bots.running(folder) is not None
    marker.write_text(json.dumps({**info, "pid": 2**22 + 1, "bot": "gone"}), encoding="utf-8")
    assert (bots.ended(folder, []) or {})["how"] == "cut_off"


# ---------- a full disk ----------
def test_how_training_ended_is_noted_on_a_full_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The room for it is kept from the start: going over a file that is there takes no space."""
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    ending.clear(folder.root)
    real = Path.open

    def full(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if mode.startswith("w"):
            raise OSError(errno.ENOSPC, "No space left on device", str(self))
        return real(self, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", full)
        ending.note(folder.root, "problem", "the disk is full. Free some space", details="x" * 500)
    said = bots.summary(folder)["ended"]
    assert said["how"] == "problem" and "disk" in said["why"]
    # The next start keeps room again; a trainer killed then leaves it, and reads as cut off.
    ending.clear(folder.root)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    left = {"pid": gone.pid, "started": time.time(), "bot": "one"}
    (folder.root / bots.RUNNING).write_text(json.dumps(left), encoding="utf-8")
    assert bots.summary(folder)["ended"]["how"] == "cut_off"
    ending.note(folder.root, "stopped")
    assert (ending.read(folder.root) or {})["how"] == "stopped"


def test_a_multi_model_bot_that_could_not_be_written_leaves_its_name_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for name in ("a", "b"):
        make_bot(runs, name, saves=1)
    api, form = Api(ROOT, runs), {"models": ["a", "b"]}

    def full(*args: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(multimodel.edits, "save", full)
        assert "full" in api.create_multi_model("both", form)["error"]
    assert not (runs / "both").exists()
    assert api.create_multi_model("both", form)["made"] == "both"


# ---------- a tool that outlives the window ----------
def test_a_tool_still_running_is_known_after_the_window_was_opened_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sleeper: subprocess.Popen[bytes]
) -> None:
    runs = tmp_path / "runs"
    for name in ("one", "two"):
        make_bot(runs, name, saves=2)

    def start(self: Any, bot: str, kind: str, args: list[str], folder: Path) -> Any:
        with (folder / "console.log").open("a", encoding="utf-8") as out:
            out.write("\n$ nitro skills one\nScoring shot\n")
        job = tools.Job(bot, kind, args, folder / "console.log", sleeper)
        self._jobs[(bot, kind)] = job
        return job

    monkeypatch.setattr(tools.Jobs, "start", start)
    assert Api(ROOT, runs).tool_start("one", "skills")["started"]
    shutil.copytree(runs / "one", runs / "one - Copy")
    again = Api(ROOT, runs)
    assert again.bot_tools("two")["heavy"]["bot"] == "one"
    assert again.bot_tools("one")["jobs"]["skills"]["state"] == "running"
    state = again.tool_state("one", "skills")
    assert state["state"] == "running" and state["tail"] == "Scoring shot"
    busy = "one is busy with a skill check, started before this window was opened"
    assert busy in again.rename_bot("one", "three")["error"] and busy in again.delete_bot("one")["error"]
    assert busy in again.tool_start("one", "skills")["error"] and busy in again.start("one")["error"]
    assert "one is busy" in again.tool_start("two", "skills")["error"]
    assert again.delete_bot("one - Copy")["deleted"], "a copy of the folder runs nothing"
    assert again.tool_stop("one", "skills") == {"stopped": True}
    sleeper.wait(timeout=20)
    assert again.tool_state("one", "skills")["state"] == "none"
    assert again.rename_bot("one", "three")["renamed"] == "three"
    assert Api(ROOT, runs).bot_tools("three")["heavy"] is None
    assert not (runs / "three" / tools.LEFT).exists()


# ---------- the settings file and the window ----------
def _edited(tmp_path: Path, api: Api, what: str) -> None:
    """One change to the bot's rewards or starts waits for Apply."""
    state = getattr(api, what)("one")
    entries = [{"from": e["from"], "view": dict(e["view"])} for e in state[what]]
    entries[-1]["view"]["weight"] = 7
    assert getattr(api, f"stage_{what}")("one", entries)["pending"]


@pytest.mark.parametrize("what", ["rewards", "starts"])
def test_a_file_edited_while_changes_wait_is_never_mixed_with_them(tmp_path: Path, what: str) -> None:
    folder = make_bot(tmp_path / "runs", "one", TINY + REWARDS)
    api = Api(ROOT, tmp_path / "runs")
    _edited(tmp_path, api, what)
    key = {"rewards": "reward_changes", "starts": "start_changes"}[what]
    assert "weight 1 -> 7" in api.bot("one")[key][0]
    text = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(text + "\n# a note only\n", encoding="utf-8")
    assert "weight 1 -> 7" in api.bot("one")[key][0], "nothing they are about changed"
    changed = (
        text.replace("weight = 10.0", "weight = 300.0")
        if what == "rewards"
        else text.replace('name = "kickoff"', 'name = "kickoff"\nweight = 3.0')
    )
    assert changed != text
    folder.settings.write_text(changed, encoding="utf-8")
    api = Api(ROOT, tmp_path / "runs")  # also after the window was closed
    said = f"The {what} in the settings file changed while your changes waited (an Undo does that too)"
    assert api.bot("one")[key] == [said]
    state = getattr(api, what)("one")
    assert state["file_changed"] == said and state[what][0]["view"]["weight"] in (300, 3)
    assert said in api.apply("one")["error"] and folder.settings.read_text(encoding="utf-8") == changed
    entries = [{"from": e["from"], "view": e["view"]} for e in state[what]]
    assert getattr(api, f"stage_{what}")("one", entries)["file_changed"]
    assert api.stage("one", "ppo.policy_lr", "0.0002")["pending"], "a setting has nothing to do with it"
    assert api.drop_waiting("one", what) == {"dropped": what}
    assert api.bot("one")[key] == [] and api.bot("one")["pending"], "only those are dropped"
    assert api.apply("one")["applied"] == 1
    assert getattr(api, what)("one")["file_changed"] == ""


def test_an_apply_on_a_stopped_bot_can_be_taken_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = make_bot(tmp_path / "runs", "one", TINY + REWARDS)
    api = Api(ROOT, tmp_path / "runs")
    before = folder.settings.read_bytes()
    assert "error" in api.undo_apply("one")
    _edited(tmp_path, api, "rewards")
    assert api.apply("one")["undo"] is True and folder.settings.read_bytes() != before
    assert api.undo_apply("one") == {"undone": "one"} and folder.settings.read_bytes() == before
    assert "error" in api.undo_apply("one"), "once"
    api.stage("one", "ppo.policy_lr", "0.0002")
    api.apply("one")
    text = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(text + "\n", encoding="utf-8")
    assert "changed since" in api.undo_apply("one")["error"]
    folder.settings.write_text(text, encoding="utf-8")
    marker = folder.root / bots.RUNNING
    marker.write_text(json.dumps({"pid": os.getpid(), "started": time.time()}), encoding="utf-8")
    assert "runs with these settings" in api.undo_apply("one")["error"]
    api.stage("one", "ppo.policy_lr", "0.0001")
    out = api.apply("one")
    assert out["restarting"] and "undo" not in out


@pytest.mark.parametrize(
    ("line", "answer"),
    [
        ("entropy = 0,0003  # small", "use a dot for the decimal point: 0.0003"),
        ("device = “cpu”", 'use straight quotes: "'),
        ('device = "cpu', 'a quote " is missing'),
        ("policy = [256, 256", "a list in the lines before it misses its closing ]"),
        ("a = 1\na = 2", "this is in the file twice"),
        ("policy = [512,512] 3", ""),
        ("b = 1 2", ""),
    ],
)
def test_the_usual_slips_in_a_settings_file_get_their_answer(tmp_path: Path, line: str, answer: str) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    folder.settings.write_text(TINY + f"\n[mine]\n{line}\nlast = 1\n", encoding="utf-8")
    said = bots.summary(folder)
    assert "is not written the way a settings file is" in said["problem"] and "TOML" not in said["problem"]
    assert answer in said["problem"] and answer in said["problem_details"]
    assert ("is: " in said["problem"]) == bool(answer)
    told = Api(ROOT, tmp_path / "runs").stage("one", "ppo.policy_lr", "0.1")["error"]
    assert "has a mistake: fix that first" in told and str(tmp_path) not in told


# ---------- playing and comparing ----------
def test_only_bots_that_can_play_are_offered_as_opponents(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("one", "same", "typo"):
        make_bot(runs, name, saves=1)
    make_bot(runs, "duo", TINY.replace("[env]\n", "[env]\nteam_size = 2\n"), saves=1)
    make_bot(runs, "alone", TINY.replace("[env]\n", "[env]\nopponents = false\n"), saves=1)
    RunFolder(runs / "typo").settings.write_text("[env", encoding="utf-8")
    api = Api(ROOT, runs)
    offered = api.tool_choices("one")
    assert [bot["value"] for bot in offered["bots"]] == ["same"]
    assert {bot["name"]: bot["why"] for bot in offered["cannot"]} == {
        "typo": "its settings have a mistake",
        "duo": "it plays 2v2",
        "alone": "it trains alone",
    }
    refused = api.tool_start("one", "eval", {"opponent": "typo"})["error"]
    assert refused == "typo has a mistake in its settings: open its page to fix it"


def _saved_with(folder: RunFolder) -> None:
    state = {"all_settings": all_settings(folder.load_settings(), folder.root)}
    torch.save(state, folder.complete_checkpoints()[-1] / "state.pt")


def test_two_bots_compare_by_the_rewards_they_trained_with(tmp_path: Path) -> None:
    one, two = (make_bot(tmp_path / "runs", name, TINY + REWARDS, saves=1) for name in ("one", "two"))
    _saved_with(one)
    _saved_with(two)
    assert tools._paid_alike(one, two) == "same"
    text = one.settings.read_text(encoding="utf-8")
    one.settings.write_text(text.replace("weight = 10.0", "weight = 4.0"), encoding="utf-8")
    assert tools._paid_alike(one, two) == "same", "changed, but nothing was earned with it yet"
    _saved_with(one)
    one.settings.write_text(text, encoding="utf-8")
    assert tools._paid_alike(one, two) == "differ", "trained differently, then set alike"
    marker = one.root / bots.RUNNING
    marker.write_text(json.dumps({"pid": os.getpid(), "started": time.time()}), encoding="utf-8")
    assert tools._paid_alike(one, two) == "same", "one that trains now goes by its settings"


# ---------- the coach ----------
def _rows(count: int, touches: Any, reward: Any) -> list[dict[str, float]]:
    return [
        {
            "agent_steps": float((i + 1) * 1000),
            "touches_per_minute": touches(i / count),
            "reward_per_step": reward(i / count),
        }
        for i in range(count)
    ]


def test_the_coach_sees_a_bot_that_got_worse() -> None:
    def told(touches: Any, reward: Any, marks: Any = None, count: int = 400) -> dict[str, str] | None:
        found = coach.hints(_rows(count, touches, reward), [], marks)
        return next((hint for hint in found if hint["kind"] == "worse"), None)

    def rising(t: float) -> float:
        return 1.0 + t

    for share in (0.05, 0.1, 0.15, 0.3):
        fall = told(
            lambda t, share=share: rising(t) * (0.25 if t >= 1 - share else 1),
            lambda t, share=share: 0.1 if t >= 1 - share else 0.4,
        )
        assert fall is not None and fall["open"] == "rewards", share
        assert "watch it play first" in fall["try"] and "last change" not in fall["text"]
    assert told(rising, lambda t: 0.4) is None, "a steady run"
    assert told(lambda t: 0.1 if t > 0.996 else rising(t), rising) is None, "one bad round"
    assert told(rising, lambda t: 0.1 if t > 0.8 else 0.4) is None, "only the reward fell"
    less = lambda t: rising(t) * (0.25 if t >= 0.85 else 1)  # noqa: E731
    assert told(less, rising) is None, "paid more meanwhile, and nothing changed: other hints speak of that"
    marks = [
        {"steps": 100_000, "lines": ["Goal 5 -> 6"]},
        {"steps": 340_000, "lines": ["Velocity player to ball 4 -> 1"]},
        {"steps": 395_000, "lines": ["Goal 6 -> 7"]},
    ]
    named = told(less, rising, marks)
    assert named is not None and "at 340.0K steps: Velocity player to ball 4 -> 1" in named["text"]
    assert told(less, lambda t: 0.1, None, count=150) is None, "too early"


# ---------- each file once ----------
def test_a_refresh_lists_the_saves_of_a_bot_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "one", saves=3)
    api = Api(ROOT, runs)
    listed: list[str] = []
    real = bots.saves_of
    monkeypatch.setattr(bots, "saves_of", lambda folder: listed.append(folder.root.name) or real(folder))
    changed: list[str] = []
    when = bots._last_change
    monkeypatch.setattr(bots, "_last_change", lambda folder: changed.append(folder.root.name) or when(folder))
    shown = api.home()["bots"][0]
    assert listed == ["one"] and changed == ["one"]
    assert shown["saves"] == 3 and shown["updated"] == when(RunFolder(runs / "one"))


def test_the_ladder_page_reads_the_choices_and_the_bots_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    for name in ("a", "b", "c"):
        make_bot(runs, name, saves=2)
    (runs / "a" / "checkpoints" / "000000009000").mkdir()  # a save being deleted: no state.pt
    api = Api(ROOT, runs)
    api.set_pref("ladder_without", ["b"])
    count = {"prefs": 0, "folders": 0}
    prefs, folders = api._prefs, bots.dated_folders

    def counted(what: str, real: Any) -> Any:
        def call(*args: Any) -> Any:
            count[what] += 1
            return real(*args)

        return call

    monkeypatch.setattr(api, "_prefs", counted("prefs", prefs))
    monkeypatch.setattr(bots, "dated_folders", counted("folders", folders))
    page = api.ladder_page()
    assert count == {"prefs": 1, "folders": 1}
    assert {bot["name"]: bot["out"] for bot in page["bots"]} == {"a": False, "b": True, "c": False}
    assert max(ladder.saves_of(runs, ["a"])["a"]) == 2000


# ---------- in the page ----------
def test_the_page_keeps_a_selection_undoes_and_names_the_ladder(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    folder = make_bot(runs, "one", TINY + REWARDS, saves=1)
    for name in ("two", "three"):
        make_bot(runs, name, saves=1)
    make_bot(runs, "new")
    ending.note(folder.root, "problem", "the disk is full. Free some space")
    rows = "agent_steps,iteration,steps_per_second\n7000,1,100\n"
    folder.metrics.write_text(rows, encoding="utf-8")
    console = folder.root / "console.log"
    console.write_text("\n$ nitro resume one   (2026-01-01 10:00:00)\nfirst line\n", encoding="utf-8")
    api, errors = Api(ROOT, runs), []
    before = folder.settings.read_bytes()
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1400, "height": 900})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab, "one")
            assert "(about 6.0K steps) was not saved" in tab.inner_text("[data-ended=problem]")

            tab.click("[data-tab=console]")
            tab.wait_for_function("document.querySelector('#consoleText').textContent.includes('first line')")
            tab.evaluate("getSelection().selectAllChildren(document.querySelector('#consoleText'))")
            with console.open("a", encoding="utf-8") as out:
                out.write("second line\n")
            tab.wait_for_function("S.consoleText.includes('second line')")
            assert "first line" in tab.evaluate("getSelection().toString()"), "the lines to copy stay"
            tab.evaluate("getSelection().removeAllRanges()")
            tab.wait_for_function(
                "document.querySelector('#consoleText').textContent.includes('second line')"
            )

            _edited(tmp_path, api, "rewards")
            tab.click("#bothead ~ nav [data-tab=rewards]")
            tab.evaluate("refreshBot()")
            tab.wait_for_selector("#pending:not([hidden])")
            tab.click("[data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.click("#toasts button:has-text('Undo')")
            tab.wait_for_selector("#toasts :text('has the settings it had before')")
            assert folder.settings.read_bytes() == before

            _edited(tmp_path, api, "rewards")
            text = before.decode().replace("weight = 10.0", "weight = 300.0")
            folder.settings.write_text(text, encoding="utf-8")
            tab.evaluate("S.rw = null; renderTab()")
            tab.click("[data-file-moved] [data-act=use-files]")
            tab.wait_for_selector("[data-file-moved]", state="detached")
            assert api.bot("one")["reward_changes"] == []

            tab.click(".nav [data-go=ladder]")
            tab.click("[data-act=ladder-tick]:not([data-on])")
            tab.wait_for_function("!document.querySelector('.ld-list input:checked')")
            assert set(api._prefs()["ladder_without"]) == {"one", "two", "three"}
            tab.click("[data-act=ladder-tick][data-on]")
            tab.wait_for_function("document.querySelectorAll('.ld-list input:checked').length === 3")
            assert not tab.is_visible("[data-ladder-bot=new]")
            tab.click(".ld-cannot summary")
            tab.evaluate("loadLadder()")
            tab.wait_for_timeout(300)
            assert tab.is_visible("[data-ladder-bot=new]"), "open through the redraws"

            _playing(runs, done=7, of=21)
            tab.click(".nav [data-go=home]")
            tab.wait_for_selector("[data-ladder]")
            assert "match 8 of 21" in tab.inner_text("[data-ladder]")
            tab.evaluate("garageAct('start', 'two')")
            tab.click("#toasts button:has-text('Open the Ladder')")
            tab.wait_for_selector("#ld-page")
        finally:
            browser.close()
    assert not errors


def test_what_failed_offline_has_try_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = playwright_or_skip()
    from nitro import problems
    from nitro.dashboard.app import page

    make_bot(tmp_path / "runs", "one", saves=1)
    api = Api(ROOT, tmp_path / "runs")
    asked: list[int] = []

    def offline() -> dict[str, Any]:
        asked.append(1)
        return {"error": problems.OFFLINE}

    monkeypatch.setattr(api, "dataset_published", offline)
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.click(".nav [data-go=resources]")
            tab.click("[data-act=ds-list]")
            tab.click("#toasts button:has-text('Try again')")
            tab.wait_for_selector("#toasts button:has-text('Try again')")
            assert len(asked) == 2
        finally:
            browser.close()


# ---- from the Windows test of 1.0.10


def test_the_clock_is_as_windows_is_set() -> None:
    def registry(shown: str) -> Any:
        key = contextlib.nullcontext("key")
        return types.SimpleNamespace(
            HKEY_CURRENT_USER=1, OpenKey=lambda *_: key, QueryValueEx=lambda *_: (shown, 1)
        )

    assert machine.clock24(registry("HH:mm")) is True and machine.clock24(registry("h:mm tt")) is False

    def gone(*_: Any) -> Any:
        raise FileNotFoundError

    assert machine.clock24(types.SimpleNamespace(HKEY_CURRENT_USER=1, OpenKey=gone)) is None


@pytest.mark.parametrize(
    ("twenty_four", "shown"), [(False, "Dec 25, 4:05 PM"), (True, "Dec 25, 16:05"), (None, "Dec 25, 4:05 PM")]
)
def test_the_page_writes_every_time_one_way(tmp_path: Path, twenty_four: bool | None, shown: str) -> None:
    sync_api = playwright_or_skip()
    api = Api(ROOT, tmp_path / "runs")
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, [])
            tab.evaluate("on => { S.home.machine.clock24 = on; }", twenty_four)
            assert tab.evaluate("saidTimes('started 2026-12-25 16:05:46.')") == f"started {shown}."
            assert tab.evaluate("agoAt(new Date('2026-12-25T16:05').getTime() / 1000)").endswith(f"({shown})")
            again = "started again by itself at " + shown.split(", ")[1]
            assert tab.evaluate("saidTimes('started again by itself at 16:05')") == again
            assert (
                tab.evaluate("saidTimes('match 2 of 16, 0:14 in, 16:05:3')")
                == "match 2 of 16, 0:14 in, 16:05:3"
            )
        finally:
            browser.close()


def test_a_message_about_a_page_goes_with_it_and_repair_has_a_button(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = Api(ROOT, tmp_path / "runs")
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, [])
            tab.evaluate(
                "const go = { label: 'Go', run(){} }; toast('here', false, go, true); toast('any', false, go)"
            )
            tab.evaluate("render()")
            assert tab.locator("#toasts .toast").count() == 2, "still the page it is about"
            tab.click(".nav [data-go=prefs]")
            tab.wait_for_selector("#update")
            assert tab.locator("#toasts .toast").all_inner_texts()[0].startswith("any")
            assert tab.locator("#toasts .toast").count() == 1
            tab.click("#update button:has-text('Repair NitroLearn')")
            assert "Your bots" in tab.inner_text(".modal")
        finally:
            browser.close()
