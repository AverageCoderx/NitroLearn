"""What NitroLearn puts right by itself or with one button: one mistake in a settings file, a damaged
run.json, charts file or newest save; and that a press is never lost, nor a refused start or a failed
download said only in passing."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import cli, ending, problems, rebuild, update
from nitro.config.loader import ConfigError
from nitro.dashboard import app, bots, jobs, watchouts
from nitro.dashboard.api import Api
from nitro.metrics import MetricsLog
from nitro.rlgym_import import RlgymImportError, read_save
from nitro.runs import RunFolder, UnreadableSave
from test_dashboard import ROOT, TINY, make_bot
from test_dashboard_bot import opened, real_saves
from test_dashboard_trouble import ARENA, Told, until


def _bot(tmp_path: Path, text: str, saves: bool = False) -> tuple[Api, RunFolder]:
    folder = make_bot(tmp_path / "runs", "one")
    if saves:
        real_saves(folder)
    folder.settings.write_text(text, encoding="utf-8")
    return Api(tmp_path, tmp_path / "runs"), folder


def _press(api: Api, folder: RunFolder, how: str) -> dict[str, Any]:
    """Presses the button of that kind on the bot's banner."""
    offered = bots.summary(folder)["problem_actions"]
    action = next(a for a in offered if a.get("how") == how)
    assert api.mend_setting("one", action["path"], action["how"]) == {"mended": True}
    assert list(folder.root.glob("settings-before-*.toml")), "a copy is kept"
    return dict(action)


@pytest.mark.parametrize("saves", [False, True])
def test_a_value_that_is_not_allowed_is_put_right_with_one_button(tmp_path: Path, saves: bool) -> None:
    bad = TINY.replace("[env]\n", "[env]\ntick_skip = 400  # mine\n")
    api, folder = _bot(tmp_path, bad, saves)
    said = bots.summary(folder)
    assert "must be at most 32, but is 400." in said["problem"] and "Nothing is lost." in said["problem"]
    labels = [a["label"] for a in said["problem_actions"]]
    first = "Use the value of its last save (4)" if saves else "Use the usual value (4)"
    assert labels[0] == first and labels[-1] == "Open the settings file"
    assert ("Go back to the settings of its last save" in labels) is saves, "only when a save holds them"
    _press(api, folder, "saved" if saves else "usual")
    assert folder.load_settings().env.tick_skip == 4 and "# a tiny bot" in folder.settings.read_text("utf-8")


def test_a_number_out_of_range_is_written_as_people_write_it(tmp_path: Path) -> None:
    _, folder = _bot(tmp_path, TINY.replace("num_arenas = 2", "num_arenas = 4000000"))
    assert "at most 65,536, but is 4,000,000" in bots.summary(folder)["problem"]


def test_an_unknown_setting_can_be_renamed_or_taken_out(tmp_path: Path) -> None:
    text = TINY.replace("policy_lr = 3e-4", "policy_lrr = 3e-4")
    api, folder = _bot(tmp_path, text)
    line = text.splitlines().index(next(x for x in text.splitlines() if "policy_lrr" in x)) + 1
    found = bots.summary(folder)
    assert f"Line {line} names a setting that does not exist (policy_lrr)." in found["problem"]
    assert _press(api, folder, "rename")["label"] == "Call it policy_lr"
    assert folder.load_settings().ppo.policy_lr == 3e-4
    folder.settings.write_text(text, encoding="utf-8")
    _press(api, folder, "drop")
    assert "policy_lrr" not in folder.settings.read_text(encoding="utf-8")


def test_a_line_that_cannot_be_read_is_taken_out(tmp_path: Path) -> None:
    api, folder = _bot(tmp_path, TINY.replace("threads = 2", "threads = = 2"))
    assert _press(api, folder, "line")["label"] == "Take that line out"
    folder.load_settings()
    assert "error" in api.mend_setting("one", "", "line"), "nothing is left to put right"
    folder.settings.write_text(TINY.replace("[env]", "[env"), encoding="utf-8")
    offered = bots.summary(folder)["problem_actions"]
    assert [a["do"] for a in offered] == ["open_settings_file"], "a section's name is never taken out"


def test_a_damaged_run_json_is_written_anew(tmp_path: Path) -> None:
    api, folder = _bot(tmp_path, TINY, saves=True)
    folder.info.write_text('{"settings_d', encoding="utf-8")
    said = bots.summary(folder)
    assert said["problem_actions"][0]["do"] == "repair_bot" and "Repair this bot" in said["problem"]
    assert api.repair_bot("one") == {"repaired": True}
    assert bots.summary(folder)["problem"] == "" and folder.load_settings().env.num_arenas == 2
    assert list(folder.root.glob("run-damaged-*.json"))
    assert "error" in api.repair_bot("one")


def test_a_missing_settings_file_offers_only_what_works(tmp_path: Path) -> None:
    api, folder = _bot(tmp_path, TINY)
    folder.settings.unlink()
    assert [a["do"] for a in bots.summary(folder)["problem_actions"]] == [
        "starter_settings",
        "open_bot_folder",
    ]
    assert api.starter_settings("one") == {"restored": True}
    assert bots.summary(folder)["problem"] == ""
    folder.settings.unlink()
    (tmp_path / "one.toml").unlink()
    assert [a["do"] for a in bots.summary(folder)["problem_actions"]] == ["open_bot_folder"]


def test_a_bot_made_in_the_window_knows_its_starter_too(tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    assert api.create_bot("new", "1v1_starter", {})["made"] == "new"
    folder = RunFolder(tmp_path / "runs" / "new")
    folder.settings.unlink()
    assert bots.summary(folder)["problem_actions"][0]["do"] == "starter_settings"
    assert api.starter_settings("new") == {"restored": True}
    starter = ROOT / "configs" / "presets" / "1v1_starter.toml"
    assert folder.settings.read_text(encoding="utf-8") == starter.read_text(encoding="utf-8")
    assert bots.summary(folder)["problem"] == "" and folder.own_copy_note() is None


def test_a_damaged_charts_file_is_set_aside_and_said_as_what_it_is(tmp_path: Path) -> None:
    file = tmp_path / "metrics.csv"
    damaged = b"agent_steps,iteration,x\n100,1,2\n\xff\xfe\x00rubbish,,\n"
    file.write_bytes(damaged)
    log = MetricsLog(file, ["agent_steps", "iteration", "x"], until=500)
    log.write({"agent_steps": 600, "iteration": 2, "x": 1})
    log.close()
    assert log.set_aside is not None and log.set_aside.read_bytes() == damaged
    assert [row["agent_steps"] for row in csv.DictReader(file.open(encoding="utf-8"))] == ["600"]
    again = MetricsLog(file, ["agent_steps", "iteration", "x"], until=600)
    again.close()
    assert again.set_aside is None and len(file.read_text(encoding="utf-8").splitlines()) == 2
    try:
        b"\xff".decode("utf-8")
    except UnicodeDecodeError as err:
        found = problems.from_error(err, "one")
    assert "settings file" not in found.text and "Traceback" in found.details


def test_going_back_to_an_older_save_stays_on_the_bots_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    real_saves(folder)
    (folder.checkpoints / f"{2000:012d}" / "state.pt").write_bytes(b"cut")
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")
    monkeypatch.setattr(cli, "_run", lambda *args, **more: 0)
    assert cli.main(["resume", "one", "--runs", str(tmp_path / "runs")]) == 0
    [warning] = watchouts.view(folder)
    assert "at 1,000 steps" in warning["text"] and "is lost" in warning["text"]
    assert "The save at 2,000 steps: " in capsys.readouterr().err, "the reader's own words, for helpers"


def test_the_reason_a_save_does_not_read_is_kept_behind_show_details(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    with pytest.raises(UnreadableSave) as caught:
        folder.load_latest()
    err = caught.value
    ending.note(folder.root, "problem", err.in_window, unreadable=True, details=err.reader)
    said = bots.summary(folder)["ended"]
    assert "EOFError" in said["details"] and "EOFError" not in said["why"]
    assert said["actions"][0]["label"] == "Set the damaged saves aside"
    assert "details" not in problems.Problem("It is full.", "It is full.\n").view(), "nothing new: not shown"


def test_a_save_that_is_only_held_is_never_set_aside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api, folder = _bot(tmp_path, TINY, saves=True)
    real_zip = bots.zipfile.ZipFile

    def held(*_: Any, **__: Any) -> Any:
        raise PermissionError(13, "held")

    monkeypatch.setattr(bots.zipfile, "ZipFile", held)
    state = folder.complete_checkpoints()[-1] / "state.pt"
    assert bots.save_facts(state) == {}
    assert "error" in api.set_aside_saves("one") and bots.unusable_saves(folder) == ""
    monkeypatch.setattr(bots.zipfile, "ZipFile", real_zip)
    assert bots.save_facts(state)["agent_steps"] == 2000, "a moment's lock is not remembered"
    assert "can still be read" in api.set_aside_saves("one")["error"]


def test_a_bot_whose_saves_are_damaged_is_not_packed(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one", saves=1)
    said = Api(tmp_path, tmp_path / "runs").tool_command("one", "pack", {})["blocked"]
    assert "Its only save is damaged, so the pack would not work" in said


def test_training_that_was_closed_does_not_say_nothing_changed() -> None:
    for code in (137, 3221225477):
        found = problems.from_output("Training 'one'.\n", code, "one", training=True)
        assert found.text == problems.CLOSED_TRAINING and "lost" in found.text
        assert problems.from_output("Playing.\n", code, "one").text == problems.CLOSED
    assert "not changed" not in problems.FAULT


def test_a_port_in_use_is_not_a_missing_internet() -> None:
    found = problems.from_error(OSError("[WinError 10048] Only one usage of each socket address"))
    assert "Another program, or a second NitroLearn" in found.text


def test_a_fault_keeps_where_it_was_with_its_bot_and_time(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "one")
    api = Api(tmp_path, tmp_path / "runs")

    def broken(*_: Any) -> Any:
        raise KeyError("policy_lr")

    api._folder = broken  # type: ignore[method-assign]
    said = api.rewards("one")
    assert said["error"] == problems.FAULT and "in broken" in said["details"]
    kept = problems.newest()
    assert kept is not None and kept.bot == "one" and kept.at > 0


def test_the_wrong_folder_of_an_rlgym_bot_is_said_so(tmp_path: Path) -> None:
    with pytest.raises(RlgymImportError) as caught:
        read_save(tmp_path)
    assert problems.from_error(caught.value).text.startswith("There is no RLGym-PPO bot in ")


def test_a_failed_build_blames_a_reward_file_only_when_it_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(jobs.JOB_TOKEN, "token")
    mine = [tmp_path / "dash.rs"]
    named = rebuild._build_failed("error: expected\n   --> /x/dash.rs:12:5\n", mine)
    assert "dash.rs has a mistake at line 12" in named
    for said, word in (
        ("error: Couldn't resolve host name (static.crates.io)", "internet"),
        ("error: No space left on device (os error 28)", "disk is full"),
        ("error: linking failed", "did not work"),
    ):
        assert word in rebuild._build_failed(said, mine) and "reward file" not in rebuild._build_failed(
            said, mine
        )


def test_an_update_that_cannot_write_does_not_blame_the_internet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def held(*_: Any) -> Any:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(update, "unpack", held)
    release = update.Release.__new__(update.Release)
    object.__setattr__(release, "version", "9.9.9")
    with pytest.raises(update.UpdateError, match="could not be written"):
        update.update_files(tmp_path, release, "1.0.0", get=lambda *_: b"", say=lambda _: None)


def test_a_warning_and_a_traceback_are_not_cut_from_the_console(capsys: pytest.CaptureFixture[str]) -> None:
    import logging
    import sys

    line = logging.LogRecord("nitro", logging.WARNING, "", 1, "run it with --fp32 to go on", (), None)
    assert "train.log" in cli._WindowWords("%(levelname)s: %(message)s").format(line)
    out = sys.stderr
    try:
        sys.stderr = cli._Worded(out)  # type: ignore[assignment]
        cli._told(RuntimeError("bad flag --foo"))
    finally:
        sys.stderr = out
    assert "RuntimeError: bad flag --foo" in capsys.readouterr().err


def test_an_old_log_that_ends_in_an_error_says_what_it_means(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one", saves=1)
    raw = "Traceback (most recent call last):\n  File x\ntorch.OutOfMemoryError: CUDA out of memory.\n"
    (folder.root / "console.log").write_text(
        f"\n---- one | iteration 9 | 9 agent steps ----\n{raw}", encoding="utf-8"
    )
    assert Api(tmp_path, tmp_path / "runs").console_text("one")["said"] == problems.CARD_MEMORY
    assert bots.summary(folder)["ended"]["why"] == problems.CARD_MEMORY
    with (folder.root / "console.log").open("a", encoding="utf-8") as file:
        file.write("\nThe graphics card ran out of memory.\n")
    assert "said" not in Api(tmp_path, tmp_path / "runs").console_text("one")


def test_a_settings_file_in_another_encoding_is_a_settings_mistake(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    folder.settings.write_bytes(b"# caf\xe9\n")
    with pytest.raises(ConfigError):
        folder.load_settings()


# ---------- on the page ----------
def _on_page(tmp_path: Path, api: Any, look: Callable[[Any], None]) -> None:
    playwright = playwright_or_skip()
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            look(tab)
        finally:
            browser.close()
    assert not errors, errors


def test_a_refused_start_stays_on_the_page_and_the_download_shows_how_it_goes(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "racer", saves=1)
    going = {"state": "running"}
    api = Told(
        Api(tmp_path / "project", tmp_path / "runs"),
        start={"error": ARENA["why"], "actions": ARENA["actions"]},
        get_arena_files={"started": True},
        arena_state=lambda: dict(going),
    )

    def look(tab: Any) -> None:
        open_bot(tab, "racer")
        tab.click("#bh-start")
        box = tab.locator("[data-failed]")
        box.wait_for()
        assert tab.locator(".toast.bad").count() == 0, "said once, where it stays"
        box.get_by_role("button", name="Get the arena files").click()
        busy = box.get_by_role("button", name="Getting the arena files…")
        busy.wait_for()
        assert busy.is_disabled() and box.locator("[role=progressbar]").count() == 1
        going.update(state="failed", why="There was no answer from the internet")
        box.locator(".arena-failed").wait_for()
        assert "no answer from the internet" in box.inner_text()
        going.clear()
        going.update(state="done")
        box.get_by_role("button", name="Try again").click()
        box.wait_for(state="detached")

    _on_page(tmp_path, api, look)


def test_a_repair_takes_its_banner_away_and_offers_the_next_step(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "racer", saves=1)
    put = {"do": "put_back", "label": "Put it back"}
    api = Told(
        Api(tmp_path / "project", tmp_path / "runs"),
        start={"error": "A fixed setting was changed", "actions": [put]},
        put_back={"restored": ["Policy network layers"]},
    )

    def look(tab: Any) -> None:
        open_bot(tab, "racer")
        tab.click("#bh-start")
        tab.locator("[data-failed]").get_by_role("button", name="Put it back").click()
        tab.click("[data-act=ask-go]")
        toast = tab.locator(".toast", has_text="Put back: Policy network layers.")
        toast.wait_for()
        assert tab.locator("[data-failed]").count() == 0
        assert toast.get_by_role("button", name="Carry on training").count() == 1
        toast.get_by_role("button", name="Close").click()
        assert toast.count() == 0

    _on_page(tmp_path, api, look)


def test_a_click_is_not_lost_when_the_page_would_be_drawn_anew_under_it(tmp_path: Path) -> None:
    for i in range(3):
        make_bot(tmp_path / "runs", f"bot-{i}")
    api = Told(Api(tmp_path / "project", tmp_path / "runs"))

    def look(tab: Any) -> None:
        at = tab.locator("#main [data-bot='bot-1']").first
        at.scroll_into_view_if_needed()
        box = at.bounding_box()
        tab.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        tab.mouse.down()
        # What the page does every 5 seconds, its answer changed so that it is drawn anew.
        tab.evaluate(
            "void (async () => { await loadHome(); S.home.bots.forEach(b => b.touches = 9); render(); })()"
        )
        tab.wait_for_timeout(600)
        assert tab.evaluate("S.home.bots.every(b => b.touches !== 9)"), "it waits while the button is down"
        tab.mouse.up()
        tab.wait_for_function("S.view === 'bot' && S.bot === 'bot-1'")
        until(tab, lambda: tab.evaluate("released.length === 0 && !mouseHeld"))

    _on_page(tmp_path, api, look)


def test_a_name_with_a_space_becomes_one_with_a_dash(tmp_path: Path) -> None:
    make_bot(tmp_path / "runs", "racer")
    api = Told(Api(tmp_path / "project", tmp_path / "runs"), rename_bot={"error": "Not now"})

    def look(tab: Any) -> None:
        open_bot(tab, "racer")
        tab.evaluate("renameModal()")
        tab.fill("#rn-name", "my first bot")
        assert "It will be called my-first-bot" in tab.inner_text("#rn-note")
        tab.click("#rn-go")
        tab.locator("#rn-error .err").wait_for()
        assert api.called("rename_bot") == [("racer", "my-first-bot")]

    _on_page(tmp_path, api, look)


def test_the_page_stays_under_its_size_with_109_bots(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    for i in range(109):
        folder = runs / f"bot-number-{i}"
        (folder / "checkpoints" / "000000001000").mkdir(parents=True)
        (folder / "checkpoints" / "000000001000" / "state.pt").write_bytes(b"")
        (folder / "settings.toml").write_text(TINY, encoding="utf-8")
        (folder / "run.json").write_text(json.dumps({"settings_dir": os.fspath(tmp_path)}), encoding="utf-8")
    page = app.page(Api(tmp_path, runs))
    assert "bot-number-108" in page and len(page) < app.PAGE_LIMIT == 1_000_000
