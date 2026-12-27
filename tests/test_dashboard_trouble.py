"""Problems as the page shows them: a plain sentence, the button that puts it right and the technical text
behind a shut "Show details" (web/11_trouble.js), on the bot's page, in the tools, on Check this PC and in
toasts; no command anywhere a tool is used; and the buttons that had only a command before (more_buttons)."""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import specialist
from nitro.dashboard import app, more_buttons, winapp
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import CONSOLE
from test_dashboard import make_bot
from test_dashboard_bot import opened, real_saves

RAW = (
    "Traceback (most recent call last):\n  File x.py\n_core.EnvError: collision mesh folder x does not exist"
)
ARENA = {
    "why": "The arena files are missing. Your bots are safe",
    "details": RAW,
    "actions": [
        {"do": "get_arena", "label": "Get the arena files"},
        {"do": "from_a_newer_version", "label": "Not known here"},
        {"do": "check_pc", "label": "Check this PC"},
    ],
}


class Told:
    """The Api with some answers given by the test; every call is noted."""

    def __init__(self, api: Api, **answers: Any) -> None:
        self.api, self.answers = api, answers
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, method: str) -> Any:
        def answer(*args: Any) -> Any:
            self.calls.append((method, args))
            if method in self.answers:
                given = self.answers[method]
                return given(*args) if callable(given) else given
            return getattr(self.api, method)(*args)

        return answer

    def called(self, method: str) -> list[tuple[Any, ...]]:
        return [args for name, args in self.calls if name == method]


def shown(tab: Any, find: str) -> str:
    return str(tab.locator(find).inner_text())


def until(tab: Any, done: Callable[[], Any]) -> None:
    """Lets the page work on until `done` (at most 20 s)."""
    for _ in range(400):
        if done():
            return
        tab.wait_for_timeout(50)
    raise AssertionError("it did not happen")


def test_a_start_that_fails_says_it_plainly_with_its_button_and_the_details_shut(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    done: list[int] = []
    api = Told(
        Api(tmp_path / "project", runs),
        start={"started": True},
        job={"state": "failed", **ARENA},
        get_arena_files={"started": True},
        arena_state=lambda: done.append(1) or {"state": "running" if len(done) < 2 else "done"},
    )
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "racer")
            tab.click("#bh-start")
            box = tab.locator("[data-failed]")
            box.wait_for()
            text = box.inner_text()
            assert "The arena files are missing. Your bots are safe." in text
            assert "EnvError" not in text and "last lines" not in text.lower()
            assert box.locator(".acts button").all_text_contents()[:2] == [
                "Get the arena files",
                "Check this PC",
            ], "an action this page does not know is not drawn"
            box.locator("summary").click()
            assert "_core.EnvError" in box.inner_text()
            tab.evaluate("S.head = ''; updateHead()")
            assert box.locator("details").get_attribute("open") is not None, "a redraw leaves them open"

            box.get_by_role("button", name="Get the arena files").click()
            tab.get_by_text("The arena files are here.").wait_for()
            assert len(done) == 2 and api.called("get_arena_files") == [("racer",)]
            assert box.count() == 0, "what the button put right is gone"
        finally:
            browser.close()
    assert not errors, errors


def test_a_toast_carries_the_button_and_the_details(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    refused = {"error": ARENA["why"], "details": RAW, "actions": ARENA["actions"]}
    api = Told(Api(tmp_path / "project", runs), start=refused, get_arena_files={"error": "It is off"})
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "racer")
            tab.evaluate("told => { S.told = told; toast(told, true); }", refused)
            toast = tab.locator(".toast.bad")
            toast.wait_for()
            assert "EnvError" not in toast.inner_text()
            toast.locator("summary").click()
            assert "EnvError" in toast.inner_text()
            tab.evaluate("toast(S.told, true)")
            assert toast.count() == 1, "the same problem is not said twice"
            toast.get_by_role("button", name="Get the arena files").click()
            tab.get_by_text("It is off.").wait_for()
            # A bridge that breaks says so in words, too.
            said = tab.evaluate("(async () => { const out = await call('no_such'); return out; })()")
            assert "did not answer" in said["error"] and said["details"]
        finally:
            browser.close()
    assert not errors, errors


def test_check_this_pc_fixes_from_its_row_and_checks_again(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    row = {"name": "Collision meshes", "state": "problem", "message": "They are missing.", "fix": "Get them."}
    row |= {"details": RAW, "actions": ARENA["actions"][:1]}
    report = {"checks": [row], "problems": 1, "warnings": 0, "verdict": "1 problem", "version": "1"}
    api = Told(
        Api(tmp_path / "project", tmp_path / "runs"),
        check_pc={**report, "command": "nitro doctor"},
        get_arena_files={"started": True},
        arena_state={"state": "done"},
    )
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click(".nav [data-go=doctor]")
            line = tab.locator("[data-check='Collision meshes']")
            line.wait_for()
            assert "Arena files" in line.inner_text() and "EnvError" not in line.inner_text()
            assert "terminal" not in shown(tab, "#main") and "nitro doctor" not in shown(tab, "#main")
            before = len(api.called("check_pc"))
            line.get_by_role("button", name="Get the arena files").click()
            until(tab, lambda: len(api.called("check_pc")) > before)
        finally:
            browser.close()
    assert not errors, errors


def test_what_changes_a_bot_asks_first(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    kinds = {
        "set_aside_saves": {"kept": "checkpoints-damaged-1"},
        "last_settings": {"restored": True, "from": "its save at 1,000 steps"},
        "put_back": {"restored": ["Brain layers"]},
        "repair": {"closing": True},
    }
    api = Told(Api(tmp_path / "project", runs), **kinds)
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "racer")
            tab.wait_for_selector("#bh-start")
            for kind in kinds:
                tab.evaluate("kind => { DO[kind]({ do: kind, bot: 'racer' }); }", kind)
                tab.wait_for_selector(".modal [data-act='ask-go']")
                assert not api.called(kind), f"{kind} asks before it does anything"
                tab.click(".modal [data-close]")
                tab.evaluate("kind => { DO[kind]({ do: kind, bot: 'racer' }); }", kind)
                tab.click(".modal [data-act='ask-go']")
                until(tab, lambda k=kind: api.called(k))
            assert api.called("set_aside_saves") == [("racer",)] and api.called("repair") == [("",)]
        finally:
            browser.close()
    assert not errors, errors


def test_a_value_an_action_sets_waits_for_apply_and_a_setting_opens(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    real = Api(tmp_path / "project", runs)
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, real, errors)
            tab.wait_for_selector("#main [data-bot]")
            tab.evaluate("DO.set_setting({ bot: 'racer', path: 'ppo.policy_lr', value: 1e-4 })")
            tab.wait_for_selector("[data-item='ppo.policy_lr'].changed")
            assert real.bot("racer")["pending"] == {"ppo.policy_lr": 1e-4}
            assert "Apply" in tab.locator(".toast").last.inner_text()
            tab.evaluate("DO.open_setting({ bot: 'racer', path: 'rewards[0].weight' })")
            tab.wait_for_selector("#tab-rewards[aria-selected=true]")
        finally:
            browser.close()
    assert not errors, errors


def test_the_tools_and_the_search_show_no_command(tmp_path: Path) -> None:
    playwright = playwright_or_skip()
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer")
    real_saves(folder)  # a bot whose saves are damaged is not packed
    line = "$ nitro resume racer --runs runs   (2026-01-02 10:00:00)"
    (folder.root / CONSOLE).write_text(f"\n{line}\nLoaded.\n", encoding="utf-8")
    failed = {"state": "failed", "kind": "eval", "command": "nitro eval racer", "seconds": 3, **ARENA}
    state = {"eval": failed}
    api = Told(Api(tmp_path / "project", runs), tool_state=lambda _, kind: state.get(kind, {"state": "none"}))
    command = re.compile(r"\bnitro [a-z]|--[a-z]|in a terminal|\.\\nitro|nitro\.sh")
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "racer")
            for kind in ("eval", "skills", "gauntlet", "surgery", "settings", "export", "pack"):
                tab.wait_for_function("S.tools !== null")
                tab.evaluate("kind => { openTool(kind); }", kind)
                tab.wait_for_selector("#tool-foot button")
                tab.wait_for_timeout(150)
                said = shown(tab, ".modal")
                assert not command.search(said), (kind, command.search(said))
                if kind == "eval":
                    assert "The arena files are missing" in said and "EnvError" not in said
                else:
                    assert tab.locator("[data-act='tool-go']").is_enabled(), f"{kind} can start"
                tab.click(".modal [data-close]")
            hints = tab.evaluate("finderEntries().Actions.map(e => [e.label, e.hint])")
            assert len(hints) > 25 and all(hint for _, hint in hints), "each says what it does"
            assert not [h for h in hints if command.search(h[1])]
            assert tab.evaluate("finderResults('doctor')[0].label") == "Check this PC", (
                "still found by its word"
            )

            tab.click("#tab-console")
            tab.wait_for_selector("#consoleText .cmd")
            console = shown(tab, "#tab")
            assert "Training, started Jan 2, 10:00 AM" in console and "$ nitro" not in console
            assert line in tab.evaluate("S.consoleText"), "Copy all copies it as it was printed"
        finally:
            browser.close()
    assert not errors, errors


# ---------- the buttons that had only a command ----------
def test_a_specialist_is_made_and_added_from_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(specialist, "FOLDER", tmp_path / "specialists")
    runs = tmp_path / "runs"
    make_bot(runs, "Racer-1", saves=1)
    make_bot(runs, "fresh")
    api = Api(tmp_path / "project", runs)
    started: list[list[str]] = []
    monkeypatch.setattr(api._jobs, "start", lambda _bot, _kind, args, _folder: started.append(args))
    assert "no save yet" in api.specialist_form("fresh")["error"]
    form = api.specialist_form("Racer-1")
    assert form["name"] == "racer_1" and form["moves"] and form["known"]["mawkzy_flick"] == [0.25, 6.0]
    move = form["moves"][0][0]
    good = {"name": "my_move", "move": move, "title": "My move", "min_pay": "0.5", "max_seconds": "6"}
    for wrong in ({"name": "My Move"}, {"move": '" }'}, {"min_pay": "0"}, {"max_seconds": "x"}):
        assert api.make_specialist("Racer-1", good | wrong).get("error"), wrong
    assert not started
    assert api.make_specialist("Racer-1", good) == {"started": True, "name": "my_move"}
    args = started[0]
    assert args[:4] == ["specialist", "package", "Racer-1", "my_move"] and "--title=My move" in args
    assert args[args.index("--success") + 1] == f'{{ name = "{move}" }}'

    assert "specialist.toml" in api._take_specialist(tmp_path)["error"]
    given = tmp_path / "given"
    (given / "rewards").mkdir(parents=True)
    (given / "specialist.toml").write_text(
        'format = 1\n[specialist]\nname = "flick"\n[success]\nreward = { name = "goal" }\n', encoding="utf-8"
    )
    assert api._take_specialist(given) == {"added": "flick", "rust": []}
    assert (tmp_path / "specialists" / "flick" / "specialist.toml").is_file()


def test_the_wandb_key_goes_to_wandbs_login_and_nowhere_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "k" * 40
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    netrc = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("HOME", str(tmp_path))
    stand_in = tmp_path / "part"
    stand_in.mkdir()
    (stand_in / "wandb.py").write_text(
        "import os, sys\ndef login(key, relogin, verify):\n    assert verify\n"
        "    open(os.environ['NETRC'], 'w').write('machine api.wandb.ai login user password ' + key)\n"
        "    os.chmod(os.environ['NETRC'], 0o600)\n"
        "    if key[0] != 'k':\n        sys.exit('refused ' + key)\n"  # as older versions do: kept first
        "    return True\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(stand_in))
    monkeypatch.setattr(winapp, "console_python", lambda: sys.executable)
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    api = Api(tmp_path / "project", runs)
    started: list[list[str]] = []
    monkeypatch.setattr(api._jobs, "start", lambda _bot, _kind, args, _folder: started.append(args))
    assert api.wandb_state()["logged_in"] is False
    assert api.wandb_send("racer") == {"login": True} and not started
    assert "whole W&B key" in api.wandb_login("short")["error"]
    refused = api.wandb_login("x" * 40)
    assert "did not take that key" in refused["error"] and "x" * 40 not in json.dumps(refused)
    assert not netrc.exists(), "a refused key is not kept"
    assert api.wandb_login(f" {key}\n") == {"logged_in": True}
    assert api.wandb_send("racer") == {"started": True} and started == [
        ["wandb", "racer", "--runs", str(runs)]
    ]
    netrc.unlink()
    assert not [f for f in runs.rglob("*") if f.is_file() and key in f.read_text("utf-8", "replace")]
    assert key not in more_buttons._WANDB_LOGIN


def test_an_rlgym_bot_is_looked_at_and_brought_over_from_the_new_bot_page(tmp_path: Path) -> None:
    from test_rlgym_import import PROJECT, fixture

    playwright = playwright_or_skip()
    save = fixture.write(tmp_path / "save", 89)
    code = tmp_path / "code"
    shutil.copytree(PROJECT, code)
    real = Api(tmp_path / "project", tmp_path / "runs")
    plan = real.rlgym_plan(str(save), str(code))
    assert plan["team_size"] == 1 and plan["steps"] == 654321 and not plan["refused"], plan
    assert any("SpeedFlipReward" in line for line in plan["lines"])
    assert "no project folder" in real.rlgym_plan(str(save), str(tmp_path / "gone"))["error"]
    assert real.rlgym_plan(str(tmp_path / "code"), str(code))["error"]

    made: list[tuple[Any, ...]] = []
    refused = {"refused": True, "sections": [], "reasons": ["Not this one"]}
    api = Told(real, import_rlgym=lambda *args: made.append(args) or refused)
    errors: list[str] = []
    with playwright.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, app.page(real))
            tab.wait_for_selector("#finder-q")
            tab.evaluate("COMMANDS.find(c => c.id === 'bring').run()")
            tab.wait_for_selector("#wz-bring")
            tab.click(".bring-own summary")
            tab.fill("#wz-ggl-save", str(save))
            tab.click("[data-act='wiz-ggl-check']")
            tab.get_by_text("Choose the folder with its code too").wait_for()
            assert not api.called("rlgym_plan"), "both folders first"
            tab.fill("#wz-ggl-project", str(code))
            tab.click("[data-act='wiz-ggl-check']")
            tab.get_by_text("It can be brought over").wait_for()
            for _ in range(3):
                tab.click("#wz-next")
                tab.wait_for_timeout(200)
            tab.wait_for_selector("#wz-make")
            assert "Brought over from RLGym-PPO" in shown(tab, "#wizard")
            tab.click("#wz-make")
            tab.get_by_text("Not this one").wait_for()
            assert made[0][:2] == (str(save), str(code))
        finally:
            browser.close()
    assert not errors, errors
