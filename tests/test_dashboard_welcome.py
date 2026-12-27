"""The dashboard's first-run welcome (the Bots page before the first bot) and the App settings page's
Update NitroLearn and Editing NitroLearn sections, with the update's calls answered here."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import doctor, update
from nitro.dashboard import bots, updating
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import CONSOLE, Job
from nitro.dashboard.updating import RESULT, UPDATE
from nitro.runs import RunFolder
from test_dashboard import ROOT, make_bot
from test_dashboard_home import opened, quiet, refresh, report

RELEASE = {
    "version": "1.1.0",
    "tag": "v1.1.0",
    "date": "1 December 2026",
    "notes": "Faster replays\n- Twice as fast",
    "page": "https://github.com/AverageCoderx/NitroLearn/releases/tag/v1.1.0",
}


def answer(state: str = "newer", **more: Any) -> dict[str, Any]:
    """What update_check answers, as nitro.update.Check.view and the mixin make it."""
    found = update.Check("1.0.0", update.Release(**RELEASE), state, git=False, blocked="")
    return {**found.view(), "finish_on_close": False, "busy": "", **more}


# ---------- the welcome ----------
def test_the_welcome_checks_the_pc_by_itself_and_goes_with_the_first_bot(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    api = Api(ROOT, runs)
    looks: list[str] = []
    found = ["FAIL"]

    def check() -> dict[str, Any]:
        looks.append(found[0])
        return report(found[0])

    def choose() -> dict[str, Any]:  # in place of the window's file dialog and of starting the program
        program = tmp_path / "RLBot5" / "bin" / "launcher.exe"
        program.parent.mkdir(parents=True, exist_ok=True)
        program.touch()
        api.set_pref("rlbot_program", str(program))
        return {"opened": str(program)}

    api.check_pc = check  # type: ignore[method-assign]
    api.choose_rlbot = choose  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            welcome = tab.locator(".welcome")
            assert welcome.locator(".welcome-lockup svg").count() == 1, "the logo lockup"
            assert "Train your own Rocket League bot" in tab.text_content(".welcome-what")
            assert "Never use a bot online against real players" in tab.text_content("#foot")
            assert welcome.locator(".wel-card h2").all_text_contents() == [
                "Watch a bot play",
                "Make your first bot",
            ]
            assert "Later:" in tab.text_content("#wel-rlbot-line")
            assert tab.locator(".setup").count() == 0 and tab.locator(".firstrun").count() == 0, (
                "one onboarding"
            )

            tab.wait_for_selector(".wel-pc[data-state=problem]")
            assert looks == ["FAIL"] and "1 thing needs fixing" in tab.text_content("#wel-pc-line")
            problem = tab.locator(".wel-pc .wproblems li")
            assert problem.count() == 1 and "Arena files" in problem.text_content()
            problem.locator("[data-go=doctor]").click()
            tab.wait_for_selector(".check-row[data-state=problem] >> text=Arena files")
            assert looks == ["FAIL"], "the Check this PC page shows the answer the welcome had"

            found[0] = "OK"
            tab.click(".nav [data-go=home]")
            tab.click("#wel-pc")
            tab.wait_for_selector(".wel-pc[data-state=done]")
            assert tab.text_content("#wel-pc-line").startswith("This PC is ready. 1 warning")

            tab.click("#wel-rlbot")
            tab.wait_for_selector(".wel-later[data-state=done]")

            make_bot(runs, "first")
            refresh(tab)
            tab.wait_for_selector(".botcard[data-bot=first], .ontrack")
            assert tab.locator(".welcome").count() == 0, "gone once a bot exists"
            assert "All set" in tab.text_content(".setup"), "the short checklist carries on"
        finally:
            browser.close()
    assert errors == []


def test_the_first_bot_is_one_page_and_one_press(tmp_path: Path) -> None:
    """The name is the only question; the brain that suits this PC is chosen, and it starts training."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    api = quiet(Api(ROOT, runs))
    started: list[str] = []
    api.start = lambda name: started.append(name) or {"started": name}  # type: ignore[method-assign, func-returns-value]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.evaluate("S.home.machine.graphics_card = false")
            tab.click("#g-first")
            assert tab.input_value("#wz-name") == "my-bot", "a name is there already"
            assert "Brain: Small" in tab.text_content(".quick-list")
            tab.fill("#wz-name", "Mein Böt")
            assert tab.text_content("#wz-name-note") == "It will be called Mein-Bot."
            for typed, called in (("Boost Beast! #1", "Boost-Beast-1"), ("🚀 rocket.", "rocket")):
                tab.fill("#wz-name", typed)
                assert tab.text_content("#wz-name-note") == f"It will be called {called}."
            tab.fill("#wz-name", "ракета")
            tab.keyboard.press("Enter")
            tab.wait_for_selector("#wz-name-err >> text=letters a to z")
            tab.fill("#wz-name", "Mein Böt")
            tab.click("[data-seg=quicksize] >> text=2v2")
            assert tab.input_value("#wz-name") == "Mein-Bot", "what was typed stays"
            tab.dblclick("#wz-make")
            tab.wait_for_selector("[data-tab=overview][aria-selected=true]")
            tab.wait_for_function(
                "document.querySelector('#toasts').textContent.includes('Starting Mein-Bot')"
            )
            assert started == ["Mein-Bot"], "once, whatever was pressed twice"
            config = RunFolder(runs / "Mein-Bot").load_settings()
            assert config.model.policy == (256, 256, 256) and config.env.team_size == 2

            tab.click(".nav [data-go=home]")
            tab.click("#g-new")
            tab.wait_for_selector("[data-kind]")
            assert tab.locator("#wz-size-word").count() == 0, "from the second bot on, every kind is shown"
            tab.click("#wz-next")
            tab.fill("#wz-name", "mein-bot")
            tab.click("#wz-next")
            tab.wait_for_selector("#wz-name-err >> text=already a bot called Mein-Bot")
        finally:
            browser.close()
    assert errors == []


def test_choosing_everything_myself_goes_on_with_the_name(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#wel-bring")
            tab.wait_for_selector("[data-kind=bring][aria-pressed=true]")
            tab.click("#wz-cancel")
            assert [tab.evaluate(f"num({v}, 1)") for v in ("-0", "-0.04", "-0.4", "0")] == [
                *("0.0", "0.0", "-0.4", "0.0"),
            ]
            tab.click("#g-first")
            tab.fill("#wz-name", "mine")
            tab.click("#wz-all")
            tab.click("#wz-next")
            tab.wait_for_selector("#wz-name")
            assert tab.input_value("#wz-name") == "mine"
        finally:
            browser.close()
    assert errors == []


def test_the_welcome_says_when_no_card_makes_training_slow(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    facts = {"torch_version": "2.9.1", "torch_cuda": "12.6", "available": False}
    said = {
        "no NVIDIA card was found": doctor.gpu_result(doctor.GpuFacts(**facts)),
        "PyTorch cannot use a graphics card here": doctor.gpu_result(
            doctor.GpuFacts(**{**facts, "torch_cuda": None})
        ),
    }
    api = Api(ROOT, tmp_path / "runs")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            for line, card in said.items():
                answer = report()
                shown = next(c for c in answer["checks"] if c["name"] == "GPU")
                shown["name"] = card.name
                shown["message"] = card.detail
                assert card.status is doctor.Status.WARN and shown["state"] == "warning"
                api.check_pc = lambda answer=answer: answer  # type: ignore[method-assign, misc]
                tab = opened(browser, api, errors)
                tab.wait_for_selector("#wel-pc-line.slow")
                assert tab.text_content("#wel-pc-line") == (
                    f"Training works here, but slowly: {line}, so the processor does it."
                )
        finally:
            browser.close()
    assert errors == []


def test_the_welcome_can_be_hidden_for_good(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#welcome-dismiss")
            tab.wait_for_selector(".welcome", state="detached")
            assert "No bots yet" in tab.text_content(".firstrun")
            assert api.home()["prefs"]["setup_done"] is True, "kept with the other preferences"
            again = opened(browser, api, errors)
            assert again.locator(".welcome").count() == 0 and again.locator(".firstrun").count() == 1
        finally:
            browser.close()
    assert errors == []


def test_the_welcome_fits_the_smallest_window(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"), meshes="FAIL")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            for theme in ("dark", "light"):
                api.set_pref("theme", theme)
                tab = opened(browser, api, errors, viewport={"width": 900, "height": 640})
                tab.wait_for_selector(".wel-pc[data-state=problem]")
                assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), theme
                for step in tab.locator(".wel-pc, .wel-later").all():
                    button, body = (
                        step.locator("> .btn").first.bounding_box(),
                        step.locator(".wbody").bounding_box(),
                    )
                    assert button is not None and body is not None
                    assert (
                        button["x"] >= body["x"] + body["width"] - 1
                        or button["y"] >= body["y"] + body["height"] - 1
                    )
        finally:
            browser.close()
    assert errors == []


# ---------- Update NitroLearn ----------
class Updates:
    """Stands in for the update's calls: what the check answers, and how the update goes."""

    def __init__(self, api: Api) -> None:
        self.api = api
        self.check: dict[str, Any] = answer()
        self.states: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.restart: dict[str, Any] = {
            "manual": "Close NitroLearn and open it again to use the new version."
        }
        api.update_check = self.update_check  # type: ignore[method-assign]
        api.update_start = self.update_start  # type: ignore[method-assign]
        api.update_state = self.update_state  # type: ignore[method-assign]
        api.update_restart = self.update_restart  # type: ignore[method-assign]

    def update_check(self) -> dict[str, Any]:
        self.calls.append("check")
        return self.check

    def update_start(self) -> dict[str, Any]:
        self.calls.append("start")
        return {"started": True}

    def update_state(self, after: int = 0) -> dict[str, Any]:
        if not self.states:
            return {"state": "none", "text": "", "next": 0}
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def update_restart(self) -> dict[str, Any]:
        self.calls.append("restart")
        return self.restart


def done_state(
    installer: str = "done", replaced: list[str] | None = None, removed: list[str] | None = None
) -> dict[str, Any]:
    result = {"old": "1.0.0", "new": "1.1.0", "how": "files", "installer": installer}
    result |= {
        "replaced": replaced or [],
        "removed": removed or [],
        "backup": "/n/.tmp/update/replaced/1.0.0",
    }
    return {"state": "done", "text": "Copied 3 changed and 1 new files\n", "next": 40, "result": result}


def test_the_update_section_checks_only_when_asked_and_shows_each_answer(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    fake = Updates(api)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click(".nav [data-go=prefs]")
            tab.wait_for_selector("#upd-check")
            tab.wait_for_timeout(300)
            assert fake.calls == [], "never in the background"
            assert tab.text_content("#upd-box").startswith("You have NitroLearn")

            fake.check = {
                "error": "Could not check for updates: no release was found (NitroLearn's page ...)."
            }
            tab.click("#upd-check")
            tab.wait_for_selector("#upd-said.bad")
            assert tab.text_content("#upd-said").startswith("Could not check for updates: no release")

            fake.check = answer("same", line="You have 1.1.0, the newest version.")
            tab.click("#upd-check")
            tab.wait_for_selector("#upd-said >> text=the newest version")
            assert tab.locator("#upd-now").count() == 0

            fake.check = answer(busy="Stop training first: racer is training.")
            tab.click("#upd-check")
            tab.wait_for_selector("#upd-now")
            assert (
                tab.text_content("#upd-said") == "You have 1.0.0. NitroLearn 1.1.0 is out (1 December 2026)."
            )
            assert tab.text_content(".upd-notes") == "Faster replays\n- Twice as fast"
            assert tab.is_disabled("#upd-now") and "racer is training" in tab.text_content("#upd-blocked")

            fake.check = answer()
            tab.click("#upd-check")
            tab.wait_for_selector("#upd-now:not([disabled])")
            tab.click("#upd-now")
            sure = tab.text_content(".modal")
            assert "Update to NitroLearn 1.1.0?" in sure and "bots, their settings, replays and saves" in sure
            assert "Training must be stopped first" in sure and "copied to .tmp/update/replaced" in sure
            assert "nothing of yours is" in sure and "Nothing is deleted" not in sure
            tab.click("[data-close]")
            assert fake.calls.count("start") == 0, "Cancel changes nothing"

            fake.states = [
                {"state": "running", "text": "Downloading NitroLearn 1.1.0\n", "next": 30},
                done_state(replaced=["configs/presets/starter.toml"], removed=["docs/old_page.md"]),
            ]
            tab.click("#upd-now")
            tab.click("#upd-go")
            tab.wait_for_selector("#upd-said >> text=Updating to 1.1.0")
            tab.wait_for_selector("#upd-restart", timeout=10000)
            assert (
                tab.text_content("#upd-said")
                == "UpdatedUpdated from 1.0.0 to 1.1.0. Restart the dashboard to use it."
            )
            assert "configs/presets/starter.toml" in tab.text_content(".upd-replaced")
            assert "1 file of NitroLearn's that you had changed was replaced." in tab.text_content(
                ".upd-replaced"
            )
            assert tab.locator("#upd-replaced-more").count() == 0
            removed = tab.text_content("#upd-removed")
            assert (
                "1 file the new version no longer has was removed" in removed
                and "docs/old_page.md" in removed
            )
            assert "Downloading NitroLearn 1.1.0" in tab.text_content("[data-tech=update-text]")
            assert tab.text_content("#upd-restart") == "Restart"
            tab.click("#upd-restart")
            tab.wait_for_selector("#upd-manual >> text=Close NitroLearn and open it again")

            # Linux: the installer ran while the dashboard was open (and may have removed packages it
            # uses), so with no files of the user's replaced it closes and opens again by itself.
            fake.states = [done_state()]
            fake.restart = {"closing": True}
            calls = len(fake.calls)
            mine = opened(browser, api, errors)
            mine.click(".nav [data-go=prefs]")
            mine.click("#upd-check")
            mine.click("#upd-now")
            assert "Afterwards the dashboard closes and opens again." in mine.text_content(".modal")
            mine.click("#upd-go")
            mine.wait_for_selector("#upd-restart[disabled] >> text=Closing…", timeout=10000)
            assert (
                mine.text_content("#upd-said")
                == "UpdatedUpdated from 1.0.0 to 1.1.0. The dashboard opens again to use it."
            )
            assert fake.calls[calls:].count("restart") == 1
        finally:
            browser.close()
    assert errors == []


def test_stop_training_first_goes_away_once_it_has_stopped(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    fake = Updates(api)
    fake.check = answer(busy="Stop training first: racer is training.")
    busy = ["Stop training first: racer is training."]
    api._update_busy = lambda: busy[0]  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click(".nav [data-go=prefs]")
            tab.click("#upd-check")
            tab.wait_for_selector("#upd-blocked")
            assert tab.is_disabled("#upd-now")
            busy[0] = ""
            tab.wait_for_selector("#upd-now:not([disabled])", timeout=8000)
            assert tab.locator("#upd-blocked").count() == 0 and fake.calls == ["check"], (
                "nothing fetched again"
            )
        finally:
            browser.close()
    assert errors == []


def test_on_windows_the_update_closes_the_dashboard_to_finish(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    fake = Updates(api)
    fake.check = answer(finish_on_close=True)
    fake.states = [done_state(installer="later")]
    fake.restart = {"closing": True}
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click(".nav [data-go=prefs]")
            tab.click("#upd-check")
            tab.click("#upd-now")
            assert "To finish, NitroLearn closes and opens again." in tab.text_content(".modal")
            tab.click("#upd-go")
            # No second click: the code is in place, so it closes to finish by itself.
            tab.wait_for_selector("#upd-restart[disabled] >> text=Closing…", timeout=10000)
            assert "NitroLearn closes to finish the update" in tab.text_content("#upd-said")
            assert fake.calls[-1] == "restart"

            # Files the user had changed were replaced: their list stays until Close and finish is pressed.
            # A long one is counted, with only its first files named, and the button stays above it.
            changed = [f"python/nitro/part_{i:03}.py" for i in range(470)]
            fake.states = [done_state(installer="later", replaced=changed)]
            calls = len(fake.calls)
            mine = opened(browser, api, errors)
            mine.click(".nav [data-go=prefs]")
            mine.click("#upd-check")
            mine.click("#upd-now")
            mine.click("#upd-go")
            mine.wait_for_selector(".upd-replaced", timeout=10000)
            assert mine.text_content("#upd-restart") == "Close and finish"
            assert "restart" not in fake.calls[calls:]
            listed = mine.text_content("#upd-replaced")
            assert "470 files of NitroLearn's that you had changed were replaced." in listed
            assert "/n/.tmp/update/replaced/1.0.0" in listed
            assert mine.locator("#upd-replaced li.mono").count() == 10
            assert mine.text_content("#upd-replaced-more") == "and 460 more"
            assert "part_009.py" in listed and "part_010.py" not in listed
            follows = "$('#upd-restart').compareDocumentPosition($('#upd-replaced'))"
            assert mine.evaluate(f"!!({follows} & Node.DOCUMENT_POSITION_FOLLOWING)"), (
                "the button comes first"
            )
            box, size = mine.locator("#upd-restart").bounding_box(), mine.viewport_size
            assert box is not None and size is not None
            assert box["y"] >= 0 and box["y"] + box["height"] <= size["height"], "in sight"
            mine.click("#upd-restart")
            mine.wait_for_selector("#upd-restart[disabled] >> text=Closing…")

            # Closed, and the installer did not finish: the next start says so in both places.
            fake.states = [{**done_state(installer="later"), "text": "", "unfinished": True}]
            again = opened(browser, api, errors)
            again.wait_for_selector("#news-unfinished")
            says = (
                "The update to 1.1.0 is not finished: its installer still has to run. "
                "Bots can't train until then."
            )
            assert says in again.text_content("#news-unfinished")
            assert again.locator(".toast").count() == 0 and again.locator("#news-update").count() == 0
            again.click(".nav [data-go=prefs]")
            assert says in again.text_content("#upd-said")
            assert again.text_content("#upd-said .tag") == "Not finished"
            assert again.text_content("#upd-restart") == "Close and finish"

            # A newer version can still be found; a check without one, or that fails, keeps the message.
            assert again.text_content("#upd-check") == "Check for updates"
            for found, line in (
                (answer("same"), answer("same")["line"]),
                ({"error": "GitHub could not be reached."}, "GitHub could not be reached."),
                (answer(busy="Wait until it is done."), "Wait until it is done."),
            ):
                fake.check = found
                again.click("#upd-check")
                again.wait_for_function("t => $('#upd-found')?.textContent.includes(t)", arg=line)
                assert says in again.text_content("#upd-said")
                assert again.text_content("#upd-restart") == "Close and finish"
            fake.check = answer(finish_on_close=True)
            again.click("#upd-check")
            again.click("#upd-now")
            assert again.locator("#upd-go").count() == 1
            again.click(".modal [data-close]")

            again.click(".nav [data-go=home]")
            assert says in again.text_content("#news-unfinished")
            calls = len(fake.calls)
            again.click("#news-finish")
            again.wait_for_selector("#news-finish[disabled] >> text=Closing…")
            assert fake.calls[calls:] == ["restart"]
        finally:
            browser.close()
    assert errors == []


def test_the_search_and_the_editing_section(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = quiet(Api(ROOT, tmp_path / "runs"))
    fake = Updates(api)
    opened_things: list[tuple[str, str]] = []
    api.open_folder = lambda name, which="bot": opened_things.append((name, which)) or {"opened": "x"}  # type: ignore[method-assign]
    api.build_rust = lambda: {"started": True, "files": []}  # type: ignore[method-assign]
    built = iter([{"state": "running", "text": "Compiling nitro_core\n", "next": 21}])
    api.build_state = lambda after=0: next(built, {"state": "done", "text": "", "next": 21})  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#finder-q")
            tab.keyboard.type("update")
            tab.wait_for_selector("#finder-list .finder-row >> text=Update NitroLearn")
            assert "looks for a new version" in tab.text_content("#finder-list")
            tab.click("#finder-list .finder-row >> text=Update NitroLearn")
            tab.wait_for_selector("#upd-now")
            assert fake.calls == ["check"], "the search's Update NitroLearn checks at once"

            editing = tab.locator("#editing")
            assert str(ROOT) in editing.text_content()
            assert "build tools" in editing.text_content() and ".md" not in editing.text_content()
            tab.click("#edit-open")
            tab.click("#edit-guide")
            tab.wait_for_function("document.querySelectorAll('.toast.bad').length === 0")
            assert opened_things[-2:] == [("", "code"), ("", "rewards-guide")]
            tab.click("#edit-rebuild")
            tab.wait_for_selector("#edit-build >> text=Built.", timeout=10000)
            assert "Compiling nitro_core" in tab.text_content("[data-tech=build-text]")
        finally:
            browser.close()
    assert errors == []


# ---------- the calls behind the section ----------
def test_the_update_calls_refuse_while_something_runs_and_report_what_the_update_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    api = Api(ROOT, runs)
    racer = make_bot(runs, "racer")
    (racer.root / bots.RUNNING).write_text(json.dumps({"pid": os.getpid(), "started": time.time()}))
    assert api.update_start() == {"error": "Stop training first: racer is training."}

    def failing(root: Path) -> update.Check:
        raise update.UpdateError("Could not check for updates: GitHub cannot be reached (offline).")

    monkeypatch.setattr(update, "check", failing)
    assert api.update_check() == {"error": "Could not check for updates: GitHub cannot be reached (offline)."}
    monkeypatch.setattr(
        update, "check", lambda root: update.Check("1.0.0", update.Release(**RELEASE), "newer", False, "")
    )
    assert api.update_check()["busy"] == "Stop training first: racer is training."
    (racer.root / bots.RUNNING).unlink()

    converting = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        api._jobs._jobs[(".convert", "convert")] = Job(
            ".convert", "convert", [], tmp_path / CONSOLE, converting
        )
        assert "the replay conversion" in api.update_start()["error"]
    finally:
        converting.kill()
        converting.wait()

    started: list[list[str]] = []

    def start(bot: str, kind: str, args: list[str], folder: Path) -> Job:
        started.append(args)
        result = Path(args[args.index("--result") + 1])
        data = {"old": "1.0.0", "new": "1.1.0", "how": "files", "installer": "done", "replaced": []}
        code = "import pathlib; print('Updated'); "
        code += f"pathlib.Path({str(result)!r}).write_text({json.dumps(data)!r})"
        with (folder / CONSOLE).open("ab") as out:
            process = subprocess.Popen([sys.executable, "-c", code], stdout=out, stderr=subprocess.STDOUT)
        job = Job(bot, kind, args, folder / CONSOLE, process)
        api._jobs._jobs[(bot, kind)] = job
        return job

    monkeypatch.setattr(api._jobs, "start", start)
    assert api.update_state() == {"state": "none", "text": "", "next": 0}
    folder = runs / ".dashboard" / "update"
    folder.mkdir(parents=True)
    (folder / RESULT).write_text(json.dumps({"old": "1.0.0", "new": "1.1.0", "installer": "later"}))
    monkeypatch.setattr(updating, "core_stale", lambda project: True)
    assert api.update_state()["unfinished"] is True, "closed before the installer ran: still to finish"
    monkeypatch.setattr(updating, "core_stale", lambda project: False)
    assert api.update_state()["state"] == "none", "finished by the installer: the core fits the code"
    assert updating.core_stale(ROOT) is False, "this folder's core was built from its code"
    assert api.update_start() == {"started": True}
    assert started[0][:3] == ["update", "--yes", "--runs"] and started[0][4:6] == [
        "--installer",
        "later" if update.WINDOWS else "now",
    ]
    for _ in range(200):
        state = api.update_state()
        if state["state"] != "running":
            break
        time.sleep(0.05)
    assert state["state"] == "done" and state["result"]["new"] == "1.1.0" and "Updated" in state["text"]
    assert (runs / ".dashboard" / "update" / RESULT).is_file()
    assert api.update_restart() == {"manual": "Close NitroLearn and open it again to use the new version."}, (
        "no window here: it only says what to do"
    )
    assert api._jobs.get(UPDATE, "update") is not None
