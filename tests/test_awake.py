"""Keeping this PC awake while a bot trains (nitro.awake): off until chosen, when the dashboard asks, the
trainer following the switch, and the window and the switch. Windows' own calls are answered here, so this
runs on any system."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import awake, winprocess
from nitro.dashboard import jobs
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import ROOT, make_bot
from test_dashboard_home import mark_running, opened, quiet
from test_winprocess import KEEP, RELEASE, FakeWindows, choose, until

NOW = 1_800_000_000.0
DAY = 24 * 3600


class Windows:
    """powrprof and kernel32, as awake.py uses them, with a power plan of these sleep-after times."""

    def __init__(self, plugged_in: int = 0, on_battery: int = 0, fails: bool = False):
        self.times = {"ac": plugged_in, "dc": on_battery}
        self.fails = fails
        self.freed = 0
        self.PowerReadACValueIndex = lambda *given: self._read("ac", *given)
        self.PowerReadDCValueIndex = lambda *given: self._read("dc", *given)

    def PowerGetActiveScheme(self, _key: None, plan: Any) -> int:
        plan._obj.value = 1234
        return 5 if self.fails else 0

    def _read(self, power: str, _key: None, plan: Any, group: Any, after: Any, seconds: Any) -> int:
        assert plan.value == 1234
        assert bytes(group._obj) == awake._SLEEP_GROUP.bytes_le
        assert bytes(after._obj) == awake._SLEEP_AFTER.bytes_le
        seconds._obj.value = self.times[power]
        return 0

    def LocalFree(self, _plan: Any) -> None:
        self.freed += 1


def on_windows(monkeypatch: pytest.MonkeyPatch, windows: Any) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(winprocess, "_library", lambda name: windows)


@pytest.mark.parametrize(
    ("windows", "sleeps"),
    [
        (Windows(plugged_in=1800), True),
        (Windows(on_battery=600), False),
        (Windows(), False),
        (Windows(plugged_in=1800, fails=True), None),
    ],
    ids=["plugged in", "only on battery", "never", "unreadable"],
)
def test_the_power_plan_says_whether_the_pc_sleeps_by_itself(
    monkeypatch: pytest.MonkeyPatch, windows: Windows, sleeps: bool | None
) -> None:
    on_windows(monkeypatch, windows)
    assert awake.sleeps_by_itself() is sleeps
    assert windows.freed == (0 if windows.fails else 1), "the plan Windows handed out is given back"
    assert awake.should_ask({}, NOW) is (sleeps is True), "asked only on a PC that would sleep"


def test_it_asks_until_the_user_chose_and_at_most_once_a_day(monkeypatch: pytest.MonkeyPatch) -> None:
    on_windows(monkeypatch, Windows(plugged_in=1800))
    assert awake.should_ask({"theme": "dark"}, NOW)
    assert not awake.should_ask({awake.ASKED: NOW - DAY + 60}, NOW), "Not now, less than a day ago"
    assert awake.should_ask({awake.ASKED: NOW - DAY}, NOW)
    assert not awake.should_ask({awake.PREF: True}, NOW), "Keep awake"
    assert not awake.should_ask({awake.PREF: False}, NOW), "Don't ask again, or switched off"


def test_no_asking_where_it_cannot_keep_the_pc_awake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(awake, "sleeps_by_itself", lambda: True)
    assert not awake.available() and not awake.should_ask({}, NOW)


def test_a_trainer_follows_the_switch_until_it_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    windows = FakeWindows()
    on_windows(monkeypatch, windows)
    monkeypatch.setattr(winprocess, "_POWER_CHECK_SECONDS", 0.01)
    prefs = tmp_path / "prefs.json"
    monkeypatch.setenv(winprocess.AWAKE_PREFS, str(prefs))

    def flags() -> list[int]:
        return [state for state, _ in windows.awake]

    with winprocess.while_training():
        time.sleep(0.1)
        assert flags() == [], "nothing is asked of Windows until the user turns it on"
        choose(prefs, True)
        until(lambda: flags() == [KEEP])
        choose(prefs, False)
        until(lambda: flags() == [KEEP, RELEASE])
        choose(prefs, True)
        until(lambda: flags() == [KEEP, RELEASE, KEEP])
        windows.mains = 0  # on battery it may sleep, whatever the switch says
        until(lambda: flags() == [KEEP, RELEASE, KEEP, RELEASE])
    assert "nitro-keep-awake" not in {thread.name for thread in threading.enumerate()}


@pytest.mark.parametrize("text", [None, "", "{", "[]", '{"theme": "dark"}', '{"keep_awake": "yes"}'])
def test_off_without_a_clear_yes(tmp_path: Path, text: str | None) -> None:
    if text is not None:
        (tmp_path / "prefs.json").write_text(text, encoding="utf-8")
    assert not awake.wanted(tmp_path / "prefs.json")


def test_every_trainer_the_app_starts_is_told_where_the_switch_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its Start, a restart after Apply and one after the PC restarted all go through `spawn`."""
    given: list[dict[str, str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **options: given.append(options["env"]))
    api = Api(ROOT, tmp_path / "runs")
    api.set_pref(awake.PREF, True)
    monkeypatch.chdir(tmp_path)
    jobs.spawn(["resume", "racer"], Path("runs") / "racer", tmp_path)
    monkeypatch.chdir(ROOT)  # the trainer's own folder may be another one
    assert awake.wanted(Path(given[0][winprocess.AWAKE_PREFS]))


# ---------- the page ----------
class Started(Api):
    """An Api whose Start trains at once, on a PC that goes to sleep by itself."""

    def start(self, name: str) -> dict[str, Any]:
        mark_running(RunFolder(self._runs / name))
        return {"started": True}


def test_the_window_asks_once_a_bot_trains_and_keeps_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(awake, "available", lambda: True)
    monkeypatch.setattr(awake, "sleeps_by_itself", lambda: True)
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    api = quiet(Started(ROOT, runs))
    api.job = lambda name, kind: {"state": "running"}  # type: ignore[method-assign]
    errors: list[str] = []

    def start() -> None:
        (runs / "racer" / "running.json").unlink(missing_ok=True)
        tab.evaluate("loadHome().then(() => { garageAct('start', 'racer'); return loadHome(); })")

    def kept(true: Callable[[dict[str, Any]], bool]) -> None:
        end = time.monotonic() + 10
        while not true(api.home()["prefs"]):
            assert time.monotonic() < end, "the answer was not kept"
            tab.wait_for_timeout(20)  # the page's calls are answered meanwhile

    def answers() -> None:
        tab.wait_for_selector("#modal:not([hidden]) >> text=Keep this PC awake?")

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            start()
            answers()
            words = tab.text_content("#modal .modal")
            assert "only while a bot trains" in words and "screen may still turn off" in words
            assert "it is plugged in" in words
            assert "on battery or with a laptop's lid closed it sleeps as usual" in words
            assert tab.locator("#modal .foot button").all_text_contents() == [
                *("Don't ask again", "Not now", "Keep awake"),
            ]
            for key in ("Space", "Enter"):  # pressed for the page just as the window opened
                tab.keyboard.press(key)
                tab.wait_for_selector("#modal", state="hidden")
                tab.wait_for_timeout(300)
                assert awake.PREF not in api.home()["prefs"], "off, and not chosen yet"
                api.set_pref(awake.ASKED, time.time() - DAY)
                start()
                answers()
            tab.click("#modal >> text=Not now")
            kept(lambda prefs: time.time() - prefs[awake.ASKED] < 60)
            assert awake.PREF not in api.home()["prefs"], "off, and not chosen yet"
            start()
            tab.wait_for_timeout(2600)
            assert tab.locator("#modal").is_hidden(), "not twice in a day"

            api.set_pref(awake.ASKED, time.time() - DAY)
            start()
            answers()
            tab.click("#modal >> text=Keep awake")
            kept(lambda prefs: prefs.get(awake.PREF) is True)

            tab.click(".nav [data-go=prefs]")
            assert tab.is_checked("#keep-awake")
            tab.click("#keep-awake")
            kept(lambda prefs: prefs.get(awake.PREF) is False)

            assert not tab.is_checked("#keep-awake")
            (runs / ".dashboard" / "prefs.json").write_text("{}", encoding="utf-8")  # a user not asked yet
            tab.click(".nav [data-go=home]")
            start()
            answers()
            tab.click("#modal >> text=Don't ask again")
            kept(lambda prefs: prefs.get(awake.PREF) is False)
        finally:
            browser.close()
    assert errors == []


def test_no_window_and_no_switch_where_it_does_not_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(awake, "available", lambda: False)
    runs = tmp_path / "runs"
    make_bot(runs, "racer", saves=1)
    api, errors, calls = quiet(Started(ROOT, runs)), list[str](), list[str]()
    api.job = lambda name, kind: {"state": "running"}  # type: ignore[method-assign]
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, calls)
            tab.evaluate("garageAct('start', 'racer'), loadHome()")
            tab.wait_for_timeout(2600)
            assert "job" in calls and "ask_awake" not in calls and tab.locator("#modal").is_hidden()
            tab.click(".nav [data-go=prefs]")
            tab.wait_for_selector("#upd-box > *")
            assert tab.locator("#keep-awake").count() == 0
        finally:
            browser.close()
    assert errors == []


def test_the_window_waits_while_the_user_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(awake, "available", lambda: True)
    monkeypatch.setattr(awake, "sleeps_by_itself", lambda: True)
    runs = tmp_path / "runs"
    mark_running(make_bot(runs, "racer", saves=1))
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, quiet(Api(ROOT, runs)), errors)
            tab.evaluate("document.body.insertAdjacentHTML('beforeend', '<input id=typing>')")
            tab.focus("#typing")
            tab.evaluate("void askAwake()")
            tab.keyboard.type("my words")
            tab.wait_for_timeout(1300)
            assert tab.locator("#modal").is_hidden()
            tab.evaluate("document.querySelector('#typing').blur()")
            tab.wait_for_selector("#modal:not([hidden]) >> text=Keep this PC awake?")
        finally:
            browser.close()
    assert errors == []


@pytest.mark.parametrize("words", ["sleep", "overnight", "battery", "lid"])
def test_the_search_box_finds_the_handbooks_page(tmp_path: Path, words: str) -> None:
    sync_api = playwright_or_skip()
    errors: list[str] = []
    make_bot(tmp_path / "runs", "racer")
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, quiet(Api(ROOT, tmp_path / "runs")), errors)
            tab.wait_for_function("S.helpIndex && S.helpIndex.length > 0")
            found = tab.evaluate("w => helpResults(w).map(e => e.label + '|' + e.hint)", words)
            assert any("Training overnight or on a laptop" in f for f in found[:3]), found
        finally:
            browser.close()
    assert errors == []
