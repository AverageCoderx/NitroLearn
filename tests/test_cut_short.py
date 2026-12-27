"""A PC that is switched off, falls asleep or runs on its battery while bots train: what the owner is told,
and the one press that carries on with what was cut short."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import pc_state, problems
from nitro.dashboard import bots, watchouts
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import make_bot
from test_dashboard_look import opened

ROOT = Path(__file__).resolve().parents[1]


def cut_off(folder: RunFolder, started: float) -> None:
    """As a trainer leaves its folder when the PC goes off: its marker stays, no ending."""
    marker = {"pid": 2**22 + 5, "started": started, "bot": folder.root.name}
    (folder.root / bots.RUNNING).write_text(json.dumps(marker), encoding="utf-8")


def test_carrying_on_starts_the_bots_named_and_only_a_tick_changes_their_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runs = tmp_path / "Bots von Jörg"
    folders = [make_bot(runs, name) for name in ("one", "two", "three")]
    api = Api(ROOT, runs)
    asked: list[str] = []

    def start(name: str) -> dict[str, Any]:
        asked.append(name)
        return {"error": "The disk is full", "actions": []} if name == "two" else {"started": True}

    monkeypatch.setattr(api, "start", start)
    before = [f.settings.read_text(encoding="utf-8") for f in folders]
    out = api.carry_on_bots(["one", "two"])
    assert out["started"] == ["one"] and out["failed"][0]["bot"] == "two" and asked == ["one", "two"]
    assert [f.settings.read_text(encoding="utf-8") for f in folders] == before
    api.carry_on_bots(["one"], True)
    assert [f.load_settings().run.auto_restart for f in folders] == [True, False, False]


def test_the_bots_page_offers_it_once(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    for name in ("Flicker", "Raze-2", "asked-to-stop", "long-ago"):
        make_bot(runs, name, saves=1)
    for name in ("Flicker", "Raze-2"):
        cut_off(RunFolder(runs / name), time.time() - 3600)
    cut_off(RunFolder(runs / "long-ago"), time.time() - 9 * 86400)
    api = Api(ROOT, runs)
    asked: list[Any] = []

    def carry_on(names: list[str], by_itself: bool = False) -> dict[str, Any]:
        asked.append((sorted(names), by_itself))
        return {"started": names, "failed": []}

    api.carry_on_bots = carry_on  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.wait_for_selector("#cut-short")
            said = tab.text_content("#cut-short")
            assert "Flicker" in said and "Raze-2" in said and "were training when the PC was switched" in said
            assert "asked-to-stop" not in said and "long-ago" not in said
            tab.check("#cut-next")
            tab.evaluate("drawGarage()")
            assert tab.is_checked("#cut-next"), "the page's own refresh keeps the tick"
            tab.click("[data-act=cut-go]")
            tab.wait_for_selector(".toast >> text=Starting")
            assert asked == [(["Flicker", "Raze-2"], True)]
            tab.click("[data-act=cut-leave]")
            tab.wait_for_selector("#cut-short", state="detached")
            tab.evaluate("refreshGarage()")
            tab.wait_for_timeout(300)
            assert not tab.is_visible("#cut-short"), "left stopped: not asked again"
        finally:
            browser.close()
    assert errors == []


def test_a_laptop_on_its_battery_is_said_while_a_bot_trains(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = make_bot(tmp_path / "runs", "one")
    monkeypatch.setattr(pc_state, "power", lambda: pc_state.Power(True, True, 48))
    assert watchouts.view(folder) == [], "nothing trains"
    monkeypatch.setattr(bots, "running", lambda folder: {"started": time.time()})
    said = watchouts.view(folder)
    assert said[0]["kind"] == "battery" and "48% left" in said[0]["text"]
    monkeypatch.setattr(pc_state, "power", lambda: pc_state.Power(True, False, 48))
    assert watchouts.view(folder) == []


def test_a_card_lost_while_the_pc_slept_has_a_button_to_carry_on() -> None:
    found = problems.from_words("CUDA error: unspecified launch failure", "one")
    assert "slept" in found.text and not problems.is_raw(found.text)
    assert found.actions[0] == {"do": "carry_on", "label": "Carry on", "bot": "one"}
    assert [a["do"] for a in problems.from_words("CUDA error: device lost").actions] == ["check_pc"]
