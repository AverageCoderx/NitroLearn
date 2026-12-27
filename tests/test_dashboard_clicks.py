"""From a click to its end: the page looks again soon after a click, so a quick end shows at
once, and slows down by itself; a packed bot says that it is being added; a deleted bot is gone at once."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import pack
from nitro.dashboard import bots
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot
from test_dashboard_home import opened


def running(folder: Any, on: bool) -> None:
    """The bot trains (in this process) or has stopped."""
    marker = folder.root / bots.RUNNING
    if on:
        import os

        marker.write_text(json.dumps({"pid": os.getpid(), "started": time.time() - 60}), encoding="utf-8")
    else:
        marker.unlink()


def test_a_stop_and_a_tools_end_show_soon_and_slow_looks_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "shown", saves=1)
    running(folder, True)
    monkeypatch.setattr(bots, "_is_python", lambda pid: True)
    api = Api(ROOT, runs)
    errors: list[str] = []
    ended = {"at": 0.0}

    def tool_state(name: str, kind: str) -> dict[str, Any]:
        if not ended["at"]:
            return {"state": "none"}
        if time.time() < ended["at"]:
            return {"state": "running", "command": "x", "seconds": 0, "tail": ""}
        return {"state": "failed", "command": "x", "seconds": 1, "tail": "", "why": "said so"}

    def tool_start(name: str, kind: str, options: dict[str, Any]) -> dict[str, Any]:
        ended["at"] = time.time() + 0.5
        return {"started": True, "command": "x"}

    monkeypatch.setattr(api, "tool_state", tool_state)
    monkeypatch.setattr(api, "tool_start", tool_start)
    sync_api = playwright_or_skip()
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#main [data-bot=shown] >> nth=0")
            tab.wait_for_selector("#bh-stop")
            tab.click("#bh-stop")
            threading.Timer(0.5, running, (folder, False)).start()
            tab.wait_for_function(
                "S.data.status === 'stopped'", timeout=2500
            )  # the usual look comes every 5 s
            tab.evaluate("void openTool('settings')")
            tab.click("[data-act=tool-go]")
            tab.wait_for_selector("#modal >> text=said so", timeout=2000)
            took = """async since => { const at = performance.now(); await lookAgain(at - since);
                return performance.now() - at; }"""
            soon, later, late = (tab.evaluate(took, since) for since in (0, 5000, 30000))
            slow = took.replace("at - since", "at, 400")
            assert tab.evaluate(slow, 0) >= 1200, "three times as long as the last look took"
            assert soon < 600 and 650 < later < 1500 and late > 1900
            tab.evaluate("Object.defineProperty(document, 'hidden', { get: () => true })")
            assert tab.evaluate(took, 0) > 1900, "a hidden window looks as seldom as before"
        finally:
            browser.close()
    assert errors == []


def test_many_bots_on_a_slow_pc_are_not_read_again_and_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each wait is told how long the look before it took (`lookAgain` waits three times that)."""
    runs = tmp_path / "runs"
    folder = make_bot(runs, "shown", saves=1)
    running(folder, True)
    monkeypatch.setattr(bots, "_is_python", lambda pid: True)
    api = Api(ROOT, runs)
    errors: list[str] = []
    sync_api = playwright_or_skip()
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.click("#main [data-bot=shown] >> nth=0")
            tab.wait_for_selector("#bh-stop")
            tab.evaluate("""() => { const plain = loadHome, wait = lookAgain; window.__took = [];
                loadHome = async () => { await plain(); await new Promise(r => setTimeout(r, 400)); };
                lookAgain = (since, took) => { window.__took.push(took); return wait(since, took); }; }""")
            tab.click("#bh-stop")
            threading.Timer(0.5, running, (folder, False)).start()
            tab.wait_for_function("S.data.status === 'stopped'", timeout=9000)
            took = tab.evaluate("window.__took")
        finally:
            browser.close()
    assert took[0] == 0 and len(took) >= 2 and all(t >= 400 for t in took[1:])
    assert errors == []


@pytest.mark.parametrize("slow", [False, True])
def test_a_packed_bot_says_that_it_is_being_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow: bool
) -> None:
    source = make_bot(tmp_path / "other", "packed", saves=1)
    archive, _ = pack.pack(source.root, tmp_path / "packed.nitropack.zip")
    api = Api(ROOT, tmp_path / "runs")
    monkeypatch.setattr(api, "choose_pack", lambda: {"path": str(archive)})
    unpack = pack.unpack

    def unpacked(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.8 if slow else 0)
        return unpack(*args, **kwargs)

    monkeypatch.setattr(pack, "unpack", unpacked)
    errors: list[str] = []
    sync_api = playwright_or_skip()
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            tab.evaluate(
                "() => { window.__said = 0; const m = modal; modal = h => { window.__said++; m(h); }; }"
            )
            tab.evaluate("void unpackBot('')")
            if slow:
                tab.wait_for_selector("#modal [role=status] >> text=into your bots folder", timeout=700)
            tab.wait_for_function("S.data && S.data.name === 'packed'")
            assert tab.evaluate("[$('#modal').hidden, window.__said]") == [True, int(slow)]
        finally:
            browser.close()
    assert errors == []


def test_asking_for_a_packed_bots_file(tmp_path: Path) -> None:
    pytest.importorskip("webview")
    api = Api(ROOT, tmp_path / "runs")
    assert "error" in api.choose_pack()
    for chosen, said in (
        (None, {"cancelled": True}),
        (["C:/a.nitropack.zip"], {"path": "C:/a.nitropack.zip"}),
    ):
        api._window = SimpleNamespace(create_file_dialog=lambda *a, chosen=chosen, **k: chosen)
        assert api.choose_pack() == said


def test_a_deleted_bot_is_gone_before_its_files_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    api = Api(ROOT, runs)
    go, emptied, remove = threading.Event(), threading.Event(), shutil.rmtree

    def rmtree(path: Path, ignore_errors: bool = False) -> None:
        assert go.wait(10)
        remove(path, ignore_errors)
        emptied.set()

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    assert api.delete_for_good([api.delete_bot("shown")["entry"]]) == {"gone": 1}
    assert api.home()["bots"] == [] and len(list((runs / ".dashboard").glob("deleted-*"))) == 1
    make_bot(runs, "shown", saves=2)  # its name is free at once
    go.set()
    assert emptied.wait(10)
    assert not list((runs / ".dashboard").glob("deleted-*"))
    assert [bot["saves"] for bot in api.home()["bots"]] == [2]
