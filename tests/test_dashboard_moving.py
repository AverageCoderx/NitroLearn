"""Moving around the dashboard is quick: what is the same for every bot is sent once, a page shows before the
bots are read again, only the charts near the window follow the training, and a minimized window rests."""

from __future__ import annotations

import contextlib
import json
import threading
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.dashboard import rewards, setting_texts, winapp
from nitro.dashboard.api import Api
from nitro.dashboard.app import page
from test_dashboard import ROOT, TINY, items, make_bot
from test_dashboard_charts import BASE, every_column, some_metrics


def write_rows(file: Path, rows: int) -> None:
    """A metrics file of a long training."""
    columns = ["agent_steps", "iteration", "steps_per_second", "reward_per_step", "touches_per_minute"]
    lines = [",".join(columns), *(f"{i * 1000},{i},41000,{i / 100},1.5" for i in range(1, rows + 1))]
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")


@contextlib.contextmanager
def opened(api: Api, asked: list[tuple[str, list[Any]]]) -> Iterator[Any]:
    """The dashboard's page in a browser; `asked` gets each call it makes."""
    sync_api = playwright_or_skip()

    def py(method: str, args: list[Any]) -> Any:
        asked.append((method, args))
        return getattr(api, method)(*args)

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1300, "height": 900})
            errors: list[str] = []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", py)
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => async (...a) => {"
                " if (window.__hold === m) await new Promise(r => { window.__go = r; });"
                " return window.__py(m, a); }});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.wait_for_function("S.setBase && S.garage")
            yield tab
            assert errors == []
        finally:
            browser.close()


def test_what_is_the_same_for_every_bot_is_left_out_and_put_back_whole(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "new")
    make_bot(runs, "saved", TINY.replace("3e-4", "1.0"), saves=2)
    api = Api(ROOT, runs)
    base = api.settings_base()
    for name in ("new", "saved"):
        whole, slim = api.bot(name), api.bot(name, {"settings_base": base["digest"]})
        assert slim.pop("slim") and slim["digests"] == whole["digests"]
        assert len(json.dumps(slim)) * 8 < len(json.dumps(whole))
        put_back = {path: {**base["items"][path], **item} for path, item in items(slim["settings"]).items()}
        assert json.dumps(put_back, sort_keys=True) == json.dumps(items(whole["settings"]), sort_keys=True)
        same = api.bot(name, {"settings_base": base["digest"], **whole["digests"]})
        assert same["same"] == ["settings"] and "settings" not in same
        assert "slim" not in api.bot(name, {"settings_base": "of another version"})


def test_a_setting_equal_in_python_but_not_on_the_page_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    known = {"a.b": {"path": "a.b", "value": 1, "options": [1, 2], "help": "h"}}
    monkeypatch.setattr(setting_texts, "base", lambda: ("d", known))

    def sent(**item: Any) -> dict[str, Any]:
        out = {"settings": [{"path": "a", "items": [{"path": "a.b", **item}], "sections": []}]}
        found: dict[str, Any] = setting_texts.without_known(out, {"settings_base": "d"})["settings"][0]
        return dict(found["items"][0])

    assert sent(value=1, options=[1, 2], help="h") == {"path": "a.b"}
    assert sent(value=True, options=[1.0, 2], help="h") == {"path": "a.b", "value": True, "options": [1.0, 2]}
    lacks = {"value": 1, "options": [1, 2]}
    assert sent(**lacks) == {"path": "a.b", **lacks}, "one without its help is sent as it is"


def test_a_bot_that_cannot_be_read_says_so_on_its_first_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "b")
    api = Api(ROOT, runs)
    digests = api.bot("b")["digests"]

    def broken(name: str) -> dict[str, Any]:
        raise LookupError(name)

    monkeypatch.setattr(api, "_bot", broken)
    assert api.bot("b", {"settings_base": "x"})["name"] == "b", "its page still opens"
    assert set(api.bot("b", {"settings_base": "x", **digests})) == {"error"}, (
        "an open page keeps what it shows"
    )


def test_resources_lists_each_reward_without_its_form(tmp_path: Path) -> None:
    listed = Api(ROOT, tmp_path).resources()["rewards"]
    whole = rewards.catalog()
    assert [r["about"] for r in listed] == [r["about"] for r in whole]
    assert len(json.dumps(listed)) * 8 < len(json.dumps(whole))


def test_a_page_shows_at_once_and_a_bot_opens_with_its_settings_whole(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("b", "c"):
        write_rows(make_bot(runs, name).metrics, 300)
    api = Api(ROOT, runs)
    asked: list[tuple[str, list[Any]]] = []
    with opened(api, asked) as tab:
        tab.evaluate("window.__hold = 'home'")
        for view, heading in (("resources", "Resources"), ("prefs", "App settings"), ("home", "Your bots")):
            tab.click(f".nav [data-go={view}]")
            assert heading.lower() in tab.inner_text("#main").lower(), "shown while the bots are still read"
        make_bot(runs, "late")
        tab.evaluate("window.__hold = ''; window.__go()")
        tab.wait_for_selector("#main [data-bot=late]")
        open_bot(tab, "b")
        tab.wait_for_selector("#telemetry .chart")
        rows = "Object.fromEntries(settingItems().map(i => [i.path, i]))"
        shown = tab.evaluate(rows)
        tab.evaluate("async () => { S.data = await call('bot', 'b'); }")  # all of it, as sent before
        whole = tab.evaluate(rows)
        assert len(whole) > 150 and shown == whole
        tab.wait_for_function("(chPoints('reward_per_step') || []).length > 0")
        asked.clear()
        open_bot(tab, "c")
        tab.wait_for_function("S.bot === 'c' && (chPoints('reward_per_step') || []).length > 0")
        charts = [args for method, args in asked if method == "bot_charts"]
        assert len(charts) == 1 and "reward_per_step" in charts[0][2], "the list and the points in one answer"


def test_a_minimized_window_reads_no_bots_until_it_is_back(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "b")
    asked: list[tuple[str, list[Any]]] = []
    with opened(Api(ROOT, runs), asked) as tab:
        tab.wait_for_timeout(300)
        tab.evaluate("windowAway(true)")
        asked.clear()
        tab.wait_for_timeout(5600)
        assert not [method for method, _ in asked if method in ("home", "garage", "bot")]
        make_bot(runs, "late")
        tab.evaluate("windowAway(false)")
        tab.wait_for_selector("#main [data-bot=late]", timeout=3000)
        tab.evaluate("windowAway(true)")
        tab.mouse.move(300, 300)
        assert tab.evaluate("S.away") is False, "a page in use never rests"


def test_the_window_tells_the_page_when_it_is_minimized(tmp_path: Path) -> None:
    told: list[str] = []
    came = threading.Semaphore(0)

    class Event:
        def __iadd__(self, hook: Any) -> Event:
            self.hook = hook
            return self

    def evaluate_js(script: str) -> None:
        told.append(script)
        came.release()

    events = types.SimpleNamespace(minimized=Event(), restored=Event(), maximized=Event())
    instance = winapp.claim(tmp_path)
    assert instance is not None
    try:
        winapp.dress(types.SimpleNamespace(events=events, evaluate_js=evaluate_js), instance)
        for event in (events.minimized, events.restored, events.minimized, events.maximized):
            event.hook()
            assert came.acquire(timeout=5)
        assert told == [f"windowAway({away})" for away in ("true", "false", "true", "false")]
    finally:
        instance.release()


def test_only_charts_near_the_window_follow_the_training_and_the_others_when_scrolled_to(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "b")
    columns = [c for c in every_column() if c not in BASE]
    some_metrics(folder, columns, 30)
    asked: list[tuple[str, list[Any]]] = []
    with opened(Api(ROOT, runs), asked) as tab:
        tab.set_viewport_size({"width": 700, "height": 300})
        open_bot(tab, "b")
        tab.wait_for_selector("#telemetry .chart")
        tab.evaluate(
            "() => { chSave({open: [YOURS, ...S.ch.data.folders.map(f => f.id)]}); fillTelemetry();"
            " return loadCharts(); }"
        )
        ends = "[...document.querySelectorAll('#telemetry [data-x1]')].map(e => e.textContent)"
        tab.wait_for_function(f"!chLate.size && {ends}.length > 8 && {ends}.filter(Boolean).length > 8")
        tab.evaluate("document.querySelector('#telemetry .chart').scrollIntoView()")
        before = tab.evaluate(ends)
        some_metrics(folder, columns, 90)
        asked.clear()
        tab.evaluate("loadCharts()")
        ids = next(args[2] for method, args in asked if method == "bot_charts")
        assert 0 < len(ids) < len(before)
        now = tab.evaluate(ends)
        last = max(i for i, end in enumerate(before) if end)
        assert now[0] != before[0] and now[last] == before[last]
        tab.evaluate(f"document.querySelectorAll('#telemetry .chart')[{last}].scrollIntoView()")
        tab.wait_for_function(f"{ends}[{last}] === '{now[0]}'")
