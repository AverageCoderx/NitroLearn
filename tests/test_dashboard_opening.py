"""The dashboard opens without waiting for what can be done meanwhile: its command alone is read, the page
is put together while the window is made, and the page asks Python only once Python can answer."""

from __future__ import annotations

import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import cli, update
from nitro.dashboard import app, winapp
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot

# ---- the command


def test_the_dashboards_command_is_read_as_the_whole_command_line_reads_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    whole, alone = cli.build_parser(), cli.build_parser(dashboard_only=True)
    for words in ([], ["--runs", "x y"], ["--debug"]):
        assert whole.parse_args(["dashboard", *words]) == alone.parse_args(["dashboard", *words])
    said = []
    for parser in (whole, alone):
        with pytest.raises(SystemExit):
            parser.parse_args(["dashboard", "--runz", "x"])
        said.append(capsys.readouterr().err.splitlines()[-1])
    assert said[0] == said[1] and "--runz" in said[0]


# ---- the page, made while the window is


class FakeEvent(list[Any]):
    def __iadd__(self, hook: Any) -> FakeEvent:  # type: ignore[misc]
        self.append(hook)
        return self

    def fire(self) -> None:
        for hook in list(self):
            hook()


class Window:
    """As pywebview's: `before_show` when the browser part begins to start, `html` read when it is ready."""

    def __init__(self, html: str) -> None:
        self.html = html
        self.events = types.SimpleNamespace(before_show=FakeEvent(), loaded=FakeEvent())
        self.given: list[str] = []
        self.destroyed = False

    def load_html(self, html: str) -> None:
        self.given.append(html)

    def destroy(self) -> None:
        self.destroyed = True


def fake_webview(windows: list[Window], start: Any) -> Any:
    module = types.ModuleType("webview")

    def create_window(title: str, html: str = "", **_: Any) -> Window:
        windows.append(Window(html))
        return windows[-1]

    module.create_window = create_window  # type: ignore[attr-defined]
    module.start = lambda **_: start(windows[-1])  # type: ignore[attr-defined]
    return module


def test_the_page_is_made_while_the_window_is(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    windows: list[Window] = []
    asked = threading.Event()
    order: list[str] = []
    real = app.page

    def page(api: Api) -> str:
        order.append("page begun")
        assert asked.wait(30), "the window waited for the page"
        return real(api)

    shown: list[str] = []

    def start(window: Window) -> None:
        order.append("window made")
        window.events.before_show.fire()
        order.append("window shown")
        asked.set()
        shown.append(window.html)
        window.events.loaded.fire()

    monkeypatch.setattr(app, "page", page)
    monkeypatch.setitem(sys.modules, "webview", fake_webview(windows, start))
    make_bot(tmp_path / "runs", "shown", saves=1)
    assert app.run(ROOT, tmp_path / "runs") == 0
    assert order.index("window made") < order.index("page begun"), "it does not hold up the making of it"
    assert order.count("page begun") == 1
    assert '"name":"shown"' in shown[0] and shown[0].rstrip().endswith("</html>")
    assert isinstance(windows[0], Window) and windows[0].given == [], "asked for once, not loaded again"


def test_a_pywebview_that_does_not_ask_for_the_page_is_given_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    windows: list[Window] = []

    def start(window: Window) -> None:
        window.events.loaded.fire()  # an empty window
        window.events.loaded.fire()  # and the page in it

    monkeypatch.setitem(sys.modules, "webview", fake_webview(windows, start))
    assert app.run(ROOT, tmp_path / "runs") == 0
    assert len(windows[0].given) == 1 and "NitroLearn" in windows[0].given[0]


def test_a_page_that_cannot_be_made_closes_the_window_and_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    windows: list[Window] = []

    def page(api: Api) -> str:
        raise RuntimeError("no page")

    def start(window: Window) -> None:
        assert window.html == ""
        window.events.loaded.fire()

    monkeypatch.setattr(app, "page", page)
    monkeypatch.setitem(sys.modules, "webview", fake_webview(windows, start))
    with pytest.raises(RuntimeError, match="no page"):
        app.run(ROOT, tmp_path / "runs")
    assert windows[0].destroyed
    again = winapp.claim(tmp_path / "runs")
    assert again is not None, "the next start is not told that it is open"
    again.release()


def test_the_page_asks_python_only_once_it_can_answer(tmp_path: Path) -> None:
    """pywebview puts `pywebview.api` there empty and fills it a moment later. A page that asked in between
    said the bots folder cannot be read, until its next refresh, and went without its other fonts."""
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    make_bot(runs, "shown", saves=1)
    api = Api(ROOT, runs)
    calls: list[str] = []

    def answer(method: str, args: list[Any]) -> Any:
        calls.append(method)
        return getattr(api, method)(*args)

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.expose_function("__py", answer)
            tab.goto("about:blank")
            tab.set_content(app.page(api))
            tab.evaluate("window.pywebview = { api: {} }")
            tab.wait_for_timeout(300)  # the page looks every 50 ms
            assert calls == [] and tab.locator("#g-error").count() == 0
            names = [n for n in dir(api) if not n.startswith("_") and callable(getattr(api, n))]
            tab.evaluate(
                "names => { names.forEach(n => { window.pywebview.api[n] = (...a) => window.__py(n, a); });"
                " window.dispatchEvent(new CustomEvent('pywebviewready')); }",
                names,
            )
            tab.wait_for_function("document.styleSheets.length > 1", timeout=4000)  # the late fonts
            assert {"home", "garage", "late_fonts", "guide_index"} <= set(calls)
            assert tab.locator("#g-error").count() == 0
        finally:
            browser.close()


# ---- after an update


def test_an_update_prepares_the_new_code(tmp_path: Path) -> None:
    code = tmp_path / "python" / "nitro"
    code.mkdir(parents=True)
    (code / "fine.py").write_text("x = 1\n", encoding="utf-8")
    (code / "broken.py").write_text("x = = 1\n", encoding="utf-8")
    update.compile_code(tmp_path)
    assert [p.name.split(".")[0] for p in (code / "__pycache__").iterdir()] == ["fine"]
    update.compile_code(tmp_path / "nowhere")


def test_the_update_command_prepares_the_code_it_moved_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    found = types.SimpleNamespace(
        state="newer",
        line="",
        blocked="",
        release=types.SimpleNamespace(notes="", tag="t", version="2"),
    )
    steps: list[str] = []
    monkeypatch.setattr(update, "check", lambda *_: found)
    monkeypatch.setattr(update, "busy", lambda runs: "")
    monkeypatch.setattr(update, "compile_code", lambda root: steps.append("prepared"))

    def apply(*_: Any, **__: Any) -> update.Done:
        steps.append("moved")
        return update.Done("1", "2", "git")

    monkeypatch.setattr(update, "apply", apply)
    assert update.command(tmp_path, tmp_path, yes=True, installer="later", say=lambda _: None) == 0
    assert steps == ["moved", "prepared"]


def test_an_update_that_cannot_prepare_the_code_is_no_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "python" / "nitro").mkdir(parents=True)

    def slow(*_: Any, **__: Any) -> None:
        raise subprocess.TimeoutExpired("python", 120)

    monkeypatch.setattr(subprocess, "run", slow)
    update.compile_code(tmp_path)
