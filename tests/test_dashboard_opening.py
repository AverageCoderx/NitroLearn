"""The page asks Python only once Python can answer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from browser import open_chromium, playwright_or_skip
from nitro.dashboard import app
from nitro.dashboard.api import Api
from test_dashboard import ROOT, make_bot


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
