"""The Help page in the dashboard's window: the handbook opens and reads there (links between pages, to a
heading and to the web), the report for Discord is copied or shown, and a bot's Coach tab shows its plan and
hints."""

from __future__ import annotations

import json
from pathlib import Path

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.dashboard.api import Api
from test_coach import healthy
from test_dashboard import ROOT, TINY, make_bot
from test_dashboard_look import opened


def test_the_handbook_reads_in_the_window_and_the_report_is_scrubbed(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    folder = make_bot(runs, "coached", saves=1)
    rows = [healthy(i, 120) for i in range(120)]
    for row in rows[100:]:
        row["entropy"] = 0.04
    header = list(rows[0])
    folder.metrics.write_text(
        ",".join(header) + "\n" + "".join(",".join(str(r[c]) for c in header) + "\n" for r in rows),
        encoding="utf-8",
    )
    api = Api(ROOT, runs)
    opened_urls: list[str] = []
    api.open_url = lambda url: opened_urls.append(url) or {"opened": True}  # type: ignore[method-assign]
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            tab.click("#band .nav [data-go=help]")
            tab.wait_for_selector("#guide-reader h2 >> text=The NitroLearn handbook")
            titles = tab.locator(".guide-list .guide-nav").all_text_contents()
            assert titles[:4] == ["Ask for help", "The handbook", "Getting started", "Your first bot"]
            assert "The training coach" in titles and "Troubleshooting" in titles
            assert "Join the NitroLearn Discord server" in tab.text_content("#main"), "the support part stays"

            tab.click(".guide-list >> text=The training coach")
            tab.wait_for_selector("#guide-reader h3 >> text=The plan: four stages")
            assert tab.locator("#guide-reader ol li").count() == 4, "a numbered list"
            tab.click("#guide-reader [data-href='rewards.md']")
            tab.wait_for_selector("#guide-reader h2 >> text=Rewards")
            assert tab.locator("#guide-reader code").count() > 0, "code spans"
            tab.click("#guide-reader [data-href='../your_own_rewards.md']")
            tab.wait_for_selector("#guide-reader h2 >> text=Your own rewards, in Rust")
            tab.click(".guide-list >> text=Rewards")
            tab.click("#guide-reader [data-href='../rewards.md']")
            tab.wait_for_selector("#guide-reader h2 >> text=The rewards that come with NitroLearn")
            assert tab.locator("#guide-reader table").count() > 0, "tables"

            tab.click(".guide-list >> text=Troubleshooting")
            tab.wait_for_selector("#guide-reader h3 >> text=Training")
            tab.click("#guide-reader [data-href='rewards.md#farming-paid-without-playing']")
            tab.wait_for_selector("#md-farming-paid-without-playing")
            tab.click(".guide-list >> text=Troubleshooting")
            tab.wait_for_selector("#guide-reader h3 >> text=Installing")
            tab.click("#guide-reader [data-href='https://discord.gg/MNGn6vKPMC'] >> nth=0")
            tab.wait_for_function("true")
            assert opened_urls[-1:] == ["https://discord.gg/MNGn6vKPMC"], "a web page opens in the browser"

            tab.select_option("[data-help-bot]", "coached")
            tab.click("[data-act=help-report-show]")
            shown = tab.wait_for_selector("pre >> text=NitroLearn report").text_content()
            assert "**Bot: coached**" in shown and "Check this PC" in shown and "not run yet" in shown
            assert str(ROOT) not in shown and str(tmp_path) not in shown
            tab.click("[data-act=help-report]")
            tab.wait_for_selector(".toast >> text=report")

            open_bot(tab, "coached")
            tab.click(".tabs [data-tab=coach]")
            tab.wait_for_selector("#coach-page >> text=Run a skill check")
            page = tab.text_content("#coach-page")
            assert "Basics" in page and "Shooting" in page and "Air play" in page
            assert "It has become almost certain of every choice" in page and "Exploration bonus" in page
            assert "ppo.entropy" not in page, "the setting by its name on the page"
            assert "Suggestions only" in page
            stages = tab.locator(".coach-stage .cap").all_text_contents()
            assert stages == ["Not checked"] * 4, "no stage is called its own without a skill check"
            assert tab.locator(".coach-stage.now").count() == 0
            tab.click("#coach-page [data-act=guide-open]")
            tab.wait_for_selector("#guide-reader h2 >> text=The training coach")
            assert errors == []
        finally:
            browser.close()


def test_the_handbook_scrolls_with_the_page_and_every_search_answer_has_its_place(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    api = Api(ROOT, tmp_path / "runs")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            tab.click("#band .nav [data-go=help]")
            tab.wait_for_selector("#guide-reader h2 >> text=The NitroLearn handbook")
            assert tab.evaluate("window.scrollY") == 0, "the page opens at its own top"
            tab.click(".guide-list >> text=Troubleshooting")
            tab.wait_for_selector("#guide-reader h2 >> text=Troubleshooting")
            assert tab.evaluate(
                "(() => { const r = document.querySelector('#guide-reader'); "
                "return r.scrollHeight <= r.clientHeight + 1; })()"
            ), "no second scroll bar"
            tab.evaluate("window.scrollBy(0, 600)")
            band = tab.locator("#band").bounding_box()
            first = tab.locator(".guide-nav").first.bounding_box()
            assert first["y"] >= band["y"] + band["height"], "the list stays under the top band"
            tab.click("[data-act=guide-ask]")
            asked = tab.locator("#ask-help").bounding_box()
            assert band["height"] <= asked["y"] < 700, "Ask for help is one press away"
            tab.click(".guide-list >> text=FAQ")
            tab.wait_for_selector("#guide-reader h2 >> text=FAQ")
            top = tab.locator("#guide-reader").bounding_box()["y"]
            assert band["height"] <= top < 200, "a page opens at its top"

            entries = api.guide_index()["entries"]
            assert len({(e["page"], e["anchor"]) for e in entries}) == len(entries) > 100
            pages: dict[str, list[str]] = {}
            for e in entries:
                if e["anchor"]:
                    pages.setdefault(e["page"], []).append("md-" + e["anchor"])
            for page, anchors in pages.items():
                text = json.dumps(api.guide_page(page)["text"])
                missing = tab.evaluate(
                    f"(ids => {{ const box = document.createElement('div'); box.innerHTML = mdHTML({text}); "
                    "return ids.filter(id => !box.querySelector('#' + CSS.escape(id))); })"
                    f"({json.dumps(anchors)})"
                )
                assert missing == [], page
        finally:
            browser.close()
    assert errors == []


def test_the_report_is_about_the_bot_last_opened(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    for name in ("a-fine", "b-fine"):
        make_bot(runs, name, saves=1)
    make_bot(runs, "c-broken", TINY.replace("seed = 3", 'seed = "three"'))
    errors: list[str] = []
    picked = "document.querySelector('[data-help-bot]').value"
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, Api(ROOT, runs), errors)
            tab.click("#band .nav [data-go=help]")
            tab.wait_for_selector("[data-help-bot]")
            assert tab.evaluate(picked) == "c-broken", "none was opened: the one with a problem"
            open_bot(tab, "b-fine")
            tab.click("#band .nav [data-go=help]")
            assert tab.evaluate(picked) == tab.evaluate("reportBot()") == "b-fine"
            tab.evaluate("S.lastBot = 'gone'; renderHelp()")
            assert tab.evaluate(picked) == "c-broken", "a deleted or renamed bot falls through"
            tab.select_option("[data-help-bot]", "")
            open_bot(tab, "b-fine")
            tab.click("#band .nav [data-go=help]")
            assert tab.evaluate(picked) == tab.evaluate("reportBot()") == "", "No bot, picked, stays"
        finally:
            browser.close()
    assert errors == []
