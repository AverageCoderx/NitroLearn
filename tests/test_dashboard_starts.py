"""The dashboard's Starts tab: a bot's game starts ([[state_setters]]) and how often each is picked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, open_practice, playwright_or_skip
from nitro.config import load_config
from nitro.dashboard import starts
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard_reward_folders import dashboard, make_bot

ROOT = Path(__file__).parents[1]
PRESETS = ROOT / "configs" / "presets"


def _bot(tmp_path: Path) -> tuple[Api, RunFolder]:
    runs = tmp_path / "runs"
    folder = RunFolder.create(runs, "b", PRESETS / "2v2_starter.toml")
    return Api(ROOT, runs), folder


def _entries(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"from": e["from"], "view": e["view"]} for e in state["starts"]]


def test_random_70_kickoff_30_waits_for_apply_and_keeps_the_file(tmp_path: Path) -> None:
    api, folder = _bot(tmp_path)
    before = folder.settings.read_text(encoding="utf-8")
    state = api.starts("b")
    assert [(e["view"]["name"], e["share"]) for e in state["starts"]] == [("kickoff", 1.0)]
    assert {k["name"] for k in state["catalog"]} >= {"kickoff", "random", "replay", "shot"}
    entries = _entries(state)
    entries[0]["view"]["weight"] = "30"
    entries.append({"from": None, "view": {"name": "random", "weight": 70, "params": {}}})
    staged = api.stage_starts("b", entries)
    assert [e["share"] for e in staged["starts"]] == [0.3, 0.7]
    assert staged["changes"] == [
        "kickoff: 100% -> 30% of games",
        "random: added, 70% of games",
    ]
    assert api.bot("b")["start_changes"] == staged["changes"]
    assert folder.settings.read_text(encoding="utf-8") == before, "nothing written before Apply"
    assert "press Apply or Discard first" in api.start("b")["error"]
    assert api.apply("b")["applied"] == 2
    after = folder.settings.read_text(encoding="utf-8")
    assert [(s.name, s.weight) for s in load_config(folder.settings).state_setters] == [
        ("kickoff", 30.0),
        ("random", 70.0),
    ]
    kept = [line for line in before.splitlines() if line.startswith("#")]
    assert all(line in after for line in kept), "every comment of the settings file is kept"
    assert api.bot("b")["start_changes"] == [] and api.starts("b")["pending"] is False


def test_problems_are_shown_and_discard_forgets_the_starts(tmp_path: Path) -> None:
    api, folder = _bot(tmp_path)
    entries = _entries(api.starts("b"))
    entries[0]["view"]["weight"] = "lots"
    assert "must be a number" in api.stage_starts("b", entries)["starts"][0]["problems"][0]
    entries[0]["view"]["weight"] = 0
    assert "weight above 0" in api.stage_starts("b", entries)["general"][0]
    assert "fix these first" in api.apply("b")["error"]
    api.discard("b")
    assert api.bot("b")["start_changes"] == []
    assert Api(ROOT, folder.root.parent).starts("b")["pending"] is False, "kept across windows, and cleared"


def test_settings_of_a_start_and_a_list_typed_as_text() -> None:
    text = '[[state_setters]]\nname = "replay"\nfiles = ["a.rlpr"]\n# about the next section\n'
    views, listed = starts.read(text)
    assert listed and views[0]["params"]["files"] == ["a.rlpr"] and views[0]["params"]["bundled"] is False
    views[0]["params"]["files"] = "a.rlpr, b/*.rlpr"
    views[0]["params"]["air_bias"] = "2"
    out = starts.written(text, [{"from": 0, "view": views[0]}])
    assert 'files = ["a.rlpr", "b/*.rlpr"]' in out and "air_bias = 2" in out and "bundled" not in out
    assert out.rstrip().endswith("# about the next section")
    assert starts.changes(starts.read(text)[0], [{"from": 0, "view": views[0]}]) == [
        "replay: your recorded matches a.rlpr -> a.rlpr, b/*.rlpr",
        "replay: more moments high up (0 to 10) 0 -> 2",
    ]
    assert starts.shares([{"weight": 1}, {"weight": "x"}, {"weight": 3}]) == [0.25, None, 0.75]


def test_the_starts_tab_in_the_page(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    api, folder = _bot(tmp_path)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1400, "height": 900})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab)
            open_practice(tab, "starts")
            tab.wait_for_selector("[data-start='0']")
            tab.click("#st-add")
            tab.click("[data-stadd=random]")
            tab.wait_for_selector("[data-start='1'] .badge.new")
            tab.fill("#st-1-share", "70")  # percent, as the page shows it
            tab.press("#st-1-share", "Enter")
            tab.wait_for_function("document.querySelector('#st-mix').textContent.includes('70%')")
            assert "30%" in tab.inner_text("[data-start='0'] .sharechip")
            tab.wait_for_selector("#pending:not([hidden])")
            assert "1" in tab.inner_text("#practice [data-tab=starts] .count")
            tab.click("[data-act=apply]")
            popup = tab.inner_text(".modal")
            assert "Start · Random: added, 70% of games" in popup and "Reward ·" not in popup, (
                "named as starts"
            )
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("#pending", state="hidden")
            # The window may turn text selection off for the page (pywebview without text_select): the
            # Console and error text stay selectable.
            tab.add_style_tag(content="body { -webkit-user-select: none; user-select: none; }")
            tab.click("[data-tab=console]")
            assert tab.eval_on_selector("#consoleText", "e => getComputedStyle(e).userSelect") == "text"
        finally:
            browser.close()
    assert errors == []
    assert [(s.name, s.weight) for s in load_config(folder.settings).state_setters] == [
        ("kickoff", 1.0),
        ("random", 2.333),
    ]


def test_removing_the_last_start_or_reward_shows_an_empty_list(tmp_path: Path) -> None:
    """With every start (or reward) removed, the tab showed the ones in the file again, as if nothing had
    changed, while their removal waited for Apply."""
    api, _ = _bot(tmp_path)
    staged = api.stage_starts("b", [])
    assert staged["starts"] == [] and staged["changes"] == ["kickoff: removed"]
    assert api.starts("b")["starts"] == []
    shown = api.stage_rewards("b", [])
    assert shown["rewards"] == [] and shown["changes"] == api.bot("b")["reward_changes"] != []
    assert api.rewards("b")["rewards"] == []


def test_a_removed_start_comes_back_with_its_weight(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    api, _ = _bot(tmp_path)
    entries = _entries(api.starts("b"))
    entries[0]["view"]["weight"] = "0,5"
    assert api.stage_starts("b", entries)["changes"] == ["kickoff: weight 1 -> 0.5 (100% of games)"]
    entries[0]["view"]["weight"] = 30
    api.stage_starts("b", entries)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1400, "height": 900})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab)
            open_practice(tab, "starts")
            tab.click("[data-stdel='0']")
            tab.wait_for_selector("[data-start]", state="detached")
            tab.click(".toast:has-text('Kickoff removed') >> text=Undo")
            tab.wait_for_selector("[data-start='0']")
            assert api.starts("b")["starts"][0]["view"]["weight"] == 30
            tab.click("[data-stdel='0']")
            tab.wait_for_selector("[data-start]", state="detached")
            tab.click("#st-add")
            tab.click("[data-stadd=kickoff]")
            tab.wait_for_selector("[data-start='0']")
            assert api.starts("b")["changes"] == ["kickoff: weight 1 -> 30 (100% of games)"], (
                "not added and removed"
            )
        finally:
            browser.close()
    assert errors == []


def test_a_new_start_takes_a_tenth_of_the_games_and_works_as_added(tmp_path: Path) -> None:
    """Added at weight 1 beside a kickoff at 1, a practice start took half of all games; "Replay" came with a
    problem already."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    api, _ = _bot(tmp_path)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1400, "height": 900})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab)
            open_practice(tab, "starts")
            for n, name in enumerate(("aerial_ball", "replay"), 1):
                tab.click("#st-add")
                assert "Teaches aerials" in tab.inner_text(".modal"), "what each start is, before adding it"
                tab.click(f"[data-stadd={name}]")
                tab.wait_for_selector(f"[data-start='{n}']")
            tab.evaluate("stChain")
            made = api.starts("b")["starts"]
        finally:
            browser.close()
    assert errors == []
    assert made[1]["share"] == pytest.approx(0.09, abs=0.011) and made[2]["share"] == pytest.approx(
        0.1, abs=0.005
    )
    assert made[2]["view"]["params"]["bundled"] is True


def test_every_start_is_said_in_plain_words() -> None:
    kinds = starts.catalog()
    assert {k["name"] for k in kinds} == set(starts.PLAIN), "a new kind of start needs its line"
    assert all(len(k["about"]) < 200 for k in kinds)


def test_a_problem_is_named_as_its_box_and_keeps_it_in_sight(tmp_path: Path) -> None:
    api, _ = _bot(tmp_path)
    entries = _entries(api.starts("b"))
    entries[0]["view"]["params"]["fuzz_uu"] = "far"
    state = api.stage_starts("b", entries)
    (kickoff,) = (k for k in api.starts("b")["catalog"] if k["name"] == "kickoff")
    (box,) = (p["label"] for p in kickoff["params"] if p["path"] == "fuzz_uu")
    assert state["starts"][0]["problems"][0].startswith(box + ": ")


def test_a_share_that_was_typed_stays_when_another_is_typed(tmp_path: Path) -> None:
    make_bot(tmp_path, "s", '[[state_setters]]\nname = "kickoff"\nweight = 9\n')
    api = Api(ROOT, tmp_path / "runs")
    entries = [{"from": e["from"], "view": e["view"]} for e in api.starts("s")["starts"]]
    entries += [
        {"from": None, "view": {"name": name, "known": True, "weight": 1, "params": {}}}
        for name in ("save", "shot")
    ]
    api.stage_starts("s", entries)
    box = "#st-{}-share"
    with dashboard(api) as (tab, errors, _):
        open_bot(tab, "s")
        tab.click("[data-tab=practice]")
        tab.click("#practice [data-tab=starts]")

        def types(at: int, percent: str) -> list[float]:
            tab.fill(box.format(at), percent)
            tab.press(box.format(at), "Tab")
            tab.wait_for_function("([s, v]) => S.st.typed && $(s).value === v", arg=[box.format(at), percent])
            tab.wait_for_timeout(300)
            return [round(float(tab.input_value(box.format(i))), 1) for i in range(3)]

        assert types(0, "50") == [50, 25, 25]
        assert types(1, "30") == [50, 30, 20]
        assert types(2, "40")[1:] == [30, 40], "the one typed first gives way"
        assert types(0, "60")[0] == 60
    assert errors == []
    assert sum(e["share"] for e in api.starts("s")["starts"]) == pytest.approx(1)
