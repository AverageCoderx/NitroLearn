"""Teach it something (`nitro.dashboard.goals`): one choice adds a goal's rewards and starts to
what the bot has."""

from __future__ import annotations

from pathlib import Path

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro.config import load_config
from nitro.dashboard import goals, rewards, starts
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard_home import opened

ROOT = Path(__file__).parents[1]
PRESETS = ROOT / "configs" / "presets"


def bot(tmp_path: Path, size: int = 1) -> tuple[Api, RunFolder]:
    folder = RunFolder.create(tmp_path / "runs", "b", PRESETS / f"{size}v{size}_starter.toml")
    return Api(ROOT, tmp_path / "runs"), folder


@pytest.mark.parametrize("size", [1, 2, 3])
def test_every_goal_makes_settings_that_load_and_takes_nothing_away(tmp_path: Path, size: int) -> None:
    offered = [g["key"] for g in goals.offered(size, set(), set())]
    assert ("pass" in offered) == (size > 1)
    for key in offered:
        api, folder = bot(tmp_path / key, size)
        before = load_config(folder.settings)
        said = api.teach("b", key)
        assert "error" not in said, (key, said)
        assert said["rewards"] or said["starts"], key
        assert load_config(folder.settings) == before, "nothing before Apply"
        assert "applied" in api.apply("b"), key
        after = load_config(folder.settings)
        assert after.rewards[: len(before.rewards)] == before.rewards, "every reward it had stays as it was"
        assert after.state_setters[: len(before.state_setters)] == before.state_setters
        assert next(g for g in api.goals("b")["goals"] if g["key"] == key)["had"]
        again = api.teach("b", key)
        assert again["rewards"] == [] and again["starts"] == [], "a second press adds nothing"


def test_the_amount_and_the_bots_own_goal_set_the_weights_and_the_games(tmp_path: Path) -> None:
    api, _ = bot(tmp_path)
    entries = [{"from": e["from"], "view": e["view"]} for e in api.rewards("b")["rewards"]]
    next(e for e in entries if e["view"]["name"] == "goal")["view"]["weight"] = 15
    api.stage_rewards("b", entries)
    said = api.teach("b", "aerial", "lot")
    assert said["rewards"] == [{"name": "air_touch", "weight": 6}], "30 beside a goal at 150"
    assert said["starts"][0]["share"] == pytest.approx(0.4, abs=0.01)
    assert "error" in api.teach("b", "aerial", "much") and "error" in api.teach("b", "win")
    assert "15" in " ".join(api.bot("b")["reward_changes"]), "changes that waited already stay"


def test_a_reward_switched_off_is_switched_on_with_its_own_weight(tmp_path: Path) -> None:
    api, _ = bot(tmp_path)
    entries = [{"from": e["from"], "view": e["view"]} for e in api.rewards("b")["rewards"]]
    entries.append(
        {"from": None, "view": {**rewards.view({"name": "air_touch", "weight": 7}), "enabled": False}}
    )
    api.stage_rewards("b", entries)
    assert not next(g for g in api.goals("b")["goals"] if g["key"] == "aerial")["had"]
    assert api.teach("b", "aerial")["rewards"] == [{"name": "air_touch", "weight": 7}]


def test_a_bot_without_a_goal_reward_gets_one_where_the_goal_needs_it(tmp_path: Path) -> None:
    """Saves pay through the goal reward: taught to a bot whose rewards were all taken out, nothing paid."""
    api, folder = bot(tmp_path)
    before = load_config(folder.settings)
    api.stage_rewards("b", [])
    assert {"name": "goal", "weight": 150} in api.teach("b", "save")["rewards"]
    changes = api.bot("b")["reward_changes"]
    assert not [line for line in changes if line.startswith(("goal:", "velocity_ball_to_goal:"))], (
        "back as they were, not removed and added"
    )
    api.apply("b")
    kept = [r for r in before.rewards if r.name in ("goal", "velocity_ball_to_goal")]
    assert list(load_config(folder.settings).rewards) == kept


def test_each_goal_names_rewards_and_starts_there_are() -> None:
    names = {kind["name"] for kind in rewards.catalog()}
    for goal in goals.GOALS:
        assert {r["name"] for r in goal.rewards} <= names, goal.key
        assert goal.shows in names or (goal.key == "save" and not goal.shows), goal.key
        assert all(start["name"] in starts.KINDS for _, start in goal.starts), goal.key
        assert sum(share for share, _ in goal.starts) * max(goals.AMOUNTS.values()) < 0.5, "kickoffs stay"


def test_one_choice_in_the_page(tmp_path: Path) -> None:
    api, folder = bot(tmp_path)
    errors: list[str] = []
    with playwright_or_skip().sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "b")
            tab.click("[data-tab=rewards]")
            tab.click("[data-act=rw-teach]")
            tab.click("[data-teach=flick]")
            tab.wait_for_selector(".toast >> text=Practice for it: 20% of the games")
            tab.wait_for_selector("[data-rwkey=mawkzy_flick] .badge.new")
            tab.click("[data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("#pending", state="hidden")
            tab.click("[data-act=rw-teach]")
            assert "That does not say it can do it yet" in tab.inner_text("[data-teachcard=flick]")
            tab.click("[data-teachmore=flick]")
            tab.wait_for_selector(".toast >> text=weight 100 → 200")
            tab.click("[data-act=apply]", click_count=2)
            tab.wait_for_timeout(300)
            assert tab.is_visible("[data-act=apply-go]"), "a double click asks too"
            assert tab.locator(".toast >> text=weight 100").count() == 0, "said until it is looked at"
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("#pending", state="hidden")
            tab.click("[data-tab=rewards]")
            tab.evaluate(
                "S.rw.rewards = S.rw.rewards.filter(e => e.view.name !== 'mawkzy_flick'); stageRewards()"
            )
            tab.wait_for_selector("#pending:not([hidden])")
            tab.click("[data-act=rw-teach]")
            tab.click("[data-teach=flick]")
            tab.wait_for_selector(".toast >> text=added Mawkzy flick")
        finally:
            browser.close()
    assert errors == []
    config = load_config(folder.settings)
    assert config.rewards[-1].name == "mawkzy_flick" and config.rewards[-1].weight == 200
    assert config.state_setters[-1].name == "mawkzy"


def test_a_bot_that_nothing_pays_says_so_and_a_set_that_drops_the_goal_too(tmp_path: Path) -> None:
    """Every reward taken out, the list said "No reward matches that search"; "Use these instead" took
    the Goal reward out without a word."""
    api, _ = bot(tmp_path)
    errors: list[str] = []
    with playwright_or_skip().sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "b")
            tab.click("[data-tab=rewards]")
            tab.wait_for_selector("[data-rwkey=goal]")
            assert tab.inner_text("#rw-none") == ""
            tab.click("#rw-tools")
            tab.click("[data-act=rw-load]")
            tab.click("[data-how=replace] >> nth=0")
            tab.wait_for_selector(".toast >> text=The Goal reward went with the others")
            tab.evaluate("S.rw.rewards = []; stageRewards()")
            tab.wait_for_selector("#rw-none >> text=Nothing pays this bot")
            assert "matches that search" not in tab.inner_text("#rw-list")
        finally:
            browser.close()
    assert errors == []


def test_a_damaged_settings_file_is_named_and_nothing_waits_against_it(tmp_path: Path) -> None:
    """The tab said "its settings list none", and teaching the bot crashed after keeping an empty list."""
    api, folder = bot(tmp_path)
    good = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(
        good.replace('[[rewards]]\nname = "goal"', '[[rewards]\nname = "goal"'), "utf-8"
    )
    for said in (
        api.rewards("b"),
        api.starts("b"),
        api.goals("b"),
        api.teach("b", "flick"),
        api.stage_rewards("b", []),
        api.stage_starts("b", []),
    ):
        assert (
            "settings file has a mistake" in said["error"] and "fault in NitroLearn" not in said["error"]
        ), said
    folder.settings.write_text(good, encoding="utf-8")
    assert api.rewards("b")["changes"] == [] and api.starts("b")["changes"] == []
    assert api.teach("b", "flick")["rewards"]


def test_other_practice_that_gets_fewer_games_is_named(tmp_path: Path) -> None:
    api, _ = bot(tmp_path)
    assert api.teach("b", "flick")["less"] == []
    (less,) = api.teach("b", "aerial", "lot")["less"]
    assert less["name"] == "mawkzy" and less["was"] == pytest.approx(0.2, abs=0.01)
    assert less["share"] == pytest.approx(0.12, abs=0.01)


def test_the_settings_a_goal_brings_stay_behind_the_cards_more(tmp_path: Path) -> None:
    api, _ = bot(tmp_path)
    api.teach("b", "flick")
    errors: list[str] = []
    card, rate = "[data-rwkey=mawkzy_flick]", "[data-rwkey=mawkzy_flick] [data-k='params.dribble_rate']"
    with playwright_or_skip().sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "b")
            tab.click("[data-tab=rewards]")
            tab.wait_for_selector(card)
            assert tab.locator(f"{card} [data-k^='params.']").count() == 0
            words = tab.inner_text(card).lower()
            assert "every step" not in words and "what is it doing" not in words
            tab.click(f"{card} [data-rwmore]")
            assert tab.input_value(rate) == "0.1"
            tab.fill(rate, "0.2")
            tab.press(rate, "Tab")
            tab.click(f"{card} [data-rwmore]")
            assert tab.input_value(rate) == "0.2", "one of the user's own stays in sight"
        finally:
            browser.close()
    assert errors == []
