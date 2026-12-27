"""The Settings tab's own pages: every Apply kept and going back to before one, comparing two bots and taking
over, the wishes and what they set, settings that need each other set together, and the settings that do
nothing now (`nitro.dashboard.settings_kept`, `setting_help`)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import problems
from nitro.config.schema import NitroConfig
from nitro.dashboard import bots, describe, edits, layout, machine, setting_help, setting_plain, settings_kept
from nitro.dashboard.api import Api
from test_dashboard import ROOT, TINY, items, make_bot
from test_dashboard_settings import opened

REWARDS = '\n[[rewards]]\nname = "goal"\nweight = 10\n\n[[rewards]]\nname = "air"  # keep me\nweight = 0.25\n'


def changed(api: Api, name: str, **settings: Any) -> dict[str, Any]:
    for path, value in settings.items():
        assert "error" not in api.stage(name, path.replace("__", "."), value)
    return api.apply(name)


def test_the_help_names_settings_that_exist_and_values_they_take(tmp_path: Path) -> None:
    found = items(describe.describe(NitroConfig(), "", locked=False))
    for parent, _, children in setting_help._RULES:
        assert parent == setting_help.CARD or parent in found, parent
        for child in children:
            hit = [p for p in found if p == child or (child.endswith((".", "_")) and p.startswith(child))]
            assert hit, f"{child}: a condition for no setting"
    assert not [path for path in setting_help.EFFECTS if path not in found]
    for path, conditions in setting_help.needs().items():
        assert path in found
        for condition in conditions:
            item = found.get(condition["path"], {"options": []})
            assert not item["options"] or set(condition["values"] or []) <= set(item["options"]), path
    api = Api(ROOT, tmp_path / "runs")
    api.create_bot("fresh", "1v1_starter", {})
    have = items(api.bot("fresh")["settings"])
    ids = [goal["id"] for goal in setting_help.GOALS]
    assert len(set(ids)) == len(ids)
    for goal in setting_help.GOALS:
        for step in goal["do"]:
            item = have[step["path"]]
            value = item["value"] * step["times"] if step["times"] else step["to"]
            if value is None:
                continue
            if item["kind"] == "int":
                value = round(value)
            assert "error" not in api.stage("fresh", step["path"], value), (goal["id"], step["path"])
            api.discard("fresh")


def test_every_setting_has_a_short_plain_line() -> None:
    found = items(describe.describe(NitroConfig(), "", locked=False))
    assert not [path for path, item in found.items() if not item["plain"]], "add it to setting_plain.PLAIN"
    assert not set(setting_plain.PLAIN) - set(found) and not set(setting_plain.PLAIN) & set(layout.PLAIN)
    for path, line in setting_plain.PLAIN.items():
        assert len(line) <= 175 and line.endswith((".", "?")), path
        assert not re.search(r"\bD\d{2,}\b|\w+_\w+\.\w+|\u2014", line), f"{path}: a word for ourselves"


def test_every_apply_is_kept_and_can_be_gone_back_to(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer", TINY + REWARDS)
    api = Api(ROOT, runs)
    assert api.settings_history("racer") == {"states": [], "older": []}
    first = folder.settings.read_text(encoding="utf-8")
    entropy = items(api.bot("racer")["settings"])["ppo.entropy"]["value"]
    assert changed(api, "racer", ppo__entropy="0.05")["applied"] == 1
    entries = [{"from": 1, "view": api.rewards("racer")["rewards"][1]["view"] | {"weight": 2}}]
    api.stage_rewards("racer", entries)  # goal goes, air pays more
    api.apply("racer")
    changed(api, "racer", env__num_arenas="32")

    api = Api(ROOT, runs)  # the window was closed
    states = api.settings_history("racer")["states"]
    assert [state["how"] for state in states] == ["apply"] * 3 and states[0]["at"] >= states[2]["at"]
    assert states[2]["changes"]["settings"] == [{"path": "ppo.entropy", "from": entropy, "to": 0.05}]
    told = {row["name"]: (row["how"], row["lines"]) for row in states[1]["changes"]["rewards"]}
    assert told == {"Air": ("changed", ["weight 0.25 -> 2"]), "Goal": ("removed", [])}

    # Back to before the first: everything since waits for Apply, nothing is written before.
    text = folder.settings.read_text(encoding="utf-8")
    assert api.settings_take("racer", f"state:{states[2]['id']}") == {"taken": 4, "left_out": []}
    assert folder.settings.read_text(encoding="utf-8") == text
    assert "error" not in api.apply("racer")
    load = api._loader(folder)
    now = folder.settings.read_text(encoding="utf-8")
    assert settings_kept.count(settings_kept.differences(first, now, load)) == 0
    assert "# keep me" in now, "the comments of what did not go stay"

    # Undo of the newest Apply forgets it; a change by hand is told apart.
    changed(api, "racer", ppo__entropy="0.07")
    count = len(api.settings_history("racer")["states"])
    assert "undone" in api.undo_apply("racer")
    assert len(api.settings_history("racer")["states"]) == count - 1
    folder.settings.write_text(edits.written(now, {"ppo.entropy": 0.09}), encoding="utf-8")
    newest = api.settings_history("racer")["states"][0]
    assert newest["how"] == "outside" and newest["changes"]["settings"][0]["to"] == 0.09
    changed(api, "racer", env__num_arenas="16")
    assert [s["how"] for s in api.settings_history("racer")["states"][:2]] == ["apply", "outside"]


def test_the_kept_states_survive_a_cut_line_and_stay_few(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer")
    api = Api(ROOT, runs)
    changed(api, "racer", ppo__entropy="0.05")
    file = folder.root / settings_kept.FILE
    file.write_text(file.read_text(encoding="utf-8") + '{"id": 3, "te', encoding="utf-8")
    changed(api, "racer", ppo__entropy="0.06")
    assert len(settings_kept.read(folder.root)) == 3
    monkeypatch.setattr(settings_kept, "MOST", 4)
    for value in ("0.07", "0.08", "0.09"):
        changed(api, "racer", ppo__entropy=value)
    states = settings_kept.read(folder.root)
    assert len(states) == 4 and len({state["id"] for state in states}) == 4
    # A bot whose states cannot be written still takes an Apply.
    file.unlink()
    file.mkdir()
    assert changed(api, "racer", ppo__entropy="0.05")["applied"] == 1


def test_a_training_bots_apply_can_be_taken_back_too(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    folder = make_bot(runs, "racer", saves=1)
    marker = {"pid": os.getpid(), "started": time.time() - 100}
    (folder.root / bots.RUNNING).write_text(json.dumps(marker), encoding="utf-8")
    api = Api(ROOT, runs)
    before = items(api.bot("racer")["settings"])["ppo.entropy"]["value"]
    out = changed(api, "racer", ppo__entropy="0.05")
    assert out["restarting"] and "undo" not in out
    assert api.settings_take("racer", f"state:{out['back']}")["taken"] == 1
    assert api.bot("racer")["pending"] == {"ppo.entropy": before}


def test_two_bots_compared_and_taken_over(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "mine", TINY + REWARDS, saves=1)
    theirs = edits.written(
        TINY,
        {"env.num_arenas": 32, "model.policy": [32], "ppo.optimizer": "muon", "ppo.muon_lr_scale": 0.5},
    )
    theirs += REWARDS.replace("10", "20").replace('"air"', '"touch_ball"')
    make_bot(runs, "other", theirs)
    api = Api(ROOT, runs)
    found = api.settings_compare("mine", "bot:other")
    rows = {row["path"]: row for row in found["settings"]}
    assert set(rows) == {"env.num_arenas", "model.policy", "ppo.optimizer", "ppo.muon_lr_scale"}
    assert "start a new bot" in rows["model.policy"]["why"] and rows["env.num_arenas"]["why"] == ""
    assert {row["key"]: row["how"] for row in found["rewards"]} == {
        **{"goal": "changed", "touch_ball": "added"},
        "air": "removed",
    }
    assert "error" in api.settings_compare("mine", "bot:nobody")

    # One reward, then all the rest: the fixed one stays, the pair that needs each other goes together.
    api.settings_take("mine", "bot:other", {"rewards": ["touch_ball"]})
    assert [r["view"]["name"] for r in api.rewards("mine")["rewards"]] == ["goal", "air", "touch_ball"]
    out = api.settings_take("mine", "bot:other")
    assert [row["path"] for row in out["left_out"]] == ["model.policy"]
    assert "error" not in api.apply("mine")
    left = api.settings_compare("mine", "bot:other")
    assert [row["path"] for row in left["settings"]] == ["model.policy"] and not left["rewards"]


def test_settings_that_need_each_other_are_offered_and_set_together(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_bot(runs, "saved", saves=1)
    api = Api(ROOT, runs)
    api.create_bot("fresh", "1v1_starter", {})
    refused = api.stage("fresh", "ppo.muon_lr_scale", "0.5")
    assert refused["also"] == {"ppo.optimizer": "muon"}
    waiting = api.stage_together("fresh", {**refused["also"], "ppo.muon_lr_scale": "0.5"})["pending"]
    assert waiting == {"ppo.optimizer": "muon", "ppo.muon_lr_scale": 0.5}
    api.discard("fresh")
    assert api.stage("fresh", "run.fp16_sums", "playing")["also"] == {"run.precision": "fp16"}
    assert not api.stage("saved", "run.fp16_sums", "playing")["also"], "its precision is fixed"
    assert "error" in api.stage_together("fresh", {"run.fp16_sums": "playing"})
    assert api.bot("fresh")["pending"] == {}


def test_amounts_as_people_write_them_and_a_word_on_what_was_learned(tmp_path: Path) -> None:
    for typed, meant in (
        ("2k", "2000"),
        ("1.5M", "1500000"),
        ("500 million", "500000000"),
        ("8.10B", "8100000000"),
    ):
        assert edits.ungrouped(typed) == meant
    for odd in ("2kk", "k", "2 g", "1e-4"):
        assert edits.ungrouped(odd) == odd
    runs = tmp_path / "runs"
    make_bot(runs, "saved", saves=1)
    make_bot(runs, "fresh")
    api = Api(ROOT, runs)
    assert api.stage("saved", "ppo.steps_per_iteration", "2k")["pending"] == {"ppo.steps_per_iteration": 2000}
    now = items(api.bot("saved")["settings"])["env.tick_skip"]["value"]
    said = api.stage("saved", "env.tick_skip", str(now + 2))["cautions"]["env.tick_skip"]
    assert f"at {now} ticks per decision" in said
    assert "cautions" not in api.stage("fresh", "env.tick_skip", str(now + 2))
    assert "groups (" not in api.stage("fresh", "env.num_arenas", "1")["error"]


def test_the_pages_in_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync_api = playwright_or_skip()
    monkeypatch.setattr(machine, "graphics_card", lambda: False)
    runs = tmp_path / "runs"
    make_bot(runs, "racer", TINY + REWARDS, saves=1)
    make_bot(runs, "other", edits.written(TINY, {"env.num_arenas": 32}) + REWARDS)
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors, viewport={"width": 1440, "height": 920})
            open_bot(tab, "racer")
            tab.click("[data-tab=settings]")
            tab.click("[data-setgroup='~want']")
            assert tab.locator(".want-goal").count() == len(setting_help.GOALS)
            tab.click("[data-wantgoal=steady]")
            tab.click("[data-want='ppo.policy_lr']")
            tab.wait_for_selector(".want-step >> text=Waits for Apply")

            tab.click("[data-setgroup='~compare']")
            tab.select_option("#cmp-other", "bot:other")
            tab.click("[data-take=settings][data-key='env.num_arenas']")
            tab.wait_for_selector("#pending >> text=2 changes waiting")
            assert api.bot("racer")["pending"]["env.num_arenas"] == 32
            tab.click("[data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector(".toast >> text=Applied 2 changes to racer.")

            tab.click("[data-setgroup='~changes']")
            tab.wait_for_selector(".made-body >> text=Games played at once")
            other = Api(ROOT, runs)  # a second window
            assert (
                "error" not in other.stage("racer", "env.num_arenas", "48")
                and other.apply("racer")["applied"]
            )
            tab.click("[data-setgroup='~changes']")
            tab.wait_for_function("document.querySelectorAll('.made').length === 2")
            tab.click(".made >> nth=1 >> button")
            tab.click("[data-act=made-back]")
            tab.wait_for_selector("#pending >> text=2 changes waiting")
            tab.click("[data-act=discard]")
            tab.click("[data-act=discard-go]")

            # A search: the wish it means, the best few, and all of them on request.
            tab.fill("#settings-search", "speed")
            tab.wait_for_selector("[data-wantgoal=faster]")
            assert tab.locator("#set-main .setting").count() <= 10
            tab.click("[data-act=set-search-all]")
            assert tab.locator("#set-main .setting").count() > 10
            tab.fill("#settings-search", "overnight")
            tab.wait_for_selector("[data-want='run.auto_restart']")

            # A bot stopped by a full card: its button opens the advice for that.
            action = problems.from_words("torch.OutOfMemoryError: CUDA out of memory.", "racer").actions[0]
            tab.click("[data-tab=notes]")
            tab.evaluate("a => DO[a.do](a)", action)
            tab.wait_for_selector(".want-goal.open >> text=runs out of memory")

            # What does nothing now folds away, and says what it waits for; a pair is set with one button.
            tab.click("#set-advanced")
            tab.click("[data-setgroup=learning]")
            assert tab.locator("[data-item='ppo.muon_lr_scale']").count() == 0
            tab.click("[data-setfold]")
            assert "Does nothing unless" in tab.text_content("[data-item='ppo.muon_lr_scale'] .idle")
            tab.fill("#f-ppo-muon_lr_scale", "0.5")
            tab.keyboard.press("Tab")
            tab.click("[data-also]")
            tab.wait_for_selector("#pending >> text=2 changes waiting")
        finally:
            browser.close()
    assert errors == []
