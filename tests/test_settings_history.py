"""The settings changes marked on the Overview's charts: what the trainer notes at each start, the same
read from an older run's saves, their words, the chart ranges, and the page."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from browser import open_chromium, playwright_or_skip
from nitro import settings_history as history
from nitro.config.loader import parse_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import changes
from nitro.dashboard.api import Api
from nitro.runs import RunFolder, all_settings

ROOT = Path(__file__).parents[1]
PRESET = ROOT / "configs" / "presets" / "2v2_starter.toml"
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
M = 1_000_000


def with_goal(config: NitroConfig, weight: float) -> NitroConfig:
    rewards = [dataclasses.replace(r, weight=weight) if r.name == "goal" else r for r in config.rewards]
    return dataclasses.replace(config, rewards=tuple(rewards))


def with_ppo(config: NitroConfig, **values: Any) -> NitroConfig:
    return dataclasses.replace(config, ppo=dataclasses.replace(config.ppo, **values))


def state_of(config: NitroConfig, steps: int) -> dict[str, Any]:
    return {"agent_steps": steps, "all_settings": all_settings(config)}


def save(folder: RunFolder, config: NitroConfig, steps: int, made: float | None = None) -> None:
    path = folder.checkpoints / f"{steps:012d}"
    path.mkdir()
    torch.save({**state_of(config, steps), "learner": {"w": torch.zeros(3)}}, path / "state.pt")
    if made is not None:
        os.utime(path / "state.pt", (made, made))


def lines(folder: RunFolder) -> list[tuple[int, list[str]]]:
    return [(mark["steps"], mark["lines"]) for mark in changes.marks(folder)]


def test_changes_are_named_by_reward_and_setting(tmp_path: Path) -> None:
    old = RunFolder.create(tmp_path, "b", PRESET).load_settings()
    goal = next(r for r in old.rewards if r.name == "goal").weight
    new = with_ppo(with_goal(old, 1000.0), policy_lr=2e-4)
    # A reward taken out from the middle: the others keep their names, none of them reads as changed.
    dropped = old.rewards[1].name
    new = dataclasses.replace(new, rewards=(new.rewards[0], *new.rewards[2:]))
    new = dataclasses.replace(
        new, selfplay=dataclasses.replace(new.selfplay, enabled=not old.selfplay.enabled)
    )
    setters = (dataclasses.replace(old.state_setters[0], weight=9.0), *old.state_setters[1:])
    new = dataclasses.replace(new, state_setters=setters)
    before, after = all_settings(old), all_settings(new)
    before["ppo.gone_since"] = 3  # a setting an update of NitroLearn took out: nobody changed it
    after["start_from.run"] = "another"  # read only when a run is made
    found = history.changes(before, after)
    first = old.state_setters[0]
    assert {c["key"] for c in found} == {
        "rewards.goal",
        f"rewards.{dropped}",
        "ppo.policy_lr",
        "selfplay.enabled",
        f"state_setters.{first.name}",
    }
    said = changes._lines(found)
    assert f"Goal {goal:g} -> 1000" in said
    assert f"Learning rate {old.ppo.policy_lr:g} -> 0.0002" in said
    assert "Play against its past versions switched on" in said and "Kickoff starts: weight 1 -> 9" in said
    assert history.changes(all_settings(old), all_settings(old)) == []


def test_each_start_is_noted_once_and_a_rollback_drops_what_came_after(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path, "b", PRESET)
    a = folder.load_settings()
    b, c = with_ppo(a, policy_lr=2e-4), with_ppo(a, policy_lr=2e-4, value_lr=1e-4)
    history.record(folder, None, a, 0)
    history.record(folder, state_of(a, 10 * M), a, 10 * M)
    assert (folder.root / history.FILE).read_text() == "", "nothing changed: nothing noted"
    history.record(folder, state_of(a, 20 * M), b, 20 * M)
    history.record(folder, state_of(b, 30 * M), c, 30 * M)
    assert [steps for steps, _ in lines(folder)] == [20 * M, 30 * M]
    history.record(folder, state_of(c, 40 * M), c, 40 * M)
    assert [steps for steps, _ in lines(folder)] == [20 * M, 30 * M], "carried on: they stay"
    # The same save started again without its change: the change is gone; then with it again: back, once.
    history.record(folder, state_of(b, 30 * M), b, 30 * M)
    assert [steps for steps, _ in lines(folder)] == [20 * M]
    history.record(folder, state_of(b, 30 * M), c, 30 * M)
    history.record(folder, state_of(b, 30 * M), c, 30 * M)
    assert [steps for steps, _ in lines(folder)] == [20 * M, 30 * M]
    assert len(changes.marks(folder)[1]["lines"]) == 1
    # Saved with that change before any training, then changed once more: both count.
    history.record(folder, state_of(c, 30 * M), with_goal(c, 7.0), 30 * M)
    assert len(changes.marks(folder)[1]["lines"]) == 2
    # Back to a save before every change.
    history.record(folder, state_of(a, 10 * M), a, 10 * M)
    assert lines(folder) == []
    # A line that does not read is skipped; a file that cannot be written never stops training.
    with (folder.root / history.FILE).open("a") as out:
        out.write("{half\n[]\n")
    assert lines(folder) == []
    (folder.root / history.FILE).unlink()
    (folder.root / history.FILE).mkdir()
    history.record(folder, state_of(a, 10 * M), b, 10 * M)


def test_an_older_bot_reads_its_changes_from_its_saves(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path, "b", PRESET)
    a = folder.load_settings()
    b = with_goal(a, 1000.0)
    day = 86400.0
    now = time.time()
    for k, config in enumerate((a, a, b, b), start=1):
        save(folder, config, k * 10 * M, made=now - (5 - k) * day)
    marks = changes.marks(folder)
    assert [(m["steps"], len(m["lines"])) for m in marks] == [(20 * M, 1)], "at the save it was made from"
    assert abs(marks[0]["at"] - (now - 3 * day)) < 2 and abs(marks[0]["until"] - (now - 2 * day)) < 2
    assert not (folder.root / history.FILE).exists(), "looking writes nothing"
    # Its first start with this version keeps them, and adds its own.
    history.record(folder, state_of(b, 40 * M), with_ppo(b, policy_lr=1e-5), 40 * M)
    assert [m["steps"] for m in changes.marks(folder)] == [20 * M, 40 * M]
    assert changes.marks(folder)[1]["until"] is None


def write_metrics(folder: RunFolder, rows: int, speed: float, each: int = M) -> None:
    with folder.metrics.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["agent_steps", "iteration", "steps_per_second", "reward_per_step", "episode_seconds"])
        for i in range(1, rows + 1):
            out.writerow([i * each, i, speed, 0.01 * (i % 50), 20 + (i % 9)])


def test_the_ranges_last_day_and_since_my_last_change(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path / "runs", "b", PRESET)
    api = Api(ROOT, tmp_path / "runs")
    rows = 20_000  # 40 s each: 9.3 days
    write_metrics(folder, rows, M / 40)
    alone = api.bot_charts("b", "change", ["reward_per_step"])
    assert alone["span"] == "change" and alone["changes"] == []
    assert alone["series"]["reward_per_step"][0][0] < 100 * M, "without a change: all of it"
    day = api.bot_charts("b", "day", ["reward_per_step"])
    assert day["span"] == "day" and day["seconds"] == pytest.approx(86400, rel=0.01)
    covered = rows * M - day["series"]["reward_per_step"][0][0]
    assert covered == pytest.approx(86400 / 40 * M, rel=0.02)
    a = folder.load_settings()
    history.record(folder, state_of(a, 15_000 * M), with_goal(a, 1000.0), 15_000 * M)
    since = api.bot_charts("b", "change", ["reward_per_step"])
    assert since["changes"][-1]["steps"] == 15_000 * M
    assert 15_000 * M < since["series"]["reward_per_step"][0][0] < 15_100 * M
    history.record(folder, state_of(a, rows * M), with_goal(a, 5.0), rows * M)
    none = api.bot_charts("b", "change", ["reward_per_step"])
    assert none["series"]["reward_per_step"] == [], "nothing trained since yet"
    assert api.bot_charts("b", "all", ["reward_per_step"])["changes"] == none["changes"]


def test_the_marks_in_the_page(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    folder = RunFolder.create(runs, "marks", PRESET)
    write_metrics(folder, 4000, M / 40)
    a = with_goal(folder.load_settings(), 150.0)
    b = with_goal(a, 1000.0)
    c = with_ppo(b, policy_lr=2e-4, entropy=0.02)
    history.record(folder, state_of(a, 1200 * M), b, 1200 * M)
    history.record(folder, state_of(b, 2900 * M), c, 2900 * M)
    file = folder.root / history.FILE
    aged = [json.loads(line) for line in file.read_text().splitlines()]
    for line, days in zip(aged, (2, 1), strict=True):
        line["at"] -= days * 86400
    file.write_text("".join(json.dumps(line) + "\n" for line in aged))
    api = Api(ROOT, runs)
    shots = os.environ.get("NITRO_SCREENSHOTS")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            for theme in ("dark", "light"):
                tab = browser.new_page(viewport={"width": 1280, "height": 900})
                tab.on("pageerror", lambda e: errors.append(str(e)))
                tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
                tab.add_init_script(
                    "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
                )
                tab.goto("about:blank")
                tab.set_content(page(api))
                tab.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
                tab.click("#main [data-bot=marks]")
                chart = "canvas[data-chart=reward_per_step]"
                tab.wait_for_function(f"(document.querySelector('{chart}') || {{}}).__X")
                tab.locator(chart).scroll_into_view_if_needed()
                box = tab.query_selector(chart).bounding_box()
                tip = "section[data-chart-id=reward_per_step] [data-tip]"
                for steps, words in (
                    (1200 * M, "Goal 150 -> 10002 days ago, at 1.20B steps"),
                    (2900 * M, "Learning rate"),
                ):
                    x = tab.evaluate(f"document.querySelector('{chart}').__X({steps})")
                    tab.mouse.move(box["x"] + x + 2, box["y"] + 40)
                    tab.wait_for_selector(tip, state="visible")
                    assert words in tab.text_content(tip), tab.text_content(tip)
                    if shots:
                        tab.screenshot(path=str(Path(shots) / f"changes_{steps // M}_{theme}.png"))
                tab.mouse.move(
                    box["x"] + tab.evaluate(f"document.querySelector('{chart}').__X({2000 * M})"),
                    box["y"] + 40,
                )
                tab.wait_for_selector(tip, state="hidden")
                tab.click("[data-seg=span] [data-v=change]")
                tab.wait_for_selector("text=Since your change at 2.90B steps, 24 h ago")
                tab.wait_for_function(f"document.querySelector('{chart}').__x0 > {2900 * M}")
                tab.click("[data-seg=span] [data-v=day]")
                tab.wait_for_selector("text=Training time: a pause does not count")
                if shots:
                    tab.screenshot(path=str(Path(shots) / f"changes_day_{theme}.png"))
                tab.close()
        finally:
            browser.close()
    assert errors == []


TRAIN = """
[run]
seed = 7
[env]
num_arenas = 4
threads = 2
[model]
policy = [16, 16]
value = [16, 16]
[ppo]
steps_per_iteration = 320
minibatches = 1
"""


@pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
def test_real_training_notes_its_changes_and_its_real_saves_give_the_same(tmp_path: Path) -> None:
    from nitro.training import TrainingRun, configure_determinism

    file = tmp_path / "settings.toml"
    file.write_text(TRAIN, encoding="utf-8")
    parsed = parse_toml(TRAIN, NitroConfig, file=file, base_dir=tmp_path)
    base = dataclasses.replace(
        parsed,
        paths=dataclasses.replace(parsed.paths, collision_meshes=MESHES),
        run=dataclasses.replace(parsed.run, device="cpu"),
    )
    slower = with_ppo(base, policy_lr=1e-5)
    try:
        folder = RunFolder.create(tmp_path, "real", file)
        run = TrainingRun(base, folder)
        run.iteration()
        saved = run.agent_steps
        run.checkpoint(continue_after=False)
        run.metrics.close()
        again = TrainingRun(slower, folder, folder.load_latest())
        again.iteration()
        again.checkpoint(continue_after=False)
        again.metrics.close()
        noted = lines(folder)
        assert [steps for steps, _ in noted] == [saved] and noted[0][1][0].startswith("Learning rate ")
        (folder.root / history.FILE).unlink()  # as a run from before the file
        assert lines(folder) == noted
    finally:
        configure_determinism(False)
