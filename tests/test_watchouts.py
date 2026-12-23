"""The warnings on a bot's page: a strength check clearly below the best one, the farming alarm counted
in agent steps, and the page itself."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from browser import open_chromium, playwright_or_skip
from nitro import decline, farming, pc_notices, strength
from nitro.config.loader import parse_toml
from nitro.config.schema import NitroConfig, PPOConfig
from nitro.dashboard import bots, watchouts
from nitro.dashboard.api import Api
from nitro.farming import BLOCK, REPEAT, Farming
from nitro.health import TrendWarnings
from nitro.runs import RunFolder, all_settings
from nitro.trainer import Trainer
from nitro.training import memory_note
from test_health import HEALTHY

ROOT = Path(__file__).parents[1]
PRESET = ROOT / "configs" / "presets" / "2v2_starter.toml"
B = 1_000_000_000
SMALL = 200_000  # agent steps an iteration


# ---------- the strength checks ----------
def checks(shares: list[float], goals: int = 2000) -> list[decline.Check]:
    found = [(s, (round(s * goals) + 0.5) / (goals + 1)) for s in shares]
    return [decline.Check((i + 1) * B, s, math.sqrt(p * (1 - p) / goals)) for i, (s, p) in enumerate(found)]


def test_a_slow_slide_shows_against_the_best_check() -> None:
    slide = checks([0.60, 0.72, 0.71, 0.70, 0.69, 0.68, 0.67])
    assert all(decline.fall(slide[i : i + 2]) is None for i in range(1, 6)), "no two checks in a row differ"
    drop = decline.fall(slide)
    assert drop is not None and drop.best.steps == 2 * B and drop.now.steps == 7 * B
    assert decline.fall(checks([0.60, 0.62, 0.70])) is None and decline.fall(checks([0.6])) is None
    assert decline.fall([]) is None
    assert decline.fall(checks([1.0, 1.0])) is None and decline.fall(checks([1.0, 0.5])) is not None


def test_a_bot_that_stays_as_good_is_seldom_called_out() -> None:
    """The best of many checks is partly luck: over 20 checks of an unchanged bot, at most 2.5% are called out
    (with the plain 95% rule against the best it is about 13%)."""
    rng = random.Random(3)
    called = count = 0
    for _ in range(300):
        found = checks([sum(rng.random() < 0.6 for _ in range(400)) / 400 for _ in range(20)], goals=400)
        for i in range(2, 21):
            called += decline.fall(found[:i]) is not None
            count += 1
    assert called / count <= 0.03


# ---------- farming ----------
def play(
    alarm: Farming, start: int, steps: int, goal: float, seconds: float | None, each: int = SMALL
) -> list[str]:
    said = []
    for at in range(start + each, start + steps + 1, each):
        shares = {"goal": goal, "pickup_boost": 0.9 - goal, "touch_ball": 0.1}
        text = alarm.add(shares, seconds, at)
        said += [text] if text else []
    return said


@pytest.mark.parametrize("each", [SMALL, 5_000_000])
def test_longer_games_with_a_falling_goal_share_warn_whatever_the_iterations_size(each: int) -> None:
    alarm = Farming()
    assert play(alarm, 0, 8 * BLOCK, 0.25, 60.0, each) == []
    said = play(alarm, 8 * BLOCK, 4 * BLOCK, 0.10, 120.0, each)
    assert len(said) == 1, "once, not at every block"
    assert "games went from 60 s to 120 s" in said[0] and "from 25% to 10%" in said[0]
    assert "pickup_boost 65% -> 80%" in said[0]
    again = play(alarm, 12 * BLOCK, REPEAT, 0.10, 120.0, each)
    assert len(again) == 1, "said again after REPEAT steps while it lasts"


def test_one_of_the_two_signs_alone_is_not_farming() -> None:
    for goal, seconds in ((0.25, 120.0), (0.10, 60.0), (0.20, 120.0), (0.10, 80.0)):
        alarm = Farming()
        said = play(alarm, 0, 4 * BLOCK, 0.25, 60.0) + play(alarm, 4 * BLOCK, 4 * BLOCK, goal, seconds)
        assert said == []


def test_a_slide_too_slow_for_the_old_window_shows() -> None:
    """A recorded slide (games 12.6 -> 206 s, the goal's share 18.8% -> 1.6% over 360M steps),
    spread evenly: 300 iterations of 200k steps saw a sixth of it at a time, which is under the limits."""
    alarm, said = Farming(), []
    at = 0
    for i in range(1, 1801):
        t = i / 1800
        at += SMALL
        goal = 0.188 * (1.6 / 18.8) ** t
        text = alarm.add({"goal": goal, "touch_ball": 1 - goal}, 12.6 * (206 / 12.6) ** t, at)
        said += [text] if text else []
    assert len(said) == 1
    sixth = (1.6 / 18.8) ** (250 / 1800)
    assert sixth > farming.GOAL_DROP, "what the old window saw between its first and last 50 iterations"


def test_no_goal_at_all_after_goals_counts_and_never_any_does_not() -> None:
    alarm = Farming()
    said = play(alarm, 0, 4 * BLOCK, 0.25, 60.0) + play(alarm, 4 * BLOCK, 3 * BLOCK, 0.0, 300.0)
    assert len(said) == 1 and "from 25% to 12%" in said[0]
    never = Farming()
    assert play(never, 0, 6 * BLOCK, 0.0, 60.0) == [] and never.blocks == []
    assert play(Farming(), 0, 6 * BLOCK, 0.3, None) == [], "no game ended: no length to compare"


def test_the_blocks_survive_a_restart_but_not_other_rewards_or_a_step_back(tmp_path: Path) -> None:
    config = RunFolder.create(tmp_path, "b", PRESET).load_settings()
    flat = all_settings(config)
    game = farming.game_of(flat)
    play(Farming(tmp_path, game), 0, 4 * BLOCK, 0.25, 60.0)
    again = Farming(tmp_path, game, 4 * BLOCK)
    assert len(again.blocks) == 4
    assert len(play(again, 4 * BLOCK, 2 * BLOCK, 0.1, 120.0)) == 1, "held against those before the restart"
    assert len(Farming(tmp_path, game, 3 * BLOCK).blocks) == 3, "went back to a save: the later ones go"
    assert farming.game_of({**flat, "env.threads": 3, "ppo.policy_lr": 1.0}) == game, "not what is played for"
    rewards = [{**r, "weight": 9.0} for r in flat["rewards"]]
    other = farming.game_of({**flat, "rewards": rewards})
    assert other != game and Farming(tmp_path, other, 4 * BLOCK).blocks == []
    for broken in ("", "[]", '{"blocks": [1]}', '{"game": "x", "blocks": [{"steps": 1}]}'):
        (tmp_path / farming.FILE).write_text(broken, encoding="utf-8")
        assert farming.read(tmp_path) == []
    (tmp_path / farming.FILE).unlink()
    (tmp_path / farming.FILE).mkdir()
    play(Farming(tmp_path, game), 0, 2 * BLOCK, 0.25, 60.0)  # cannot be written: training goes on


def test_the_trainers_warnings_carry_the_alarm() -> None:
    trends = TrendWarnings(farming=Farming())
    found: list[str] = []
    for i in range(1, 61):
        late = i > 40
        shares = (
            {"goal": 0.1, "boost": 0.5, "touch": 0.4} if late else {"goal": 0.3, "boost": 0.3, "touch": 0.4}
        )
        found += trends.check(HEALTHY, 1000.0, shares, None, 120.0 if late else 60.0, i * 5_000_000)
    assert len(found) == 1 and "may be farming" in found[0]


# ---------- the page ----------
def warned_bot(runs: Path) -> RunFolder:
    folder = RunFolder.create(runs, "slider", PRESET)
    for steps in (12 * B, 15 * B):
        save = folder.checkpoints / f"{steps:012d}"
        save.mkdir()
        (save / "state.pt").write_bytes(b"")
    folder.metrics.write_text(f"agent_steps,iteration\n{15 * B},7\n", encoding="utf-8")
    ratings = [rating_row(s * B, r) for s, r in ((1, 100.0), (12, 300.0), (13, 290.0), (15, 120.0))]
    strength.write(folder.root / strength.FILE, {"anchors": [], "ratings": ratings})
    alarm = Farming(folder.root, "x", 14 * B)
    play(alarm, 14 * B, 20 * BLOCK, 0.45, 25.0)
    play(alarm, 14 * B + 20 * BLOCK, 20 * BLOCK, 0.15, 60.0)
    return folder


def test_the_warnings_say_what_and_where_in_plain_words(tmp_path: Path) -> None:
    folder = warned_bot(tmp_path)
    worse, farmed = watchouts.view(folder)
    assert "was 120 at 15.00B steps; its best was 300, at 12.00B steps" in worse["text"]
    assert "is still there" in worse["text"]
    assert (
        "its games went from 25 s to 60 s, and the goal's share of its pay from 45% to 15%" in farmed["text"]
    )
    assert "Pickup boost 45% -> 75%" in farmed["text"]
    shutil.rmtree(folder.checkpoints / f"{12 * B:012d}")
    assert "is no longer kept" in watchouts.view(folder)[0]["text"]
    # Every anchor deleted: ratings start again at 0 on a scale of their own, which is no drop.
    data = strength.read(folder.root / strength.FILE)
    data["ratings"].append(rating_row(16 * B, 10.0, anchor=14 * B))
    strength.write(folder.root / strength.FILE, data)
    assert [w["kind"] for w in watchouts.view(folder)] == ["farming"]
    healthy = RunFolder.create(tmp_path, "fine", PRESET)
    assert watchouts.view(healthy) == []


def test_this_pcs_warnings_reach_the_page_while_it_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What training says about a full card or a slowdown is kept for the page, from this training only; the
    texts are the trainer's own, so another wording there fails here."""
    folder = RunFolder.create(tmp_path / "runs", "tight", PRESET)
    monkeypatch.setattr(bots, "pid_alive", lambda pid: True)
    monkeypatch.setattr(bots, "_is_python", lambda pid: True)

    def trains(started: float) -> None:
        (folder.root / bots.RUNNING).write_text(json.dumps({"pid": 1, "started": started}), encoding="utf-8")

    trains(0.0)
    full = memory_note(57 * 2**27, 60 * 2**27)
    assert full is not None
    pc_notices.keep(folder.root, [full, "Entropy fell a lot."])
    (memory,) = watchouts.view(folder)
    assert (memory["kind"], memory["setting"]) == ("memory", "env.num_arenas")
    assert memory["title"] == "The graphics card's memory is nearly full"

    trainer = SimpleNamespace(
        device=torch.device("cpu"), notices=[],
        learner=SimpleNamespace(config=PPOConfig(), restores_itself=False),
    )  # fmt: skip
    Trainer._halve_minibatch(trainer)  # type: ignore[arg-type]
    pc_notices.keep(folder.root, trainer.notices)
    assert [w["kind"] for w in watchouts.view(folder)] == ["out_of_memory"], "the newest one only"

    trend = TrendWarnings()
    trend.speed.extend([1000.0] * 20)
    pc_notices.keep(folder.root, trend.check(HEALTHY, 100.0, {}))
    (slow,) = watchouts.view(folder)
    assert slow["kind"] == "slow" and "setting" not in slow
    monkeypatch.setattr(watchouts, "SLOW_SHOWN", -1)
    assert [w["kind"] for w in watchouts.view(folder)] == ["out_of_memory"], "a slowdown is soon old news"
    trains(time.time() + 60)
    assert watchouts.view(folder) == [], "started again: nothing said yet"
    (folder.root / bots.RUNNING).unlink()
    assert watchouts.view(folder) == [], "not training"


def test_the_warnings_in_the_page_and_closing_one(tmp_path: Path) -> None:
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    runs = tmp_path / "runs"
    folder = warned_bot(runs)
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1280, "height": 900})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.click("#main [data-bot=slider]")
            tab.wait_for_selector("[data-warning=farming]")
            tab.click("[data-warning=worse] [data-act=warning-close]")
            tab.wait_for_selector("[data-warning=worse]", state="detached")
            assert tab.query_selector("[data-warning=farming]")
            tab.wait_for_timeout(500)
            prefs = json.loads((runs / ".dashboard" / "prefs.json").read_text(encoding="utf-8"))
            assert prefs["warnings_closed"] == [f"slider:rating:{12 * B}:{15 * B}"]
            tab.evaluate(
                "(() => { S.data.warnings = [{id: 'memory:1', kind: 'memory', title: 'T', text: 'x', "
                "advice: 'y', setting: 'env.num_arenas'}]; updateHead(); })()"
            )
            tab.click("[data-warning=memory] [data-act=warning-setting]")
            tab.wait_for_selector("[data-item='env.num_arenas'].set-flash")
            # A newer check that is still lower is told again.
            data = strength.read(folder.root / strength.FILE)
            data["ratings"].append(rating_row(16 * B, 60.0))
            strength.write(folder.root / strength.FILE, data)
            tab.wait_for_selector("[data-warning=worse]", timeout=15_000)
        finally:
            browser.close()
    assert errors == []


MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))


needs_meshes = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")


def small_run(tmp_path: Path) -> tuple[NitroConfig, Path]:
    text = (
        "[run]\nseed = 7\n[env]\nnum_arenas = 8\nthreads = 2\n[terminals]\nno_touch_seconds = 1\n"
        "[model]\npolicy = [16]\nvalue = [16]\n[ppo]\nsteps_per_iteration = 2560\nminibatches = 1\n"
    )
    file = tmp_path / "settings.toml"
    file.write_text(text, encoding="utf-8")
    parsed = parse_toml(text, NitroConfig, file=file, base_dir=tmp_path)
    config = dataclasses.replace(
        parsed,
        paths=dataclasses.replace(parsed.paths, collision_meshes=MESHES),
        run=dataclasses.replace(parsed.run, device="cpu"),
    )
    return config, file


def rating_row(steps: int, rating: float, anchor: int = 1) -> dict[str, Any]:
    matches = [{"anchor": anchor}]
    return {
        "agent_steps": steps,
        "rating": rating,
        "low": rating - 40,
        "high": rating + 40,
        "matches": matches,
    }


@needs_meshes
def test_going_back_to_a_save_forgets_the_ratings_after_it(tmp_path: Path) -> None:
    """A run that goes back to an earlier save: the ratings of the training thrown away are not
    held against the new ones. [strength] is off here: the page reads its file anyway."""
    from nitro.training import TrainingRun, configure_determinism

    config, file = small_run(tmp_path)
    try:
        folder = RunFolder.create(tmp_path, "back", file)
        run = TrainingRun(config, folder)
        for _ in range(2):
            run.iteration()
            run.checkpoint()
        run.metrics.close()
        early, late = (int(p.name) for p in folder.complete_checkpoints())
        ratings = {
            "anchors": [],
            "ratings": [rating_row(1, 500), rating_row(early, 600), rating_row(late, 400)],
        }
        strength.write(folder.root / strength.FILE, ratings)
        assert [w["kind"] for w in watchouts.view(folder)] == ["worse"]
        TrainingRun(config, folder, folder.load_latest()).metrics.close()
        assert len(watchouts.view(folder)) == 1, "carrying on from the newest save forgets nothing"
        shutil.rmtree(folder.checkpoints / f"{late:012d}")
        again = TrainingRun(config, folder, folder.load_latest())
        again.metrics.close()
        assert again.agent_steps == early
        assert watchouts.view(folder) == []
        # The next ratings are judged at once, the lower one still told.
        data = strength.read(folder.root / strength.FILE)
        data["ratings"] += [rating_row(early + 1, 640)]
        strength.write(folder.root / strength.FILE, data)
        assert watchouts.view(folder) == [], "its best rating yet"
        data["ratings"] += [rating_row(early + 2, 400)]
        strength.write(folder.root / strength.FILE, data)
        (worse,) = watchouts.view(folder)
        assert "its best was 640" in worse["text"]
    finally:
        configure_determinism(False)


@needs_meshes
def test_real_training_fills_the_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A short CPU run with blocks of one iteration: real shares and game lengths reach the file, a resume
    goes on from it."""
    from nitro.training import TrainingRun, configure_determinism

    config, file = small_run(tmp_path)
    monkeypatch.setattr(farming, "BLOCK", 2560)
    try:
        folder = RunFolder.create(tmp_path, "real", file)
        run = TrainingRun(config, folder)
        alarm = run.warnings.farming
        assert alarm is not None
        alarm.blocks.append({"steps": 1, "seconds": 9.0, "goal": 0.5, "shares": {"goal": 0.5}})
        for _ in range(3):
            run.iteration()
        run.checkpoint(continue_after=False)
        run.metrics.close()
        kept = farming.read(folder.root)
        assert len(kept) >= 2 and kept[-1]["steps"] <= run.agent_steps
        assert all(abs(sum(b["shares"].values()) - 1) < 0.02 for b in kept[1:])
        again = TrainingRun(config, folder, folder.load_latest())
        assert again.warnings.farming is not None and again.warnings.farming.blocks == kept
        again.metrics.close()
    finally:
        configure_determinism(False)
