"""Other bots as opponents (`[opponents]`): an RLBot bot's games and your own bots' games beside self-play,
their rows left out of learning and their cars out of the statistics, counted as games against them; and, with
the collision meshes and a built nitro_bot, a short training against both."""

from __future__ import annotations

import dataclasses
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from nitro import my_bots
from nitro.config.loader import parse_toml
from nitro.config.schema import NitroConfig
from nitro.model import build_networks
from nitro.runs import RunFolder, fixed_settings
from nitro.selfplay import SelfPlay

ROOT = Path(__file__).resolve().parents[1]
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
NEEDS_MESHES = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
PROGRAM = "nitro_bot.exe" if sys.platform == "win32" else "nitro_bot"
# The bot program: NITRO_TEST_BOT_PROGRAM, an installed release's ready-made one, or a cargo build here.
_PLACES = [os.environ.get("NITRO_TEST_BOT_PROGRAM", ""), ROOT / ".tools" / "prebuilt" / PROGRAM]
_PLACES += [ROOT / "target" / kind / PROGRAM for kind in ("release", "debug")]
BUILT = next((Path(p) for p in _PLACES if p and Path(p).is_file()), None)


def settings(text: str, base: Path) -> NitroConfig:
    return parse_toml(text, NitroConfig, file=base / "settings.toml", base_dir=base)


def selfplay_of(config: NitroConfig, groups: int, frozen: Any = None) -> SelfPlay:
    obs, actions = 40, 90
    model = build_networks(config, obs, actions)
    model.obs_size, model.num_actions = obs, actions
    arenas = config.env.num_arenas
    agents = [arenas // groups * 2] * groups
    return SelfPlay(config, None, model, torch.device("cpu"), groups, 2, agents, frozen)


def test_the_rlbot_bots_orange_cars_are_not_learned_from_nor_counted_and_its_goals_are_games(
    tmp_path: Path,
) -> None:
    config = settings("[env]\nnum_arenas = 8\ngroups = 2\n[opponents]\ngames = 2\n", tmp_path)
    play = selfplay_of(config, 2)
    assert play.in_use and play.outside is not None and (play.outside.start, play.outside.stop) == (6, 8)
    rows = play.learner_rows
    assert rows is not None
    # Arena i sits in group i % 2 at position i // 2, two cars each: arena 6 is group 0's 4th, 7 group 1's.
    off = [i for i, learns in enumerate(rows.tolist()) if not learns]
    assert off == [3 * 2 + 1, 8 + 3 * 2 + 1], "Orange in arenas 6 and 7"
    assert play.counted_cars() == {6: [True, False], 7: [True, False]}

    def goal(env: int, goal: int) -> SimpleNamespace:
        return SimpleNamespace(env=env, car=0, goal=goal, setter=0)

    play.record([goal(6, 1), goal(7, -1), goal(7, 1), goal(0, 1)], 1000)  # type: ignore[list-item]
    assert play.outside_metrics() == {"rlbot_games": 3, "rlbot_goal_share": pytest.approx(2 / 3)}
    assert play.outside_metrics() == {"rlbot_games": 0, "rlbot_goal_share": ""}, "per iteration"


def test_your_bots_networks_may_be_of_another_size_and_each_one_is_counted(tmp_path: Path) -> None:
    from nitro.selfplay import Frozen

    mine = settings("[model]\npolicy = [24]\nvalue = [24]\n", tmp_path)
    config = settings(
        '[env]\nnum_arenas = 8\ngroups = 2\n[opponents]\nmy_bots = ["a", "b"]\nmy_bots_share = 0.5\n',
        tmp_path,
    )
    _, (start, stop) = config.opponent_arenas()
    assert (start, stop) == (4, 8)
    theirs = build_networks(mine, 40, 90).policy_state_dict()
    frozen = Frozen("my_bots", start, stop, (theirs, theirs), configs=(mine, mine), labels=("a", "b"))
    play = selfplay_of(config, 2, frozen)
    models = [model for _, model in play.frozen_blocks]
    assert len(models) == 2 and all(m.policy[0].out_features == 24 for m in models), "their own size"  # type: ignore[index]
    assert play.frozen_block_of_arena(4) == 0 and play.frozen_block_of_arena(7) == 1

    def goal(env: int, goal: int) -> SimpleNamespace:
        return SimpleNamespace(env=env, car=0, goal=goal, setter=0)

    play.record([goal(4, 1), goal(5, -1), goal(6, 1)], 1000)  # type: ignore[list-item]
    row = play.frozen_metrics()
    assert row["my_bots_games"] == 3 and row["my_bots_a_games"] == 2 and row["my_bots_b_games"] == 1
    assert row["my_bots_a_goal_share"] == 0.5 and row["my_bots_b_goal_share"] == 1.0
    assert my_bots.columns(config) == [
        "my_bots_games", "my_bots_goal_share", "my_bots_a_games", "my_bots_a_goal_share",
        "my_bots_b_games", "my_bots_b_goal_share",
    ]  # fmt: skip
    assert my_bots.label("Racer V2@500") == "racer_v2"


def test_a_bot_that_is_missing_or_reads_another_observation_is_refused_by_name(tmp_path: Path) -> None:
    config = settings('[opponents]\nmy_bots = ["ghost"]\n', tmp_path)
    with pytest.raises(my_bots.MyBotError, match="no bot called 'ghost'"):
        my_bots.frozen_for(config, tmp_path / "runs")


def test_a_bot_brought_over_from_another_framework_plays_as_itself(tmp_path: Path) -> None:
    """Its input map is no layer of the policy, but without it the policy reads other numbers."""
    file = tmp_path / "ported.toml"
    file.write_text("[model]\ninput_map = 30\nshared = [16]\npolicy = [16]\nvalue = [16]\n", encoding="utf-8")
    runs = tmp_path / "runs"
    folder = RunFolder.create(runs, "ported", file)
    ported = build_networks(folder.load_settings(), 40, 90)
    ported.input_map.index.copy_(torch.arange(30).flip(0))
    ported.input_map.scale.uniform_(0.5, 3.0)
    state = {
        "agent_steps": 500,
        "learner": {"model": ported.state_dict()},
        "settings": fixed_settings(folder.load_settings()),
    }
    folder.save_checkpoint(state, 500, keep=5, milestone_steps=0)
    text = '[env]\nnum_arenas = 8\n[opponents]\nmy_bots = ["ported"]\nmy_bots_share = 0.5\n'
    config = settings(text, tmp_path)
    frozen, _ = my_bots.frozen_for(config, runs)
    ((_, plays),) = selfplay_of(config, 1, frozen).frozen_blocks
    seen = torch.randn(50, 40)
    with torch.no_grad():
        assert torch.equal(plays.logits(seen), ported.logits(seen))


@NEEDS_MESHES
@pytest.mark.skipif(BUILT is None, reason="no nitro_bot program (cargo build --release -p nitro_bot)")
def test_training_against_an_rlbot_bot_and_your_own_bot_beside_self_play(tmp_path: Path) -> None:
    """A small bot ('racer') trains one iteration and is exported as an RLBot v5 bot; a second bot (its
    networks twice as wide) then trains with self-play, the racer's exported program in one game (through
    the local port, as RLBot would run it) and the racer's save as one of your bots in two."""
    from nitro.export import export_run
    from nitro.runs import RunFolder
    from nitro.training import TrainingRun

    def written(text: str, name: str) -> tuple[NitroConfig, Path]:
        file = tmp_path / f"{name}.toml"
        file.write_text(text, encoding="utf-8")
        config = parse_toml(text, NitroConfig, file=file, base_dir=tmp_path)
        return dataclasses.replace(
            config, paths=dataclasses.replace(config.paths, collision_meshes=MESHES)
        ), file

    small = (
        '[run]\ndevice = "cpu"\n[env]\nnum_arenas = 8\ngroups = 2\nthreads = 2\n'
        "[ppo]\nsteps_per_iteration = 320\nminibatches = 2\n"
    )
    racer_config, racer_file = written(small + "[model]\npolicy = [16]\nvalue = [16]\n", "racer")
    racer = RunFolder.create(tmp_path / "runs", "racer", racer_file)
    first = TrainingRun(racer_config, racer)
    first.iteration()
    first.checkpoint(continue_after=False)
    first.metrics.close()
    bot = tmp_path / "bots" / "racer"
    export_run(racer, bot, name="Racer", build=False)
    assert BUILT is not None
    shutil.copy2(BUILT, bot / PROGRAM)

    text = (
        small
        + "[model]\npolicy = [32]\nvalue = [32]\n"
        + "[selfplay]\nenabled = true\npast_share = 0.25\nactive_opponents = 1\n"
        + f'[opponents]\ngames = 1\nbot = "{bot.as_posix()}"\nmy_bots = ["racer"]\nmy_bots_share = 0.25\n'
        + "start_seconds = 60\n"
    )
    config, file = written(text, "student")
    assert config.opponent_arenas() == ((3, 4), (4, 6)), "past versions in 6 and 7"
    student = RunFolder.create(tmp_path / "runs", "student", file)
    run = TrainingRun(config, student)
    try:
        assert run.outside is not None and len(run.outside.processes) == 1
        rows = [run.iteration() for _ in range(3)]
        assert all(math.isfinite(float(row["entropy"])) for row in rows)
        assert run.outside.gone() == [], "the bot program kept playing"
        ticks, late = run.outside.late_ticks()
        assert ticks > 0, "the RLBot bot was sent the game and answered"
        assert {"rlbot_games", "rlbot_goal_share", "rlbot_late_share", "my_bots_racer_games"} <= set(rows[-1])
        assert float(rows[-1]["rlbot_late_share"]) <= 0.5, f"{late} of {ticks} ticks answered late"
        learn = run.selfplay.learner_rows
        assert learn is not None and int((~learn).sum()) >= 3, "the bot's and your bot's Orange cars"
        run.checkpoint(continue_after=True)  # the games are rebuilt; the same program plays on
        run.iteration()
        assert run.outside.gone() == [] and run.outside.late_ticks()[0] > ticks
    finally:
        processes = list(run.outside.processes) if run.outside is not None else []
        if run.outside is not None:
            run.outside.stop()  # as the run's end does (TrainingRun._finish)
        run.metrics.close()
    assert all(p.poll() is not None for p in processes), "the bot program does not outlive the run"


def test_the_other_bots_settings_in_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Settings tab's Other bots group: the RLBot bot's folder can be chosen in a window, and your other
    bots are ticked from the runs folder (the bot itself is not offered); a tick is a change waiting for
    Apply, keeping a chosen save (name@steps)."""
    from browser import open_bot, open_chromium, playwright_or_skip
    from nitro.dashboard.api import Api
    from nitro.dashboard.app import page
    from nitro.runs import RunFolder

    sync_api = playwright_or_skip()
    runs = tmp_path / "runs"
    for name in ("learner", "racer", "flicker"):
        RunFolder.create(runs, name, ROOT / "configs" / "presets" / "1v1_starter.toml")
    api = Api(ROOT, runs)
    chosen = tmp_path / "bots" / "element"
    monkeypatch.setattr(Api, "choose_folder", lambda self: {"folder": str(chosen)})
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1440, "height": 920})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab, "learner")
            tab.click("[role=tab][data-tab=settings]")
            tab.click("[data-setgroup=opponents]")
            tab.wait_for_selector("[data-mybot=racer]")
            offered = tab.eval_on_selector_all("[data-mybot]", "els => els.map(e => e.dataset.mybot)")
            assert sorted(offered) == ["flicker", "racer"], "the bot itself is not offered"
            tab.check("[data-mybot=racer]")
            tab.wait_for_function("() => (S.data.pending || {})['opponents.my_bots'] !== undefined")
            assert tab.evaluate("S.data.pending['opponents.my_bots']") == ["racer"]
            tab.click("[data-act=set-pick-bot]")
            tab.wait_for_function("() => (S.data.pending || {})['opponents.bot'] !== undefined")
            assert Path(tab.evaluate("S.data.pending['opponents.bot']")) == chosen
        finally:
            browser.close()
    assert errors == []
