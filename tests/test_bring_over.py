"""A bot made with another trainer found in one folder (`nitro.bring_over`), RLGym 2's projects, and a
bot that starts from zero with a project's rewards."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from nitro import bring_over, rlgym_source
from nitro import rlgym_import as ri
from nitro.runs import RunFolder
from test_rlgym_import import PROJECT, fixture

HERE = Path(__file__).parent
SECOND = HERE / "fixtures" / "rlgym" / "second"
GIGALEARN = HERE / "fixtures" / "gigalearn"
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", HERE.parent / "collision_meshes"))
needs_meshes = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason="no collision meshes")


def rlgym_bot(folder: Path) -> Path:
    shutil.copytree(PROJECT, folder)
    fixture.write(folder / "data", 89)
    return folder


def test_a_folder_gives_its_saves_and_the_code_that_trains(tmp_path: Path) -> None:
    bot = rlgym_bot(tmp_path / "my bot ü")
    (bot / "venv" / "x").mkdir(parents=True)
    (bot / "venv" / "x" / "learner.py").write_text("Learner(f)")
    (bot / "watch.py").write_text("import rlgym_sim\nrlgym_sim.make()\n")
    found = bring_over.find(bot)
    (save,) = found.saves
    assert (save.kind, save.trainer, save.steps, save.count) == ("rlgym", "RLGym-PPO", 654321, 1)
    assert found.code["rlgym"] == [bot / "bot.py"], "not the one that only watches, not the venv's"
    assert found.whole and found.view()["saves"][0]["name"].startswith("data/checkpoints/")


def test_the_newest_of_several_bots_and_saves_comes_first(tmp_path: Path) -> None:
    bot = rlgym_bot(tmp_path / "bot")
    first = next((bot / "data" / "checkpoints").iterdir())
    shutil.copytree(first / "654321", first / "2000000")
    second = shutil.copytree(first, first.with_name("rlgym-ppo-run-2"))
    os.utime(second / "2000000", (2_000_000_000, 2_000_000_000))
    found = bring_over.find(bot)
    assert [s.newest.parent.name for s in found.saves] == [second.name, first.name]
    assert found.saves[0].newest.name == "2000000" and found.saves[0].count == 2


def test_a_save_chosen_itself_finds_the_code_above_it(tmp_path: Path) -> None:
    bot = rlgym_bot(tmp_path / "bot")
    found = bring_over.find(next((bot / "data" / "checkpoints").iterdir()))
    assert found.saves and found.code["rlgym"] == [bot / "bot.py"]


def test_gigalearn_and_rlgym_learn_are_told_apart(tmp_path: Path) -> None:
    found = bring_over.find(GIGALEARN)
    assert {s.trainer for s in found.saves} == {"GigaLearn"} and found.code["gigalearn"]
    learn = shutil.copytree(SECOND, tmp_path / "learn")
    fixture.write(learn, 92, learn=True)
    found = bring_over.find(learn)
    assert [s.trainer for s in found.saves] == ["rlgym-learn"] and found.saves[0].steps == 654321
    assert found.code["rlgym"] == [learn / "train.py"]
    assert not bring_over.find(tmp_path / "nothing-here").saves


def test_a_whole_disk_is_not_looked_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bring_over, "SECONDS", -1.0)
    assert not bring_over.find(rlgym_bot(tmp_path / "bot")).whole


def test_an_rlgym_2_project_is_read_across_its_files() -> None:
    source = rlgym_source.read(SECOND / "train.py")
    assert source.second and source.folder == SECOND and source.env_file == SECOND / "src" / "env.py"
    wanted = {
        "ts_per_iteration": 100_000,
        "ppo_epochs": 2,
        "gae_gamma": 0.995,
        "policy_lr": 5e-5,
        "critic_lr": 6e-5,
    }
    assert wanted.items() <= source.learner.items()
    assert [c.name for c in source.truncations] == ["AnyCondition"] and not source.unread


@needs_meshes
def test_a_bot_whose_networks_cannot_go_on_starts_afresh_with_its_rewards(tmp_path: Path) -> None:
    learn = shutil.copytree(SECOND, tmp_path / "learn")
    save = fixture.write(learn, 92, learn=True)
    runs = tmp_path / "runs"
    refused = ri.import_bot(save, learn, "new", runs, meshes=MESHES)
    assert refused.run is None and refused.plan.fresh and not runs.exists(), "only when it is asked for"
    report = ri.import_bot(save, learn, "new", runs, fresh=True, meshes=MESHES)
    assert report.run is not None and report.fresh
    folder = RunFolder(report.run)
    config = folder.load_settings()
    assert [r.title for r in config.rewards] == [  # type: ignore[union-attr]
        "in_air_reward",
        "speed_toward_ball_reward",
        "goal_reward",
        "touch_reward",
    ]
    assert [r.weight for r in config.rewards] == [0.002, 0.01, 10, 1]
    assert config.env.tick_skip == 8 and config.env.team_size == 1
    assert config.terminals.no_touch_seconds == 30 and config.terminals.max_episode_seconds == 300
    assert config.model.policy == (32, 24) and config.model.input_map == 0
    assert not folder.complete_checkpoints()
    assert "starts from zero" in (report.run / "imported.txt").read_text(encoding="utf-8")
    assert sum("the same pay as your code" in line for line in report.plan.exact) == 4


def test_code_without_a_save_can_start_afresh_too(tmp_path: Path) -> None:
    plan = ri.build_plan(None, rlgym_source.read(PROJECT))
    assert plan.fresh and plan.network == ["No save of its networks was found."]


def test_uneven_teams_are_said(tmp_path: Path) -> None:
    learn = shutil.copytree(SECOND, tmp_path / "learn")
    env = learn / "src" / "env.py"
    env.write_text(env.read_text().replace("team_size if spawn_opponents else 0", "2"))
    plan = ri.build_plan(None, rlgym_source.read(learn))
    assert not plan.fresh and "Its games are 1 against 2" in plan.refused[0]
