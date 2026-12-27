"""Going back to an earlier save with a real trainer: it trains on exactly as after a
rollback by hand, starts with run.missing_data = "stop" in either direction, and two trainings swap with
nothing lost."""

from __future__ import annotations

import csv
import dataclasses
import logging
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from goback_runs import parts, tree
from nitro import goback
from nitro.health import TrainingProblem
from nitro.runs import RunFolder
from test_dashboard import MESHES, NEEDS_MESHES

pytestmark = NEEDS_MESHES

TEXT = """
[run]
seed = 7
device = "cpu"
precision = "fp32"
deterministic = true
keep_checkpoints = 2
milestone_steps = 1280
missing_data = "stop"
[env]
num_arenas = 8
threads = 2
[terminals]
no_touch_seconds = 2
[model]
policy = [16]
value = [16]
[ppo]
steps_per_iteration = 320
minibatches = 2
[selfplay]
enabled = true
past_share = 0.5
active_opponents = 2
pool_size = 4
[[rewards]]
name = "goal"
weight = 10.0
[[state_setters]]
name = "kickoff"
[[state_setters]]
name = "random"
"""


@pytest.fixture(autouse=True)
def as_before() -> Iterator[None]:
    from nitro.training import configure_determinism

    threads = torch.get_num_threads()
    yield
    configure_determinism(False)
    torch.set_num_threads(threads)


def train(folder: RunFolder, until: int) -> None:
    """Trains on from the newest save, saving every iteration, with a past version taken at each."""
    from nitro.training import TrainingRun

    while (state := folder.load_latest()) is None or state["agent_steps"] < until:
        config = folder.load_settings(state)
        config = dataclasses.replace(
            config,
            paths=dataclasses.replace(config.paths, collision_meshes=MESHES),
        )
        run = TrainingRun(config, folder, state)
        run.selfplay.config = dataclasses.replace(config.selfplay, snapshot_steps=320)  # the least is 1M
        if state is None:
            run.selfplay.next_snapshot_steps = 320
        run.run(threading.Event(), until_steps=(state["agent_steps"] if state else 0) + 320)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A bot trained for 3,200 steps: it kept its newest two saves and the first of each 1,280."""
    from nitro.training import configure_determinism

    runs = tmp_path_factory.mktemp("trained")
    (runs / "own.toml").write_text(TEXT, encoding="utf-8")
    folder = RunFolder.create(runs, "Buzz", runs / "own.toml")
    train(folder, 3200)
    configure_determinism(False)
    assert saves(folder.root) == [320, 1280, 2560, 2880, 3200]
    return folder.root


def saves(root: Path) -> list[int]:
    return [int(p.name) for p in RunFolder(root).complete_checkpoints()]


def rows(root: Path) -> list[dict[str, str]]:
    with (root / "metrics.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def copied(trained: Path, to: Path) -> RunFolder:
    return RunFolder(Path(shutil.copytree(trained, to / "Buzz")))


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def test_training_on_is_the_same_as_after_a_rollback_by_hand(trained: Path, tmp_path: Path) -> None:
    here, by_hand = copied(trained, tmp_path / "a"), copied(trained, tmp_path / "b")
    goback.go_back(here.root, 1280)
    for path in [*by_hand.checkpoints.iterdir(), *(by_hand.root / "pool").glob("*.pt")]:
        if int(path.stem) > 1280:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    by_hand.settings.write_text(TEXT.replace('"stop"', '"warn"'), encoding="utf-8")  # or it refuses: below
    for folder in (here, by_hand):
        train(folder, 1920)
    a, b = here.load_latest(), by_hand.load_latest()
    assert a is not None and b is not None and a["agent_steps"] == b["agent_steps"] == 1920
    for part in ("learner", "selfplay", "rng_cpu", "iterations"):
        assert same(a[part], b[part]), part
    timed = ("seconds", "steps_per_second", "_ms", "memory", "time", "wait", "_mb", "util", "share_of")
    for mine, theirs in zip(rows(here.root), rows(by_hand.root), strict=True):
        differ = [k for k in mine if mine[k] != theirs[k] and not any(word in k for word in timed)]
        assert not differ, (mine["agent_steps"], {k: (mine[k], theirs[k]) for k in differ})


def test_a_bot_that_stops_when_data_is_missing_starts_after_going_back_and_after_putting_back(
    trained: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Review finding 4: the past versions one training dropped are gone in the other one too."""
    folder = copied(trained, tmp_path)
    root = folder.root
    rated = set(map(int, folder.load_checkpoint(1280)["selfplay"]["ratings"]))
    there = {int(p.stem) for p in (root / "pool").glob("*.pt")}
    assert rated - there, "versions the save rates were pruned as it trained on: the case at hand"
    plan = goback.plan(root, 1280)
    assert plan["lost_versions"] == len(rated - there)
    first = goback.go_back(root, 1280)
    with caplog.at_level(logging.INFO, logger="nitro"):
        train(folder, 1600)
    said = [r for r in caplog.records if "no longer in Buzz/pool/" in r.getMessage()]
    assert said and all(r.levelname == "INFO" for r in said)
    assert "went back to an earlier save once" in said[0].getMessage()

    for path in sorted((root / "pool").glob("*.pt"))[:1]:  # pruned as the new training goes on
        path.unlink()
    goback.put_back(root, first)
    train(folder, 3520)
    assert saves(root)[-1] == 3520

    (root / "pool" / f"{3200:012d}.pt").unlink()  # lost some other way: after every save it went back to
    with pytest.raises(TrainingProblem, match="not in Buzz/pool/"):
        train(folder, 3840)


def test_it_starts_with_every_past_version_gone_only_when_going_back_left_it_so(
    trained: Path, tmp_path: Path
) -> None:
    """The review keeps the warning for an empty pool; but going back far empties it by itself."""
    folder = copied(trained, tmp_path)
    for path in (folder.root / "pool").glob("*.pt"):
        if int(path.stem) <= 1280:
            path.unlink()
    goback.go_back(folder.root, 1280)
    assert not list((folder.root / "pool").glob("*.pt"))
    train(folder, 1600)
    assert saves(folder.root)[-1] == 1600

    lost = copied(trained, tmp_path / "lost")
    goback.go_back(lost.root, 1280)
    assert list((lost.root / "pool").glob("*.pt"))
    for path in (lost.root / "pool").glob("*.pt"):
        path.unlink()
    with pytest.raises(TrainingProblem, match="holds no past versions"):
        train(lost, 1600)


def test_with_other_rewards_since_both_trainings_keep_every_number(trained: Path, tmp_path: Path) -> None:
    folder = copied(trained, tmp_path)
    root = folder.root
    old, before = rows(root), tree(root)
    first = goback.go_back(root, 1280)
    text = folder.settings.read_text(encoding="utf-8").replace("weight = 10.0", "weight = 20.0")
    folder.settings.write_text(text + '\n[[rewards]]\nname = "touch_ball"\nweight = 1.0\n', encoding="utf-8")
    train(folder, 1920)
    new, every = rows(root), parts(root)
    assert set(new[0]) - set(old[0]), "the new reward has columns of its own"

    second = goback.put_back(root, first)
    assert second and parts(root) == every and saves(root) == [320, 1280, 2560, 2880, 3200]
    joined = rows(root)
    assert [{k: row[k] for k in old[0]} for row in joined] == old
    now = tree(root)
    changed = {k for k in before if now.get(k) != before[k]}
    assert changed == {"metrics.csv", "timeline.jsonl"}, "under both sets of columns; the rest as it was"
    train(folder, 3520)
    assert int(rows(root)[-1]["agent_steps"]) == 3520, "and it trains on"

    goback.put_back(root, second)
    assert saves(root)[-1] == 1920 and "touch_ball" in folder.settings.read_text(encoding="utf-8")
    again = rows(root)
    assert [{k: row[k] for k in new[0]} for row in again] == new
    train(folder, 2240)
    assert int(rows(root)[-1]["agent_steps"]) == 2240


def test_the_next_start_notes_the_settings_it_really_changed(trained: Path, tmp_path: Path) -> None:
    from nitro.dashboard import changes

    folder = copied(trained, tmp_path)
    text = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(text.replace("weight = 10.0", "weight = 30.0"), encoding="utf-8")
    train(folder, 3520)
    assert [(m["steps"], m["lines"]) for m in changes.marks(folder)] == [(3200, ["Goal 10 -> 30"])]
    goback.go_back(folder.root, 1280, "save")
    train(folder, 1600)
    assert changes.marks(folder) == [], "it trains with that save's settings: nothing changed"
    goback.go_back(folder.root, 320, "today")
    folder.settings.write_text(text.replace("weight = 10.0", "weight = 5.0"), encoding="utf-8")
    train(folder, 640)
    assert [(m["steps"], m["lines"]) for m in changes.marks(folder)] == [(320, ["Goal 10 -> 5"])]
