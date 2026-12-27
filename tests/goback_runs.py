"""A made-up run folder holding every kind of file a long bot has, for the tests of going back, and a
disk that fails at the n-th thing done to it."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
import torch

from nitro import exploiter_folders as ef
from nitro.runs import RunFolder, all_settings, fixed_settings

TEXT = """# my own notes about this bot
[run]
device = "cpu"
seed = 3   # lucky

[model]
policy = [16]
value = [16]

[ppo]
entropy = 0.01  # explores

[selfplay]
enabled = true

[[rewards]]
name = "goal"
weight = 10.0

[[state_setters]]
name = "kickoff"
"""
STEPS = tuple(range(320, 3201, 320))  # the iterations
SAVES = (640, 1280, 1920, 2560, 3200)
TO = 1280  # the save the tests go back to


def write_save(folder: RunFolder, steps: int, rated: tuple[int, ...] = (), **more: Any) -> Path:
    """A save at `steps` that reads as one and knows the run's settings."""
    config = folder.load_settings()
    state = {
        "agent_steps": steps,
        "settings": fixed_settings(config),
        "all_settings": all_settings(config),
        "selfplay": {"ratings": {s: [25.0, 8.0] for s in rated}},
        "learner": {"model": {"w": torch.full((4,), float(steps))}},
        **more,
    }
    path = folder.checkpoints / f"{steps:012d}"
    path.mkdir(parents=True)
    torch.save(state, path / "state.pt")
    return path


def write_log(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def exploiter(root: Path, number: int, paused_at: int, retired_at: int | None = None) -> None:
    folder = root / ef.FOLDER / str(number)
    (folder / "checkpoints").mkdir(parents=True)
    (folder / ef.POLICY).write_bytes(b"policy %d" % number)
    retired = ef.Retired(retired_at, 10, 9, 0.5, 1.0) if retired_at else None
    ef.write_info(ef.Exploiter(number, paused_at, True, RunFolder(folder), None, retired))


def make(runs: Path, name: str = "Buzz") -> RunFolder:
    """A bot at 3,200 steps with every file kind, five saves and three exploiters (one beaten later)."""
    runs.mkdir(parents=True, exist_ok=True)
    settings = runs.parent / f"{name}.toml"
    settings.write_text(TEXT, encoding="utf-8")
    folder = RunFolder.create(runs, name, settings)
    root = folder.root
    for steps in SAVES:
        write_save(folder, steps, rated=tuple(s for s in STEPS if s <= steps))
    for steps in STEPS:
        (root / "pool").mkdir(exist_ok=True)
        (root / "pool" / f"{steps:012d}.pt").write_bytes(b"version %d" % steps)
    train_on(folder, 0, 3200)
    J = lambda file, data: (root / file).write_text(json.dumps(data), encoding="utf-8")  # noqa: E731
    J("strength.json", {
        "anchors": [{"agent_steps": 640, "rating": 0.0}, {"agent_steps": 2560, "rating": 80.0}],
        "ratings": [{"agent_steps": s, "rating": s / 10, "low": s / 10 - 9, "high": s / 10 + 9,
                     "matches": [{"anchor": 640, "won": 9, "lost": 3, "draws": 0}]} for s in SAVES[1:]],
    })  # fmt: skip
    write_log(root / "skills.csv", ["when", "agent_steps", "task"], [["x", 640, "shot"], ["x", 2560, "shot"]])
    J("weakness.json", [{"agent_steps": 640}, {"agent_steps": 2880}])
    J("gauntlet.json", [{"agent_steps": 1280, "lines": []}, {"agent_steps": 3200, "lines": []}])
    J("wandb_run.json", {"id": "abc", "sent_until": 3200})
    J("farming.json", {"game": "x", "blocks": []})
    J("lesson_progress.json", {})
    (root / "report.html").write_text("report", encoding="utf-8")
    line = lambda steps, **more: json.dumps({"steps": steps, **more}) + "\n"  # noqa: E731
    change = [{"key": "ppo.entropy", "from": "0.02", "to": "0.01"}]
    (root / "settings_history.jsonl").write_text(
        "".join(line(s, at=1, was="", now="", changes=change) for s in (640, 1280, 2560)), encoding="utf-8"
    )
    exploiter(root, 1, 640, retired_at=2560)
    exploiter(root, 2, 1280)
    exploiter(root, 3, 2560)
    ef.write_next(root, 3840)
    return folder


def train_on(folder: RunFolder, after: int, until: int, columns: tuple[str, ...] = ("reward",)) -> None:
    """The rows training from `after` to `until` writes (the header anew when its columns changed)."""
    header = ["iteration", "agent_steps", *columns]
    file = folder.metrics
    old = list(csv.DictReader(file.open(newline="", encoding="utf-8"))) if file.is_file() else []
    share = {c: 0.5 if c == "reward" else 0.25 for c in columns}
    new = [{"iteration": s // 320, "agent_steps": s, **{c: s * share[c] for c in columns}}
           for s in range(after + 320, until + 1, 320)]  # fmt: skip
    header += [c for c in (old[0] if old else {}) if c not in header]
    write_log(file, header, [[row.get(c, "") for c in header] for row in [*old, *new]])
    games = folder.root / "pool" / "games.csv"
    rows = [[s, 320, k % 2, 25.1, 24.2] for s in range(after + 320, until + 1, 320) for k in range(3)]
    before = games.read_bytes() if games.is_file() else b""
    write_log(games, ["agent_steps", "snapshot_steps", "learner_scored", "learner_mu", "snapshot_mu"], rows)
    if before:
        games.write_bytes(before + games.read_bytes().split(b"\r\n", 1)[1])


def tree(root: Path) -> dict[str, str]:
    """Every file of the bot but what going back adds: its content."""
    own = ("set-aside/", "went_back.jsonl", "train.log", "running.json", "going_back.json.partial")
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not (name := path.relative_to(root).as_posix()).startswith(own)
    }


def parts(root: Path) -> list[str]:
    """What must never get lost: every save, past version and exploiter, wherever in the bot's folder."""
    return sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.pt"))


class Crash(BaseException):
    """The PC goes off."""


@contextmanager
def crash_at(count: int, root: Path) -> Iterator[list[str]]:
    """The PC goes off just before the `count`-th thing done to the disk (0: never); a copy it goes off in is
    left half written. Yields the names of what was done."""
    done: list[str] = []
    off = False

    def failing(name: str, real: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal off
            if off:
                raise Crash(name)
            done.append(name)
            if len(done) == count:
                off = True
                if name == "copyfileobj":
                    args[1].write(args[0].read()[:-7])
                    args[1].flush()
                raise Crash(name)
            return real(*args, **kwargs)

        return call

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(root.parent.parent))  # what it leaves goes with the test's
        for name in ("replace", "rename", "truncate", "unlink", "rmdir", "mkdir", "fsync"):
            patch.setattr(os, name, failing(name, getattr(os, name)))
        patch.setattr(shutil, "copyfileobj", failing("copyfileobj", shutil.copyfileobj))
        with suppress(Crash):
            yield done
    left = root / "running.json"
    if left.is_file():  # its process is gone with the PC
        left.write_text(json.dumps(json.loads(left.read_text() or "{}") | {"pid": 0}), encoding="utf-8")


def refuse(monkeypatch: pytest.MonkeyPatch, part: str) -> None:
    """Windows will not move what has `part` in its path: another program has a file open in it."""
    real = os.replace

    def held(source: Any, target: Any) -> None:
        if part in str(source) and "partial" not in str(source):
            raise PermissionError(13, "The process cannot access the file", str(source))
        real(source, target)

    monkeypatch.setattr(os, "replace", held)
