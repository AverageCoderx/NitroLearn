"""Finds a bot made with another trainer in one folder: its saves, the code that trains it and which
trainer it is, so that nobody has to know where a trainer puts things. Only looks; reads no more than the
names of files and the start of code files."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nitro.gigalearn_import import find_save as gigalearn_save
from nitro.gigalearn_source import _ours as own_cpp
from nitro.reward_reader.project import SKIPPED
from nitro.rlgym_import import _rlgym_learn, _rlgym_ppo

SECONDS = 8.0  # how long a look may take: somebody may choose a whole disk
DEEPEST = 7
UPWARD = 3  # a save chosen itself: the code is at most this many folders above it
_SKIPPED = {*SKIPPED, "build", "out", ".git", ".vs", "wandb", "collision_meshes", "Windows", "$Recycle.Bin"}
_MAKES_PY = re.compile(r"\b(Learner|LearningCoordinator|RLGym)\s*\(|\brlgym(_sim)?\.make\s*\(")
_TRAINS_PY = re.compile(r"\b(Learner|LearningCoordinator)\s*\(")
_MAKES_CPP = re.compile(r"\bLearnerConfig\b")


@dataclass
class Saves:
    """The saves of one bot (one training): the newest is the one to bring over."""

    kind: str  # "gigalearn" or "rlgym"
    trainer: str
    newest: Path
    count: int
    steps: int
    when: float

    def view(self, root: Path) -> dict[str, Any]:
        return {
            "path": str(self.newest),
            "name": _below(self.newest.parent, root),
            "trainer": self.trainer,
            "kind": self.kind,
            "steps": self.steps,
            "saves": self.count,
            "when": self.when,
        }


@dataclass
class Found:
    root: Path
    saves: list[Saves] = field(default_factory=list)  # newest first
    code: dict[str, list[Path]] = field(default_factory=lambda: {"gigalearn": [], "rlgym": []})
    whole: bool = True  # False: the time was up before everything was looked at

    def view(self) -> dict[str, Any]:
        return {
            "folder": str(self.root),
            "saves": [s.view(self.root) for s in self.saves],
            "code": {
                k: [{"path": str(p), "name": _below(p, self.root)} for p in v] for k, v in self.code.items()
            },
            "whole": self.whole,
        }


def _below(path: Path, root: Path) -> str:
    try:
        name = path.relative_to(root).as_posix()
    except ValueError:
        return str(path)
    return root.name if name == "." else name


def find(folder: Path) -> Found:
    """What `folder` holds. A save or a checkpoints folder chosen itself is fine too: the code is then looked
    for in the folders above it."""
    until = time.monotonic() + SECONDS
    out = _look(folder, until)
    above = folder
    for _ in range(UPWARD):
        if not out.saves or any(out.code[s.kind] for s in out.saves):
            break
        if above.parent == above or above.parent == Path.home():
            break
        above = above.parent
        out.code = _look(above, until).code
    return out


def _look(root: Path, until: float) -> Found:
    out = Found(root)
    seen: dict[tuple[Path, str], list[Path]] = {}
    for place, folders, files in os.walk(root):
        here = Path(place)
        if time.monotonic() > until:
            out.whole = False
            break
        depth = len(here.relative_to(root).parts)
        kind = _save_kind(here, set(files), folders)
        if kind:
            seen.setdefault((here.parent, kind), []).append(here)
            folders.clear()
            continue
        folders[:] = [
            f for f in sorted(folders) if depth < DEEPEST and f not in _SKIPPED and not f.startswith(".")
        ]
        for name in sorted(files):
            if name.endswith(".py"):
                if _holds(here / name, _MAKES_PY):
                    out.code["rlgym"].append(here / name)
            elif (
                name.endswith((".cpp", ".cc"))
                and own_cpp(here / name, root)
                and _holds(here / name, _MAKES_CPP)
            ):
                out.code["gigalearn"].append(here / name)
    for (_, trainer), found in seen.items():
        newest = max(found, key=_order)
        kind = "gigalearn" if trainer == "GigaLearn" else "rlgym"
        out.saves.append(Saves(kind, trainer, newest, len(found), _steps(newest, trainer), _when(newest)))
    out.saves.sort(key=lambda s: s.when, reverse=True)
    out.code = {kind: _likeliest(files) for kind, files in out.code.items()}
    return out


def _save_kind(folder: Path, files: set[str], folders: list[str]) -> str:
    if "PPO_POLICY.pt" in files and _rlgym_ppo(folder):
        return "RLGym-PPO"
    if "ppo_learner" in folders and _rlgym_learn(folder):
        return "rlgym-learn"
    if any(f.upper().endswith(".LT") for f in files):
        try:
            return "GigaLearn" if gigalearn_save(folder) == folder else ""
        except (ValueError, OSError):
            return ""
    return ""


def _order(save: Path) -> tuple[int, float]:
    return (int(save.name) if save.name.isdigit() else -1, _when(save))


def _when(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _steps(save: Path, trainer: str) -> int:
    """How far the bot had come, for telling several apart; 0 when the save does not say."""
    file, key = {
        "RLGym-PPO": ("BOOK_KEEPING_VARS.json", "cumulative_timesteps"),
        "rlgym-learn": ("ppo_agent.json", "cumulative_timesteps"),
        "GigaLearn": ("RUNNING_STATS.json", "total_timesteps"),
    }[trainer]
    try:
        return int(json.loads((save / file).read_text(encoding="utf-8")).get(key, 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return int(save.name) if trainer == "GigaLearn" and save.name.isdigit() else 0


def _text(file: Path) -> str:
    try:
        with file.open(encoding="utf-8", errors="replace") as f:
            return f.read(400_000)
    except OSError:
        return ""


def _holds(file: Path, what: re.Pattern[str]) -> bool:
    return bool(what.search(_text(file)))


def _likeliest(files: list[Path]) -> list[Path]:
    """The files that start a training (those that only make games, when none does), the one changed last
    first."""
    trains = [p for p in files if p.suffix != ".py" or _holds(p, _TRAINS_PY)]
    return sorted(trains or files, key=_when, reverse=True)
