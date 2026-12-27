"""A project's own reward classes brought over: each turned into a formula reward, compared with the original
on real games, and said in one line of the report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nitro.reward_reader.check import CLOSE, Checked, Games, check
from nitro.reward_reader.translate import Project, Turned, translate

RLGYM = ("rlgym", "rlgym_sim", "rlgym_tools")


@dataclass
class Brought:
    """One reward: its settings (None: it cannot come), and what the report says."""

    turned: Turned
    checked: Checked | None = None
    block: dict[str, Any] | None = None
    exact: list[str] = field(default_factory=list)
    near: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)


class Bringer:
    """Turns the rewards of one project, for games of `team_size` and `tick_skip`."""

    def __init__(
        self,
        project: Path,
        team_size: int,
        tick_skip: int,
        meshes: Path | None = None,
        compare: bool = True,
        cpp: bool = False,
    ) -> None:
        self.project = Project(project, cpp=cpp)
        self.tick_skip = tick_skip
        self.games = Games(team_size, tick_skip, meshes=meshes) if compare else None
        self.titles: set[str] = set()

    def edited(self, name: str, args: Any, named: dict[str, Any]) -> tuple[bool, str]:
        """Whether the project's copy of the framework's reward `name` pays something else than `named`,
        NitroLearn's own; or why that cannot be told ("" when there is no copy, or it is the same)."""
        cls = self.project.find(name)
        if cls is None or self.games is None:
            return False, ""
        turned = translate(self.project, cls, args, tick_skip=self.tick_skip)
        if turned.block is None:
            return False, f"{turned.where()}: {turned.problem}"
        try:
            theirs = self.games.pay([turned.block])
            apart = np.abs(theirs - self.games.pay([named])).max()
        except (RuntimeError, OSError, ValueError) as err:  # no arena meshes here, say
            return False, f"no test games could be played ({err})"
        return bool(apart > CLOSE * max(np.abs(theirs).max(), 1e-3)), ""

    def bring(
        self, name: str, module: str = "", args: Any = (), kwargs: Any = None, weight: float = 1.0
    ) -> Brought:
        cls = self.project.find(name, module)
        if cls is None:
            where = f" of {module}" if module.split(".")[0] in RLGYM else ""
            why = f"{name}{where}: its code is not in the project folder"
            return Brought(Turned(name, problem=why), left=[why])
        turned = translate(self.project, cls, args, kwargs, weight=weight, tick_skip=self.tick_skip)
        said = f"{name} ({turned.where()})"
        if turned.block is None:
            return Brought(turned, left=[f"{said}: {turned.problem}"])
        title, n = turned.block["title"], 2
        while turned.block["title"] in self.titles:  # the same class twice, made with other values
            turned.block["title"], n = f"{title}_{n}", n + 1
        self.titles.add(turned.block["title"])
        out = Brought(turned, block=turned.block)
        line = f"Your reward {said} x {weight:g} -> the formula reward {turned.block['title']}"
        try:
            out.checked = check(self.games, self.project, cls, turned, args, kwargs) if self.games else None
        except (RuntimeError, OSError, ValueError) as err:  # no arena meshes here, say
            out.checked = Checked(0, 0, 0.0, 0.0, f"no test games could be played ({err})")
        found = out.checked
        if found is not None and found.same:
            out.exact.append(f"{line}: the same pay as your code at all {found.moments:,} moments compared.")
        elif found is not None and not found.problem and found.largest > 0:
            out.block = None
            self.titles.discard(turned.block["title"])
            out.left.append(
                f"{said}: its formula did not pay the same as your code (up to {found.largest:.3g} apart), "
                "so it is left out."
            )
            return out
        elif found is not None and not found.problem:
            out.near.append(
                f"{line}: neither paid anything in the test games, so watch what it pays at first."
            )
        else:
            why = f" ({found.problem})" if found is not None else ""
            out.near.append(f"{line}. It could not be compared with your code{why}.")
        out.near += [f"{name}: {text}" for text in turned.close]
        return out


def toml_lines(block: dict[str, Any], value: Any) -> list[str]:
    """A formula reward as a settings file writes it, its variables and terms as tables of their own (`value`:
    how one value is written)."""
    lines = ["[[rewards]]"]
    lines += [f"{k} = {value(v)}" for k, v in block.items() if k not in ("vars", "terms")]
    for part in ("vars", "terms"):
        for item in block.get(part, []):
            lines += ["", f"[[rewards.{part}]]", *(f"{k} = {value(v)}" for k, v in item.items())]
    return lines
