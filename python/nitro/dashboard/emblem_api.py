"""The arena pictures behind a bot's big emblem, for the page (`web/13_arena.js`)."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from nitro import problems
from nitro.dashboard.safe import problem

ARENA = Path(__file__).with_name("emblems") / "arena"


@lru_cache(maxsize=1)
def _pictures() -> dict[str, Any]:
    names = ("base", "tint", "paint")
    about: dict[str, Any] = json.loads((ARENA / "arena.json").read_text(encoding="utf-8"))
    return about | {name: base64.b64encode((ARENA / f"{name}.webp").read_bytes()).decode() for name in names}


class EmblemApi:
    def arena_pictures(self) -> dict[str, Any]:
        """The pictures (WebP, base64), their size and where an emblem's points land on them. Without them the
        page keeps its plain dark panel."""
        try:
            return _pictures()
        except (OSError, ValueError) as err:
            found = problem(err, "arena_pictures")
            return problems.Problem("The arena pictures could not be read.", found.details).view()
