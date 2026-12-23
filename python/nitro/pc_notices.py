"""The training warnings about this PC (its graphics card is full, training slowed), kept in the bot's folder
for its page: the console says them once, and few people read it. Display only."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

from nitro.exploiter_folders import write_json

FILE = "pc_notices.json"
# How each one kept starts, as the trainer (nitro.training, nitro.trainer, nitro.health) says
# it.
KINDS = {
    "The graphics card's memory is nearly full": "memory",
    "The graphics card ran out of memory during learning": "out_of_memory",
    "Training slowed to ": "slow",
}


def keep(folder: Path, notices: list[str]) -> None:
    """Notes those of an iteration's `notices` that are about the PC; a full disk never stops training."""
    kinds = [kind for text in notices for start, kind in KINDS.items() if text.startswith(start)]
    if not kinds:
        return
    now = time.time()
    with contextlib.suppress(OSError):
        write_json(folder / FILE, {"notices": [*read(folder), *({"kind": k, "at": now} for k in kinds)][-5:]})


def read(folder: Path) -> list[dict[str, str | float]]:
    """{"kind", "at" (time.time())} each, the oldest first."""
    try:
        found = json.loads((folder / FILE).read_text(encoding="utf-8"))["notices"]
        return [{"kind": str(n["kind"]), "at": float(n["at"])} for n in found]
    except (OSError, ValueError, KeyError, TypeError):
        return []
