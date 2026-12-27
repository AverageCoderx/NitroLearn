"""The ready-trained bot that comes with NitroLearn: a pack (`nitro pack`) in configs/ready-bots, which one
button of the Bots page adds as a bot of the user's own and shows playing. Everything about it is hidden while
the pack is not there, as in a checkout made before it was added."""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from nitro import pack
from nitro.dashboard.bots import bot_folders
from nitro.runs import RunFolder

TITLE = "Lyncoya Mini"  # the one place its name is written: everything that shows it reads it from here
NAME = TITLE.replace(" ", "-")  # what it is called among the bots
FOLDER = pack.ROOT / "configs" / "ready-bots"
# Not *.nitropack.zip: .gitignore lists those as the user's own, and an update leaves the user's files alone.
FILE = FOLDER / "ready-bot.zip"
CARD = FOLDER / "ready-bot.json"  # made with the pack: its SHA-256 and what it scored in our test games
RUN = "ready-bot"  # the bot's name inside the pack
STARTED_FROM = "NitroLearn's ready-trained bot"  # what its save says it started from, for its page


def keep_original(folder: RunFolder) -> None:
    """Marks the save the ready-trained bot came with, so that training on never pushes it out; nothing for
    another bot, one whose save is gone, or one marked already."""
    steps = _card().get("steps")
    if not isinstance(steps, int) or RunFolder.kept_words(folder.checkpoints / f"{steps:012d}") is not None:
        return
    with contextlib.suppress(OSError, ValueError, pack.PackError):
        if _here([folder]):
            folder.keep_save(steps, "as it came with NitroLearn")


def _card() -> dict[str, Any]:
    try:
        card = json.loads(CARD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return card if isinstance(card, dict) else {}


def check() -> None:
    """Raises PackError when the pack is not the one NitroLearn was released with."""
    try:
        found = hashlib.sha256(FILE.read_bytes()).hexdigest()
    except OSError:
        found = ""
    if not found or found != _card().get("sha256"):
        raise pack.PackError(
            "NitroLearn's ready-trained bot file is missing or damaged: update NitroLearn (App settings) or "
            "install it again to get it back"
        )


def about() -> list[str]:
    """What it is, in short paragraphs: the note it comes with."""
    goals = _card().get("goals") or {}
    chaser, goalie = goals.get("chaser"), goals.get("goalie")
    scored = (
        f" In our test games it scored {int(chaser * 100)}% of the goals against a scripted ball chaser and "
        f"{int(goalie * 100)}% against a scripted goalie."  # rounded down: nearly all is not 100%
        if isinstance(chaser, float) and isinstance(goalie, float)
        else ""
    )
    return [
        f"{TITLE} is a starter bot for 1v1 that is already trained. Watch it, play against it in RLBot "
        "today, or train it further. Strong bots still beat it easily.",
        "Trained further, it plays worse and worse for now (measured: 28% of the goals against itself as it "
        "came after 0.9 million more steps, 7% after 4.2 million). The save it came with is kept for good, "
        "and one press on its page brings it back: Go back to how it came.",
        f"It learned by copying a bigger bot, then trained on with the 1v1 starter's rewards.{scored}",
        "Treat it as a bot you trained yourself: use it, change it, train it further and share it. Never use "
        "it, or a bot made from it, in online matches against real players.",
    ]


@cache
def _made_by(info: Path, changed: int) -> object:
    """The pack the bot of this run.json came from (None: from none), read again when the file changes."""
    try:
        found = json.loads(info.read_text(encoding="utf-8"))
        return found.get("pack_id") if isinstance(found, dict) else None
    except (OSError, ValueError):
        return None


def _here(folders: Sequence[RunFolder]) -> str:
    """The name of the bot that came from this pack, whatever it is called now; "" when none did."""
    made = pack.manifest(FILE).get("id")
    for folder in folders if made is not None else ():
        with contextlib.suppress(OSError):
            if _made_by(folder.info, folder.info.stat().st_mtime_ns) == made:
                return folder.root.name
    return ""


def view(runs: Path, folders: Sequence[RunFolder] | None = None) -> dict[str, Any] | None:
    """What the Bots page shows of it, or None when this NitroLearn has none; `bot`: what it is called among
    the bots, "" while it is not added. `folders`: the bots in `runs`, when known."""
    if not FILE.is_file():
        return None
    try:
        here = _here(bot_folders(runs) if folders is None else folders)
    except (pack.PackError, OSError):
        here = ""  # damaged: the button stays and says so
    return {"name": NAME, "title": TITLE, "bot": here, "steps": _card().get("steps")}
