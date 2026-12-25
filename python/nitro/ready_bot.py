"""The ready-trained bot that comes with NitroLearn: a pack (`nitro pack`) in configs/ready-bots, which the
Bots page adds as a bot of the user's own with one button. Everything about it is hidden while the pack is
not there, as in a checkout made before it was added."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from nitro import pack
from nitro.dashboard.bots import bot_folders

TITLE = "Lyncoya Mini"  # the one place its name is written: everything that shows it reads it from here
NAME = TITLE.replace(" ", "-")  # what it is called among the bots
FOLDER = pack.ROOT / "configs" / "ready-bots"
# Not *.nitropack.zip: .gitignore lists those as the user's own, and an update leaves the user's files alone.
FILE = FOLDER / "ready-bot.zip"
CARD = FOLDER / "ready-bot.json"  # made with the pack: its SHA-256 and what it scored in our test games
RUN = "ready-bot"  # the bot's name inside the pack
STARTED_FROM = "NitroLearn's ready-trained bot"  # what its save says it started from, for its page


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
    """What it is, in short paragraphs."""
    goals = _card().get("goals") or {}
    chaser, goalie = goals.get("chaser"), goals.get("goalie")
    scored = (
        f" In our test games it scored {int(chaser * 100)}% of the goals against a scripted ball chaser and "
        f"{int(goalie * 100)}% against a scripted goalie."  # rounded down: nearly all is not 100%
        if isinstance(chaser, float) and isinstance(goalie, float)
        else ""
    )
    return [
        f"{TITLE} is a starter bot for 1v1 that is already trained. Play against it in RLBot today, or train "
        "it further to make it your own. Strong bots still beat it easily.",
        f"It learned by copying a bigger bot, then trained on with the 1v1 starter's rewards.{scored}",
        "Treat it as a bot you trained yourself: use it, change it, train it further and share it. Never use "
        "it, or a bot made from it, in online matches against real players.",
    ]


def _here(runs: Path) -> bool:
    """Whether a bot in `runs` came from this pack, whatever it is called now."""
    made = pack.manifest(FILE).get("id")
    for folder in bot_folders(runs):
        try:
            if json.loads(folder.info.read_text(encoding="utf-8")).get("pack_id") == made:
                return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


def view(runs: Path) -> dict[str, Any] | None:
    """What the Bots page shows of it, or None when this NitroLearn has none."""
    if not FILE.is_file():
        return None
    try:
        added = _here(runs)
    except (pack.PackError, OSError):
        added = False  # damaged: the button stays and says so
    return {"name": NAME, "title": TITLE, "about": about(), "added": added}
