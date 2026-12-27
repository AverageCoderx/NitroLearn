"""A new bot's first hour: its first save comes after a minute, not after `run.checkpoint_minutes`, so its
owner can watch it at once."""

from __future__ import annotations

from nitro.config.schema import NitroConfig

FIRST_SAVE_MINUTES = 1.0


def save_minutes(config: NitroConfig, saved: bool) -> float:
    """Minutes from the last save (or the start) to the next one. `saved`: the bot has a save already, or must
    keep to its settings to the step. Making a save sets the games up anew, so a run that must repeat exactly
    (`run.deterministic`) keeps to its settings too."""
    minutes = config.run.checkpoint_minutes
    return minutes if saved or config.run.deterministic else min(minutes, FIRST_SAVE_MINUTES)
