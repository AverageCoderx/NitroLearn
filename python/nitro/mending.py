"""What a start puts right in a bot's folder by itself, so that a power cut, a full disk or a clean-up program
costs nothing but the damaged file: a settings file that is empty or gone comes back from the newest save, and
a run.json that is damaged or gone is written anew. Every damaged file is kept beside the new one. A mistake
somebody typed into a settings file is never touched: that one is said."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from nitro import ending
from nitro.config.schema import PROJECT
from nitro.runs import NEW_DEFAULTS, RunFolder, blank


def looks_like_a_bot(root: Path) -> bool:
    """Whether `root` is a bot's folder even without its run.json: it has a finished save, and
    settings or charts."""
    folder = RunFolder(root)
    known = folder.settings.is_file() or folder.metrics.is_file()
    return known and bool(folder.complete_checkpoints())


def run_info(folder: RunFolder) -> dict[str, Any] | None:
    """What run.json says, or None when it is missing or damaged. A file another program holds raises."""
    try:
        info = json.loads(folder.info.read_text(encoding="utf-8"))
        return info if isinstance(info, dict) and isinstance(info.get("settings_dir"), str) else None
    except (FileNotFoundError, IsADirectoryError, ValueError):
        return None


def write_run_info(folder: RunFolder) -> None:
    """Writes a run.json that is missing or damaged anew, keeping a damaged one."""
    from nitro.dashboard import bots, edits

    _keep(folder.info)
    info: dict[str, Any] = {"settings_dir": str(PROJECT / "configs")}
    # A default of new bots stays this bot's when it saved with it (`runs.with_old_defaults`).
    saves = folder.complete_checkpoints()
    saved = bots.saved_settings(saves[-1] / "state.pt") if saves else {}
    info["new_defaults"] = [path for path, old in NEW_DEFAULTS.items() if saved.get(path, old) != old]
    edits.save(folder.info, json.dumps(info))


def find_bots(runs: Path) -> list[str]:
    """Gives every bot in `runs` that lost its run.json a new one, so it is in the list of bots again; their
    names. A name with a dot in front is a bot still being made."""
    found = []
    for root in sorted(runs.iterdir()) if runs.is_dir() else []:
        folder = RunFolder(root)
        if not root.name.startswith(".") and not folder.info.exists() and looks_like_a_bot(root):
            write_run_info(folder)
            found.append(root.name)
    return found


def mend(folder: RunFolder) -> list[str]:
    """Puts right what can be put right without a doubt; a sentence for each thing done."""
    said = []
    if run_info(folder) is None and (folder.info.exists() or looks_like_a_bot(folder.root)):
        write_run_info(folder)
        said.append("Its file run.json was damaged or missing: it was written anew.")
    if _settings_lost(folder) and (steps := _settings_from_save(folder)) is not None:
        said.append(
            "Its settings file was empty or missing, as after a power cut: its settings and rewards were put "
            f"back as they were at its save at {steps:,} steps."
        )
    if said:
        ending.mishap(folder.root, "files", "A damaged file was put right", " ".join(said))
    return said


def _settings_lost(folder: RunFolder) -> bool:
    try:
        return blank(folder.settings.read_text(encoding="utf-8", errors="replace"))
    except (FileNotFoundError, IsADirectoryError):
        return True


def _settings_from_save(folder: RunFolder) -> int | None:
    """Writes the settings of the newest save that holds them; its steps, or None when there is none."""
    from nitro.dashboard import edits, fixing

    info = run_info(folder)
    found = fixing.last_good(folder, Path(info["settings_dir"])) if info is not None else None
    if found is None:
        return None
    steps, text = found
    _keep(folder.settings)
    edits.save(folder.settings, text)
    return steps


def _keep(file: Path) -> None:
    """Moves a damaged file aside, beside its place (an empty one holds nothing to keep)."""
    if file.exists() and (file.is_dir() or file.stat().st_size):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        os.replace(file, file.with_name(f"{file.stem}-damaged-{stamp}{file.suffix}"))
