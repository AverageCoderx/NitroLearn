"""The Saves list of a bot's Overview: every save with its date, size, strength and what was
changed after it, going back to one, and putting the training set aside by that back. The work itself is
`nitro.goback`'s, done in the dashboard's process as deleting and renaming a bot are. Loads no PyTorch."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import goback, problems, strength
from nitro.dashboard import bots, changes
from nitro.dashboard.jobs import Jobs
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder, _size

_READS: dict[Path, tuple[tuple[int, int], bool]] = {}
_SIZES: dict[Path, tuple[int, int]] = {}  # a save's folder -> (its state.pt's time, its size)


class SavesApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _runs: Path
    _jobs: Jobs

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...
        def _in_use(self, name: str) -> str: ...
        def _changes_wait(self, name: str) -> bool: ...
        def _busy(self, name: str) -> str: ...
        def stop(self, name: str) -> dict[str, Any]: ...
        def _delete_folder(self, folder: Path) -> None: ...

    @_safe
    def bot_saves(self, name: str) -> dict[str, Any]:
        """{"saves": newest first, "total_bytes", "set_aside", "aside_bytes", "unfinished", "blocked"}:
        `blocked` says why going back is not possible now; `stoppable`: only for its training, which
        `stop_to_go_back` ends; `ending`: only until the program that trained it is gone, in a moment.
        `keep`, `every`: how many of the newest saves stay, and the steps between two that stay for good."""
        folder = self._folder(name)
        config = bots.listed_settings(folder)[0]
        blocked = self._why_stay(name)
        trains = bots.running(folder) is not None and not goback.going_on(folder.root)
        saves = _saves(folder)
        aside = goback.stretches(folder.root)
        return {
            "saves": saves,
            "total_bytes": sum(save["bytes"] for save in saves),
            "set_aside": aside,
            "aside_bytes": sum(stretch["bytes"] for stretch in aside),
            "unfinished": "" if goback.going_on(folder.root) else goback.unfinished(folder.root),
            "blocked": blocked,
            "stoppable": trains,
            "ending": bool(blocked) and self._just_ending(name),
            "keep": config.run.keep_checkpoints if config is not None else 0,
            "every": config.run.milestone_steps if config is not None else 0,
        }

    def _just_ending(self, name: str) -> bool:
        """Whether nothing but a trainer that is done, its program still closing, holds the bot."""
        active = self._jobs.active(name)
        return (
            bool(active)
            and all(job.kind == "train" and job.seen_running for job in active)
            and bots.running(self._folder(name)) is None
            and not self._busy(name)
        )

    @_safe
    def keep_save(self, name: str, steps: int, words: str | None = "") -> dict[str, Any]:
        """Keeps the save at `steps` from being pushed out by newer ones, with the person's own words on it;
        None as `words`: not any more."""
        folder = self._folder(name)
        try:
            folder.keep_save(int(steps), None if words is None else str(words)[:120])
        except FileNotFoundError:
            return {"error": "That save is gone: newer ones have pushed it out"}
        except ValueError:
            return {"error": "The training itself keeps this save, so there is nothing to change"}
        return {"kept": words is not None}

    @_safe
    def stop_to_go_back(self, name: str, steps: int) -> dict[str, Any]:
        """Stops the bot's training so that it can go back to its save at `steps`, which is kept first: the
        save it makes as it stops could push it out."""
        folder = self._folder(name)
        with contextlib.suppress(ValueError):  # kept already, by the training itself
            if folder.kept_words(folder.checkpoints / f"{int(steps):012d}") is None:
                kept: dict[str, Any] = self.keep_save(name, steps)
                if "gone" in str(kept.get("error", "")):
                    return kept
        out: dict[str, Any] = self.stop(name)
        return out

    @_safe
    def delete_set_aside(self, name: str, ident: str) -> dict[str, Any]:
        """Deletes training set aside by going back, for good: the person asked for just this one."""
        folder = self._folder(name)
        found = next((s for s in goback.stretches(folder.root) if s["id"] == ident), None)
        if found is None:
            return {"error": "That training is not there any more"}
        if goback.going_on(folder.root) or goback.unfinished(folder.root):
            return {"error": "Its saves are being moved: try again in a moment"}
        home = folder.root / goback.FOLDER / str(found["id"])
        try:
            self._delete_folder(home)
        except OSError as err:
            text = "Another program uses one of its files, so nothing was deleted. Close it and try again"
            return problems.Problem(text, str(err)).view()
        return {"deleted": ident, "bytes": found["bytes"]}

    @_safe
    def go_back_plan(self, name: str, steps: int = 0, ident: str = "") -> dict[str, Any]:
        """What going back to the save at `steps` would do, or with `ident` what putting that set-aside
        training back would, for the person to confirm."""
        folder = self._folder(name)
        self._refuse(name)
        if ident:
            back = goback.put_back_plan(folder.root, ident)
            back["wandb"] = _on_wandb(folder, folder.root / goback.FOLDER / ident)
            return back
        plan = goback.plan(folder.root, int(steps))
        plan["wandb"] = _on_wandb(folder, folder.root)
        plan["others"] = self._others_naming(name, int(steps))
        plan["made"] = _made(folder.checkpoints / f"{int(steps):012d}")
        return plan

    @_safe
    def go_back(self, name: str, steps: int, settings: str = "") -> dict[str, Any]:
        """Takes the bot back to its save at `steps`; `settings`: "today" or "save", which one it trains with
        from there ("" when they are the same)."""
        folder = self._folder(name)
        self._refuse(name)
        return {"id": goback.go_back(folder.root, int(steps), settings), "steps": int(steps)}

    @_safe
    def put_training_back(self, name: str, ident: str) -> dict[str, Any]:
        folder = self._folder(name)
        self._refuse(name)
        since = goback.put_back(folder.root, ident)
        saves, home = folder.complete_checkpoints(), folder.root / goback.FOLDER / ident
        return {
            "put_back": ident,
            "since": since,
            "steps": int(saves[-1].name) if saves else 0,
            # What a person put in its folder stays there.
            "left": str(home) if home.is_dir() and not (home / goback.RECORD).exists() else "",
        }

    @_safe
    def finish_going_back(self, name: str) -> dict[str, Any]:
        return {"finished": goback.finish(self._folder(name).root)}

    def _refuse(self, name: str) -> None:
        if why := self._why_stay(name):
            raise goback.GoBackError(why)

    def _why_stay(self, name: str) -> str:
        """Why the bot's saves cannot move now ("" when they can)."""
        if why := goback.refusal(self._folder(name).root) or self._in_use(name):
            return f"{name} has just stopped: a moment" if self._just_ending(name) else why
        if self._changes_wait(name):
            return f"{name} has changes waiting: apply or discard them first"
        return ""

    def _others_naming(self, name: str, steps: int) -> list[str]:
        """The other bots whose settings name a save of this one that would go."""
        found = []
        for other in bots.bot_folders(self._runs):
            if other.root.name == name:
                continue
            config = bots.listed_settings(other)[0]
            if config is None or other.complete_checkpoints():  # it has started: that is not read again
                continue
            named = [config.start_from.at] if config.start_from.source == name else []
            if any(at and at > steps for at in named):
                found.append(other.root.name)
        return found


def _on_wandb(folder: RunFolder, noted: Path) -> bool:
    """Whether the bot sends its numbers to W&B, to the run noted in the folder `noted`."""
    config = bots.listed_settings(folder)[0]
    return (noted / "wandb_run.json").is_file() and config is not None and config.wandb.enabled


def _made(save: Path) -> float | None:
    try:
        return (save / "state.pt").stat().st_mtime
    except OSError:
        return None


def _saves(folder: RunFolder) -> list[dict[str, Any]]:
    paths = folder.complete_checkpoints()
    rated = _ratings(folder.root)
    changed = _changed(folder, [int(p.name) for p in paths])
    every = _milestones(folder)
    seen: set[int] = set()
    bad = {path for path in paths if not _reads(path / "state.pt")}
    if len(bad) == len(paths):
        bad = set()  # its page says what to do when none reads (Set them aside)
    newest = next((path for path in reversed(paths) if path not in bad), None)
    out = []
    for path in paths:
        steps = int(path.name)
        first = bool(every) and steps // every not in seen
        seen.add(steps // every if every else 0)
        anchor, kept = (path / strength.ANCHOR).is_file(), (path / "kept").is_file()
        words = folder.kept_words(path) if kept else None
        why = "anchor" if anchor else "kept" if kept else "milestone" if first else ""
        out.append(
            {
                "steps": steps,
                "made": _made(path),
                "bytes": _bytes(path),
                "newest": path == newest,
                "bad": path in bad,  # damaged: training goes on from the one before it
                "why": why,  # why it is not pruned: a strength anchor, one kept, the first of its stretch
                "words": words,  # the person's own, on a save they keep; None for any other
                "strength": rated.get(steps),
                "changed": changed.get(steps, []),
            }
        )
    return out[::-1]


def _reads(state: Path) -> bool:
    """Whether a save's file reads (one another program holds counts as reading), looked at again only when
    it is another."""
    try:
        stat = state.stat()
        known = _READS.get(state)
        if known is None or known[0] != (stat.st_mtime_ns, stat.st_size):
            known = _READS[state] = ((stat.st_mtime_ns, stat.st_size), bots.readable(state))
    except OSError:
        return True
    return known[1]


def _milestones(folder: RunFolder) -> int:
    config = bots.listed_settings(folder)[0]
    return config.run.milestone_steps if config is not None else 0


def _bytes(save: Path) -> int:
    """The save's size, added up again only when its state.pt is another."""
    try:
        made = (save / "state.pt").stat().st_mtime_ns
    except OSError:
        return 0
    known = _SIZES.get(save)
    if known is None or known[0] != made:
        known = _SIZES[save] = (made, _size(save))
    return known[1]


def _ratings(root: Path) -> dict[int, dict[str, Any]]:
    """How good each save is: its strength rating against the bot's own anchors."""
    data = strength.one_scale(strength.read(root / strength.FILE))
    found = {int(a["agent_steps"]): {"rating": a["rating"]} for a in data["anchors"]}
    for r in data["ratings"]:
        found[int(r["agent_steps"])] = {k: r[k] for k in ("rating", "low", "high")}
    return found if data["ratings"] else {}


def _changed(folder: RunFolder, saves: list[int]) -> dict[int, list[str]]:
    """The settings changed after each save, in plain words: a change belongs to the newest save at or before
    it (a run starts again from a save)."""
    out: dict[int, list[str]] = {}
    for mark in changes.marks(folder):
        before = [steps for steps in saves if steps <= mark["steps"]]
        if before:
            out.setdefault(before[-1], []).extend(mark["lines"])
    return out
