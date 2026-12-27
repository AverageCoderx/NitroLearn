"""The Rewards tab's "Show me a play" and "What is it doing for this?" (`nitro.reward_plays`): a real recorded
game, or one the bot plays, opened in the match viewer at the moments one reward pays most."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import recordings
from nitro.dashboard import rewards
from nitro.dashboard.jobs import Jobs, ending
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

KIND = "watch"  # one game at a time is found or recorded for a bot, whatever asked for it


class RewardPlays:
    """Part of `nitro.dashboard.api.Api`."""

    if TYPE_CHECKING:
        _jobs: Jobs
        _runs: Path
        _window: Any

        def _folder(self, name: str) -> RunFolder: ...

        def _written(self, folder: RunFolder, name: str) -> str: ...

    @_safe
    def reward_play(
        self, name: str, view: dict[str, Any], label: str = "", own: bool = False
    ) -> dict[str, Any]:
        """Starts looking for plays of one reward (`reward_play_state` says how it goes): `view` as the editor
        shows it, in real games; with `own`, in a game the bot plays with its rewards as the tab shows them,
        `label` the one asked about."""
        folder = self._folder(name)
        running = self._jobs.get(name, KIND)
        if running is not None and not running.done:
            return {
                "error": f"A game of {name} is being recorded or looked through already. Wait for it first."
            }
        tried = folder.root / "reward_play.rewards.toml"
        args = ["reward-play", name, "--runs", str(self._runs), "--rewards", str(tried)]
        if own:
            if not folder.complete_checkpoints():
                return {
                    "error": f"{name} has no save yet, so it cannot play. Its first save comes with training."
                }
            text = self._written(folder, name)
            views, _ = rewards.read(text)
            if label not in rewards.labels(views):
                return {"error": "That reward is not in this bot's rewards any more."}
            tried.write_text(text, encoding="utf-8")
            args += ["--own", "--label", label]
        else:
            if not isinstance(view, dict) or not isinstance(view.get("name"), str):
                raise ValueError("a reward's view is needed")
            if view["name"] == rewards.BUILT and (found := rewards.built_problems(view)["problems"]):
                return {"error": f"Fix the reward first: {found[0]['message']}"}
            if not recordings.real_games():
                return {"error": "There are no real games on this PC to look through.", "no_games": True}
            alone = {**view, "enabled": True, "zero_sum": None}
            if rewards._number(alone.get("weight")) == 0 or alone.get("weight") in (None, ""):
                alone["weight"] = 1  # it pays nothing at 0, which would show nothing
            tried.write_text(rewards.written("", [{"from": None, "view": alone}]), encoding="utf-8")
        self._jobs.start(name, KIND, args, folder.root)
        return {"started": True}

    @_safe
    def reward_play_state(self, name: str) -> dict[str, Any]:
        """How the search `reward_play` started goes: `state` "running", "done" (with what `reward_plays.show`
        found), "stopped" or "failed" (with why)."""
        folder = self._folder(name)
        job = self._jobs.get(name, KIND)
        if job is None:
            return {"state": "none"}
        if not job.done:
            return {"state": "running"}
        if job.stopped:
            return {"state": "stopped"}
        if job.code != 0:
            return {"state": "failed", **ending(job, name).view()}
        with contextlib.suppress(OSError, ValueError):
            found = json.loads((folder.root / recordings.PLAY_FOUND).read_text(encoding="utf-8"))
            return {"state": "done", "saves": len(folder.complete_checkpoints()), **found}
        return {"state": "failed", "error": "The result could not be read. Press the button again."}

    @_safe
    def choose_start_file(self, start: str) -> dict[str, Any]:
        """Asks for the file a start takes its moments from: a table of moments for "snapshots", a recorded
        match for "replay"."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        kinds = {"snapshots": "Moments (*.csv)", "replay": "Recorded matches (*.rlpr;*.zst)"}
        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN, file_types=(kinds[start], "All files (*.*)")
        )
        return {"file": str(chosen[0])} if chosen else {"cancelled": True}
