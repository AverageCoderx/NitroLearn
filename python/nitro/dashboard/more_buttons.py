"""Buttons for what had only a command before: bringing an RLGym-PPO bot over, making and adding a specialist,
and Weights & Biases' login and upload. A part of `nitro.dashboard.api.Api`."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import problems, specialist
from nitro.dashboard import bots, resources, rewards, winapp
from nitro.dashboard.jobs import Jobs
from nitro.dashboard.safe import safe as _safe
from nitro.problems import without_commands
from nitro.runs import RunFolder

# How the move of a specialist is recognised where its reward's own settings would count more than the move
# itself: (the reward as TOML, what it must pay in a game, a lesson game's longest time in seconds).
_MOVES = {
    "mawkzy_flick": (
        '{ name = "mawkzy_flick", jump_setup_bonus = 0, setup_shape_bonus = 0, pose_shaping_weight = 0, '
        "reset_grants_possession = true }",
        0.25,
        6.0,
    )
}
_PACKAGE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_WANDB_KEY = re.compile(r"^[A-Za-z0-9_-]{40,200}$")
# `verify`: W&B is asked about the key. Older versions of its package keep the key first, so its login file is
# put back when W&B refuses: a wrong key never takes the place of a good one.
# The key comes on standard input, so that no list of running programs and no log ever shows it.
_WANDB_LOGIN = """import os, sys
from pathlib import Path
import wandb
key = sys.stdin.readline().strip()
named = os.environ.get("NETRC")
files = [Path(named)] if named else [Path.home() / ".netrc", Path.home() / "_netrc"]
before = {file: file.read_bytes() if file.is_file() else None for file in files}
taken = False
try:
    taken = wandb.login(key=key, relogin=True, verify=True)
finally:
    if not taken:
        for file, held in before.items():
            if held is None:
                file.unlink(missing_ok=True)
            elif file.read_bytes() != held:
                file.write_bytes(held)
sys.exit(0 if taken else 1)
"""


def plan_view(plan: Any, steps: int, parity: Any = None) -> dict[str, Any]:
    """An import's plan (`rlgym_import.RlgymPlan`, `gigalearn_import.Plan`) for the New bot page, and at
    how many game states the new bot chose as the old one does."""
    left = (plan.left_out, plan.to_port)
    sections = [
        {
            "title": title,
            "items": [said for item in items if (said := without_commands(item))],
            "missing": any(items is part for part in left),
        }
        for title, items in plan.sections()
    ]
    return {
        "sections": sections,
        "lines": [line for s in sections if s["items"] for line in (f"{s['title']}:", *s["items"])],
        "reasons": [without_commands(line) for line in plan.refused],
        "refused": bool(plan.refused),
        "fresh": bool(getattr(plan, "fresh", "")),
        "checked": parity.states if parity is not None and parity.passed else 0,
        "team_size": plan.team_size,
        "steps": steps,
    }


class MoreButtons:
    _project: Path
    _runs: Path
    _jobs: Jobs
    _library: resources.Library
    _window: Any

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...
        def _check_new_name(self, name: str) -> None: ...

    # ---------- a bot from another trainer (GigaLearn's own calls: api.py) ----------
    @_safe
    def find_bot(self, folder: str) -> dict[str, Any]:
        """The saves and the code of a bot made with another trainer, in the folder it is trained from."""
        from nitro.bring_over import find

        if not Path(folder).is_dir():
            return {"error": "That folder is not there. Choose the folder you train your bot from"}
        found = find(Path(folder))
        if not found.saves and not any(found.code.values()):
            if not found.whole:
                return {"error": "That folder holds too much to look through. Choose your bot's own folder"}
            return {
                "error": "There is no bot made with GigaLearn, RLGym-PPO or rlgym-learn in that folder. "
                "Choose the folder you train your bot from"
            }
        return found.view()

    @_safe
    def rlgym_plan(self, checkpoint: str, project: str) -> dict[str, Any]:
        """What importing this bot would bring over, without writing anything (as `gigalearn_plan`)."""
        from nitro import rlgym_import as ri
        from nitro.rlgym_source import SourceError
        from nitro.rlgym_source import read as read_source

        save = ri.read_save(Path(checkpoint)) if checkpoint else None
        if not Path(project).exists():
            return {
                "error": "There is no project folder there. Choose the folder with your bot's Python files"
            }
        try:
            plan = ri.build_plan(save, read_source(Path(project)))
        except (SourceError, FileNotFoundError, SyntaxError) as err:
            said = "Its Python files could not be read. Choose the folder of your bot's own project"
            return {"error": said, "details": str(err)}
        return plan_view(plan, save.steps if save is not None else 0)

    @_safe
    def import_rlgym(self, checkpoint: str, project: str, name: str, fresh: bool = False) -> dict[str, Any]:
        """Makes bot `name` from an RLGym-PPO or rlgym-learn bot, not started yet (as `import_gigalearn`).
        `fresh`: one that starts from zero with its rewards and games, when only its networks cannot go on."""
        from nitro.rlgym_import import import_bot

        self._check_new_name(name)
        save = Path(checkpoint) if checkpoint else None
        report = import_bot(save, Path(project), name, self._runs, fresh=fresh, say=lambda _: None)
        view = {**plan_view(report.plan, report.agent_steps, report.parity), "fresh": report.fresh}
        return {**view, "made": name} if report.run is not None else {**view, "refused": True}

    # ---------- specialists ----------
    @_safe
    def add_specialist(self) -> dict[str, Any]:
        """Asks for the folder of a specialist someone else made and copies it to this NitroLearn's own. The
        Rust rewards it brings go to the Resources list, to be built there (`rust` names them)."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        if not chosen:
            return {"cancelled": True}
        return self._take_specialist(Path(chosen[0]))

    def _take_specialist(self, source: Path) -> dict[str, Any]:
        if not (source / "specialist.toml").is_file():
            where = f"There is no specialist in the folder {source.name}"
            return {"error": f"{where}. Choose the folder that has its specialist.toml file"}
        path = specialist.import_package(source)
        own = sorted((path / "rewards").glob("*.rs"))
        for file in own:
            self._library.add(file)
        return {"added": path.name, "rust": [file.name for file in own]}

    @_safe
    def specialist_form(self, name: str) -> dict[str, Any]:
        """What Make a specialist asks for: the moves the bot's rewards pay for, and names to start from."""
        folder = self._folder(name)
        if not folder.complete_checkpoints():
            return {"error": f"{name} has no save yet to make a specialist of"}
        config = folder.load_settings()
        if problem := specialist.game_problem(config):
            return {"error": f"{name} cannot be a specialist: {problem}"}
        titles = {kind["name"]: kind["title"] for kind in rewards.catalog()}
        paid = dict.fromkeys(view["name"] for view in rewards.read(folder.settings.read_text("utf-8-sig"))[0])
        moves = [[move, titles.get(move, move)] for move in sorted(paid, key=lambda m: m not in _MOVES)]
        if not moves:
            return {"error": f"{name} has no reward yet, so nothing says when its move is done"}
        known = {move: list(rule[1:]) for move, rule in _MOVES.items()}
        plain = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        return {"moves": moves, "known": known, "name": re.sub(r"^[^a-z]+", "", plain)[:40] or "my_move"}

    @_safe
    def make_specialist(self, name: str, form: dict[str, Any]) -> dict[str, Any]:
        """Makes a specialist of the bot's newest save, as a job of the bot's ("specialist"). One of the same
        name is never replaced."""
        self._folder(name)
        made, move = str(form.get("name") or ""), str(form.get("move") or "")
        if not _PACKAGE.match(made):
            return {"error": "Its name is small letters, digits and _, starting with a letter"}
        if (specialist.FOLDER / made).exists():
            return {"error": f"There is a specialist called {made} already. Pick another name"}
        if not re.fullmatch(r"[a-z][a-z0-9_]*", move):
            return {"error": "Pick the move it is good at"}
        try:
            pay, seconds = float(form.get("min_pay") or 0), float(form.get("max_seconds") or 0)
        except (TypeError, ValueError):
            return {"error": "The least pay and the longest time are numbers"}
        if not pay > 0 or not 0.5 <= seconds <= 60:
            return {"error": "The least pay is above 0, and the longest time between 0.5 and 60 seconds"}
        rule = _MOVES[move][0] if move in _MOVES else f'{{ name = "{move}" }}'
        args = ["specialist", "package", name, made, "--runs", str(self._runs), "--success", rule]
        args += ["--min-pay", str(pay), "--max-seconds", str(seconds)]
        for option in ("title", "about"):
            if text := " ".join(str(form.get(option) or "").split()):
                args.append(f"--{option}={text}")
        self._jobs.start(name, "specialist", args, self._folder(name).root)
        return {"started": True, "name": made}

    # ---------- Weights & Biases ----------
    @_safe
    def wandb_state(self) -> dict[str, Any]:
        from importlib.util import find_spec

        from nitro.tracking import logged_in

        return {"installed": find_spec("wandb") is not None, "logged_in": logged_in()}

    @_safe
    def wandb_login(self, key: str) -> dict[str, Any]:
        """Logs this PC in to W&B with the user's key, through W&B's own login, which keeps it where
        `wandb login` does. NitroLearn itself neither keeps nor writes down the key."""
        from nitro.tracking import logged_in

        key = str(key).strip()
        if not _WANDB_KEY.match(key):
            return {
                "error": "That is not a whole W&B key. Copy it again from W&B's page: it is one long word"
            }
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined, unused-ignore]
        try:
            done = subprocess.run(
                [winapp.console_python(), "-c", _WANDB_LOGIN],
                input=key + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                creationflags=flags,
            )
        except subprocess.TimeoutExpired:
            return {"error": "W&B did not answer. Check your internet connection, then try again"}
        if done.returncode != 0 or not logged_in():
            said = (done.stderr or done.stdout).replace(key, "(your key)").strip()
            reached = problems.from_output(said, done.returncode)
            if reached.text == problems.OFFLINE:
                return {"error": problems.OFFLINE, "details": said[-2000:]}
            return {
                "error": "W&B did not take that key. Copy it again from W&B's page",
                "details": said[-2000:],
            }
        return {"logged_in": True}

    @_safe
    def wandb_send(self, name: str) -> dict[str, Any]:
        """Sends the charts W&B does not have yet, as a job of the bot's ("wandb")."""
        from nitro.tracking import logged_in

        folder = self._folder(name)
        if not logged_in():
            return {"login": True}
        if bots.running(folder) is not None:
            return {"error": f"{name} is training: stop it first, then send its charts"}
        job = self._jobs.get(name, "wandb")
        if job is not None and not job.done:
            return {"error": "Its charts are being sent already"}
        self._jobs.start(name, "wandb", ["wandb", name, "--runs", str(self._runs)], folder.root)
        return {"started": True}
