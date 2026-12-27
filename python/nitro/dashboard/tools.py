"""The Tools of a bot's page: commands started for a bot from the window (`nitro eval`, `skills`, `ab`,
`surgery`, `check-settings`, `export`, `pack`), each as its own process with its output in the bot's
console, and what the page shows when one ends. Also what the bot's page shows of its progress: whether a
game of it was recorded, whether its RLBot bot was made, and its charts over the newest part of its training.

`Tools` is a part of `nitro.dashboard.api.Api`. Nothing here loads PyTorch: a command that needs it runs as
a child process and its result is read from what it printed."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import re
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import gauntlet_card, loadout, pack, paused, problems, rlbot_match, settings_history, skill_words
from nitro.config.loader import ConfigError, load_toml
from nitro.config.schema import NitroConfig
from nitro.dashboard import bots, changes, charts, edits, livery, matches, measure, resources
from nitro.dashboard.jobs import CONSOLE, Job, Jobs, ending
from nitro.dashboard.safe import safe as _safe
from nitro.dashboard.watching import WATCHED
from nitro.runs import NAME, RunFolder, all_settings
from nitro.typed import COMMAND

# The tools that need the graphics card, or the bot standing still: one at a time in the window, never beside
# the bot's own training. Each with how the page names one that runs, and why training must stop for it.
HEAVY = {
    "eval": ("a test against older saves", "a match beside training would slow both"),
    "measure": ("measuring it", "matches beside training would slow both"),
    "skills": ("a skill check", "a check beside training would slow both"),
    "gauntlet": ("a report card", "matches beside training would slow both"),
    "ab": ("a comparison of two settings", "it trains bots of its own on the same graphics card"),
    "surgery": ("a change of network size", "so the wider bot starts from its newest save"),
}
# Those short enough to pause a bot's training for: it saves and stops, they run, it goes on (`nitro.paused`).
PAUSES = ("eval", "measure", "skills", "gauntlet", "match", "pack")
LIGHT = {
    "settings": "a check of its settings",
    "export": "making its RLBot bot",
    "pack": "packing it",
    "match": "a match in Rocket League",
}
MATCH = ("a match", "the game needs the graphics card")
KINDS = (*HEAVY, *LIGHT)
LEFT = "tool_running.json"  # in the bot's folder: its tools that run, for a window opened meanwhile
READS_SETTINGS = ("eval", "measure", "skills", "gauntlet")  # they need settings without a mistake
# The practice tasks whose file does not open with plain words for them.
_DRILLS = {
    **skill_words.SKILLS,
    "aerial_heights": "Touch a ball in the air at three heights",
    "pass_play": "Pass to a teammate who scores (2v2)",
}
SPANS = {"day": 86400.0, "hour": 3600.0, "minutes": 600.0}
_TREND = "touches_per_minute"
# The name RLBot shows goes into bot.toml between quotes as it is.
_SHOWN_NAME = re.compile(r'^[^"\\\x00-\x1f]{1,40}$')
_HEADER = "\n$ nitro "  # jobs.spawn writes one before each command's output


def _plain_name(text: str, fallback: str) -> str:
    """`text` (a settings file's name) as part of a name `NAME` takes: other characters become '-'."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-._") or fallback


@dataclass
class _Plan:
    """A tool's command, worked out from the page's options but not started."""

    args: list[str]  # what follows `nitro`
    blocked: str = ""  # why it cannot start now ("" when it can)
    pauses: bool = False  # the bot trains: it saves and stops for this, then carries on
    hold: int = 0  # a save of the bot it needs, not to be pushed out by the one made on stopping
    files: dict[Path, str] = field(default_factory=dict)  # written before it starts
    extra: dict[str, Any] = field(default_factory=dict)  # for the page and for reading the result


@dataclass
class _Run:
    """A tool's command started from here."""

    job: Job
    command: str  # as typed in a terminal
    offset: int  # where its output starts in the bot's console file
    extra: dict[str, Any]
    end: int | None = None  # where the console ended when the command was first seen ended
    ended: float = 0.0  # and when that was


class Tools:
    """The part of `Api` behind a bot's Tools, steps and chart ranges. It uses what `Api` holds (the
    project and runs folders, the started commands, the library) and its helpers named below."""

    _project: Path
    _runs: Path
    _jobs: Jobs
    _library: resources.Library

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...
        def _busy(self, name: str) -> str: ...
        def _ladder_busy(self) -> str: ...
        def _note_running(self, name: str, state: dict[str, Any] | None) -> None: ...
        def _check_new_name(self, name: str) -> None: ...

    # ---------- what the bot's page shows ----------
    @_safe
    def bot_tools(self, name: str) -> dict[str, Any]:
        """What a bot's page shows besides `bot`: whether a game of it was recorded or watched and its RLBot
        bot made (the page's steps), its saves and network sizes (the tools' choices), the tools running or
        done, and how its ball touches changed over the last hour of training."""
        folder = self._folder(name)
        heavy = self._heavy_run()
        busy = {"bot": heavy[0], "kind": heavy[1], "what": HEAVY[heavy[1]][0]} if heavy else None
        if self._ladder_busy():
            busy = {"bot": "The ladder", "kind": "ladder", "what": "matches"}
        return {
            "recorded": _recorded(folder),
            "watched": _watched(folder),
            "rlbot": self._rlbot_bot(name),
            "match": matches.about(folder),
            "saves": [int(p.name) for p in reversed(bots.saves_of(folder))],
            "saves_at": _saved_at(folder),
            "played": measure.matches(folder),
            "measure_took": measure.took(folder),
            "network": _network(folder),
            "jobs": {
                kind: self._brief(name, kind)
                for kind in KINDS
                if (name, kind) in self._tool_runs() or (name, kind) in self._left_tools()
            },
            "heavy": busy,
            "trend": (m := bots.metrics(folder)).once("trend", None, lambda: _trend(m)),
            "liveries": [list(pair) for pair in livery.PALETTE],
        }

    @_safe
    def bot_charts(
        self, name: str, span: str = "all", ids: list[str] | None = None, have: str = ""
    ) -> dict[str, Any]:
        """The Overview's charts: the folders, every chart the bot's metrics hold, and the points of the
        charts `ids` (all when None) over all of the training (`span` "all") or its newest part ("day",
        "hour", "minutes": the last ten; "change": since the newest settings change, all of it without one).
        Time is training time, worked out from each row's steps and speed, so a pause does not count.
        `seconds` is how much training a range covers (less than asked for early on). `changes`: the settings
        changes the charts mark (`changes.marks`). `mark` names what the answer was made from; with `have`,
        the `mark` of the answer the page shows, nothing but {"same": True} comes when it would be the same
        again."""
        folder = self._folder(name)
        m = bots.metrics(folder)
        first, shown = _range(folder, m, span)
        about = charts.made_from(folder, m, first, ids)
        mark = hashlib.blake2b(repr((name, about, shown)).encode(), digest_size=12).hexdigest()
        if have == mark:
            return {"same": True, "mark": mark}
        view = m.once(("charts", about[3]), about, lambda: charts.view(folder, first, ids, m=m))
        return {**shown, **view, "mark": mark}

    @_safe
    def bot_chart(
        self,
        name: str,
        chart: str,
        span: str = "all",
        part: list[float | None] | None = None,
        other: str = "",
    ) -> dict[str, Any]:
        """One chart for the large window: `span` and what it brings as in `bot_charts`; the chart itself as
        `charts.large` answers it, with the points of `part` (two agent steps, the second None for the newest)
        in more detail. `other`: a second bot, its line over the same agent steps under "other" (all of its
        training when nothing narrows the range), or {"gone": True} when it was deleted; `rewards`: whether
        the two are paid the same ("same", "differ", or "unknown": a settings file cannot be read)."""
        folder = self._folder(name)
        m = bots.metrics(folder)
        first, shown = _range(folder, m, span)
        out = {**shown, **charts.large(folder, m, first, chart, part)}
        if not other:
            return out
        try:
            second = self._folder(other)
        except ValueError:
            return {**out, "other": {"name": other, "gone": True}}
        if part is None and first and out["points"]:
            part = [out["points"][0][0], out["points"][-1][0]]
        elif part is not None and part[1] is None and span != "all" and out["points"]:
            part = [part[0], out["points"][-1][0]]  # this bot's newest: the other may have trained on
        line = charts.large(second, bots.metrics(second), 0, chart, part)
        return {**out, "other": {"name": other, **line}, "rewards": _paid_alike(folder, second)}

    @_safe
    def check_livery(self, mark: Any, main: Any, contrast: Any) -> dict[str, Any]:
        """An emblem and its two colours as `set_livery` would keep them (for the preview while choosing), or
        why it would refuse them."""
        try:
            return {"livery": livery.checked(mark, main, contrast)}
        except livery.LiveryError as err:
            return {"error": str(err)}

    @_safe
    def tool_choices(self, name: str) -> dict[str, Any]:
        """What the tools' forms offer: the other bots with a save to play against, and those that `cannot`
        play it with why; every settings file
        (each bot's own, the presets, my-settings, the library; `broken` marks one with a mistake, which only
        the check takes), the practice tasks, and the comparisons already finished."""
        folder = self._folder(name)
        shown = ("id", "title", "group", "about", "broken")
        able, cannot = self._opponents(folder)
        return {
            "bots": able,
            "cannot": cannot,
            "files": [{key: file[key] for key in shown} for file in self._files()],
            "tasks": _tasks(),
            "comparisons": self._comparisons(),
        }

    def _opponents(self, folder: RunFolder) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """The other bots with a save, in two lists: those a match against `folder` works with, and those it
        cannot, with why."""
        mine = bots.listed_settings(folder)[0]
        able, cannot = [], []
        for choice in bots.start_choices(self._runs, folder.root.name):
            theirs = bots.listed_settings(RunFolder(self._runs / choice["value"]))[0]
            if theirs is None:
                why = "its settings have a mistake"
            elif not theirs.env.opponents:
                why = "it trains alone"
            elif mine is not None and theirs.env.team_size != mine.env.team_size:
                why = f"it plays {theirs.env.team_size}v{theirs.env.team_size}"
            else:
                able.append(choice)
                continue
            cannot.append({"name": choice["value"], "why": why})
        return able, cannot

    @_safe
    def loadout_choices(self, name: str) -> dict[str, Any]:
        """What the car design editor of Make RLBot bot offers (`loadout.choices`: each item slot's items by
        name, the paint colours, the colour swatches, the presets) and the bot's design now: the one last
        chosen here, else its RLBot bot folder's loadout.toml, else NitroLearn's own look (`source` says
        which)."""
        folder = self._folder(name)
        design, source = loadout.DEFAULT, "default"
        for path, where in (
            (folder.root / loadout.FILE, "chosen"),
            (self._project / "bots" / name / loadout.FILE, "bot folder"),
        ):
            if path.is_file():
                try:
                    design, source = loadout.read(path), where
                    break
                except loadout.LoadoutError:
                    continue  # a broken file: the next one, or the default
        return {**loadout.choices(), "design": design, "source": source, "notes": loadout.notes(design)}

    @_safe
    def measured(self, name: str) -> dict[str, Any]:
        """Whether the bot is getting better, and what it can do (`nitro.dashboard.measure`)."""
        return measure.view(self._folder(name))

    # ---------- starting a tool, and how it goes ----------
    @_safe
    def tool_command(self, name: str, kind: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """The command a tool would run with the form's `options`, as one would type it, starting nothing;
        `blocked` says why it cannot start now; `pauses`: it can, but the bot's training pauses for it. An
        option it cannot take comes back as the error."""
        plan = self._plan(name, kind, dict(options or {}))
        return {
            "command": self._typed(plan.args),
            "blocked": plan.blocked,
            "pauses": plan.pauses,
            **plan.extra,
        }

    @_safe
    def tool_start(self, name: str, kind: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Starts a tool's command for the bot; its output goes to the bot's console. With the option `pause`
        a bot that trains saves and stops for it, and carries on by itself afterwards."""
        folder = self._folder(name)
        if (name, kind) in self._left_tools():
            return {"error": self._left_words(name, kind)}
        plan = self._plan(name, kind, dict(options or {}))
        if plan.pauses:
            if not (options or {}).get("pause"):
                return {"error": f"{name} is training: stop it first ({(HEAVY.get(kind) or MATCH)[1]})"}
            hold = ["--hold", str(plan.hold)] if plan.hold else []
            plan.args = ["paused", "--runs", str(self._runs), *hold, name, *plan.args]
            plan.extra["paused"] = True
        if plan.blocked:
            return {"error": plan.blocked}
        for file, text in plan.files.items():
            file.parent.mkdir(parents=True, exist_ok=True)
            edits.save(file, text)
        if kind == "pack":
            Path(plan.extra["folder"]).mkdir(exist_ok=True)
        try:
            offset = (folder.root / CONSOLE).stat().st_size
        except OSError:
            offset = 0
        job = self._jobs.start(name, kind, plan.args, folder.root)
        command = self._typed(plan.args)
        self._tool_runs()[(name, kind)] = _Run(job, command, offset, plan.extra)
        self._note_tools(name)
        return {"started": True, "command": command, **plan.extra}

    @_safe
    def tool_state(self, name: str, kind: str) -> dict[str, Any]:
        """How the bot's newest run of a tool is doing: "none", "running", "done", "stopped" or "failed"; its
        command, how long it has run, its last lines, and once it ended its result in plain words (or, failed,
        why)."""
        folder = self._folder(name)
        run = self._tool_runs().get((name, kind))
        if (left := self._left_tools().get((name, kind))) is not None:
            text = _console_from(folder.root / CONSOLE, left["offset"])
            match = matches.state(folder, left["extra"].get("options", {})) if kind == "match" else {}
            return {
                **match,
                "state": "running",
                "kind": kind,
                "command": left["command"],
                "seconds": time.time() - left["started"],
                "tail": _tail(text),
                **left["extra"],
            }
        if run is None:
            return {"state": "none"}
        state = _state(run.job)  # before its output is read: an ended command has printed everything
        if state != "running" and run.end is None:
            self._note_tools(name)
        text = _output(run, state != "running")
        out: dict[str, Any] = {
            "state": state,
            "kind": kind,
            "command": run.command,
            "seconds": (run.ended or time.time()) - run.job.started,
            "tail": _tail(text),
            **run.extra,
        }
        if kind == "ab":
            out["progress"] = read_progress(text)
        if kind == "match":
            out |= matches.state(folder, run.extra["options"])
            if state != "running":
                out["result"] = {"headline": matches.headline(out["match"])}
        if state == "failed":
            if kind == "match" and out["match"].get("why"):
                out |= {key: out["match"].get(key) for key in ("why", "details", "actions")}
            else:
                out |= ending(run.job, name, text).view("why")
        if kind != "match" and (state == "done" or (kind in ("settings", "export") and state == "failed")):
            out["result"] = _result(kind, text, run.extra)
        return out

    @_safe
    def tool_stop(self, name: str, kind: str) -> dict[str, Any]:
        """Ends a tool's command that is running. A comparison carries on where it was when started again."""
        run = self._tool_runs().get((name, kind))
        if kind == "match":  # it closes RLBot itself, which ending the command would leave open
            matches.stop(self._folder(name))
            return {"stopped": True}
        left = self._left_tools().get((name, kind))
        going = left["extra"] if left is not None else run.extra if run and not run.job.done else {}
        if going.get("paused"):  # the program around it ends it and starts the bot again
            (self._folder(name).root / paused.STOP).write_text("stop\n", encoding="utf-8")
            if run is not None:
                run.job.stopped = True
            return {"stopped": True}
        if left is not None:
            with contextlib.suppress(OSError):  # it ended just now
                os.kill(left["pid"], signal.SIGTERM)
            return {"stopped": True}
        if run is None or run.job.done:
            return {"error": "it is not running"}
        run.job.stopped = True
        run.job.process.terminate()
        return {"stopped": True}

    def _tool_busy(self, name: str) -> str:
        """Why the bot cannot train or try rewards now: one of its heavy tools is running."""
        for kind in HEAVY:
            if (name, kind) in self._left_tools():
                return self._left_words(name, kind)
            run = self._tool_runs().get((name, kind))
            if run is not None and not run.job.done:
                return f"{name} is busy with {HEAVY[kind][0]}: wait until it is done, or stop it in Tools"
        return ""

    def _tool_runs(self) -> dict[tuple[str, str], _Run]:
        """The tools' commands started from this window, newest by bot and tool (made at first use: `Api`
        sets up its own state)."""
        runs: dict[tuple[str, str], _Run] = self.__dict__.setdefault("_tools_started", {})
        return runs

    # ---------- tools a window closed since then started ----------
    def _note_tools(self, name: str) -> None:
        """Writes down which tools of the bot run (`LEFT`), so that this window, closed and opened again,
        still knows of them. None: the file goes."""
        going = {}
        for (bot, kind), run in list(self._tool_runs().items()):
            if bot == name and not run.job.done:
                pid = run.job.process.pid
                going[kind] = {
                    "bot": name,
                    "pid": pid,
                    "born": bots.pid_born(pid),
                    "started": run.job.started,
                    "command": run.command,
                    "offset": run.offset,
                    "extra": run.extra,
                }
        going |= {kind: left for (bot, kind), left in self._left_tools().items() if bot == name}
        file = self._runs / name / LEFT
        with contextlib.suppress(OSError):  # a full disk: only a window opened meanwhile would miss it
            edits.save(file, json.dumps(going)) if going else file.unlink(missing_ok=True)

    def _left_tools(self) -> dict[tuple[str, str], dict[str, Any]]:
        """The tools still running that an earlier window started, by bot and tool. The bots' folders are read
        once: every later one starts from here."""
        left: dict[tuple[str, str], dict[str, Any]] | None = self.__dict__.get("_tools_left")
        if left is None:
            left = {}
            for file in self._runs.glob(f"*/{LEFT}"):
                left |= {(file.parent.name, kind): one for kind, one in _read_left(file).items()}
                if not any(bot == file.parent.name and _lives(one) for (bot, _), one in left.items()):
                    with contextlib.suppress(OSError):
                        file.unlink()
        left = {key: one for key, one in left.items() if _lives(one)}
        self.__dict__["_tools_left"] = left
        return left

    def _left_words(self, name: str, kind: str) -> str:
        what = HEAVY[kind][0] if kind in HEAVY else LIGHT[kind]
        return f"{name} is busy with {what}, started before this window was opened: wait until it is done"

    def _left_busy(self, name: str) -> str:
        """Why the bot's folder must stay as it is, when an earlier window's tool still runs on it."""
        return next((self._left_words(*key) for key in self._left_tools() if key[0] == name), "")

    def _heavy_run(self) -> tuple[str, str] | None:
        """The heavy tool running now, of any bot: (bot, kind)."""
        for bot, kind in self._left_tools():
            if kind in HEAVY:
                return bot, kind
        for (bot, kind), run in self._tool_runs().items():
            if kind in HEAVY and not run.job.done:
                return bot, kind
        return None

    def _brief(self, name: str, kind: str) -> dict[str, Any]:
        if (left := self._left_tools().get((name, kind))) is not None:
            seconds = time.time() - left["started"]
            return {"state": "running", "seconds": seconds, "paused": bool(left["extra"].get("paused"))}
        run = self._tool_runs()[(name, kind)]
        seconds = time.time() - run.job.started
        return {"state": _state(run.job), "seconds": seconds, "paused": bool(run.extra.get("paused"))}

    def _blocked(self, name: str, kind: str, trains: bool = False) -> str:
        """Why a heavy tool cannot start for the bot now: the bot trains (unless its training pauses for the
        tool: `trains`) or is about to, or another heavy tool runs."""
        if not trains and bots.running(self._folder(name)) is not None:
            return f"{name} is training: stop it first ({HEAVY[kind][1]})"
        if busy := self._busy(name):
            return busy
        if busy := self._ladder_busy():
            return busy
        if (heavy := self._heavy_run()) is not None:
            what = HEAVY[heavy[1]][0]
            return (
                f"{heavy[0]} is busy with {what}: wait until it is done, or stop it (one heavy job at a time)"
            )
        return ""

    # ---------- each tool's command ----------
    def _plan(self, name: str, kind: str, options: dict[str, Any]) -> _Plan:
        folder = self._folder(name)
        plans: dict[str, Callable[[RunFolder, dict[str, Any]], _Plan]] = {
            "eval": self._plan_eval,
            "measure": self._plan_measure,
            "skills": self._plan_skills,
            "gauntlet": self._plan_gauntlet,
            "ab": self._plan_ab,
            "surgery": self._plan_surgery,
            "settings": self._plan_settings,
            "export": self._plan_export,
            "pack": self._plan_pack,
            "match": self._plan_match,
        }
        if kind not in plans:
            raise ValueError(f"there is no tool called {kind}")
        if kind in READS_SETTINGS:
            _settings(folder)
        plan = plans[kind](folder, options)
        if (kind in HEAVY or kind in PAUSES) and not plan.blocked:
            state = bots.running(folder)
            plan.pauses = state is not None and kind in PAUSES and bool(_saves(folder))
            if plan.pauses and state is not None:
                self._note_running(name, state)
            plan.blocked = self._blocked(name, kind, plan.pauses) if kind in HEAVY else self._busy(name)
            plan.pauses = plan.pauses and not plan.blocked
        return plan

    def _plan_eval(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro eval`: the newest save against an earlier one of the bot, or against another bot's save.
        Both sides play each colour from the same starts, unless they play as the RLBot bot does."""
        name = folder.root.name
        saves = _saves(folder)
        if not saves:
            raise ValueError(f"{name} has no save yet to play")
        other, at = str(options.get("opponent") or ""), _whole(options.get("save"), "the opponent's save")
        if other and other != name:
            against_folder = self._folder(other)
            if bots.listed_settings(against_folder)[0] is None:
                raise ValueError(f"{other} has a mistake in its settings: open its page to fix it")
            theirs = _saves(against_folder)
            if not theirs:
                raise ValueError(f"{other} has no save yet to play against")
            if at and at not in theirs:
                raise ValueError(f"{other} has no save at {at:,} steps")
            against = f"{other}'s save at {bots._short(at or theirs[-1])} steps"
        else:
            other = ""
            if len(saves) < 2:
                raise ValueError(
                    f"{name} has only one save, so there is nothing older to play against: train on to its "
                    "next save, or pick another bot"
                )
            if at and (at not in saves or at == saves[-1]):
                raise ValueError(f"pick one of {name}'s earlier saves to play against")
            against = f"its save at {bots._short(at or saves[0])} steps"
        points = _within(options.get("points", 512), 8, 100_000, "the points to play")
        args = ["eval", name, "--runs", str(self._runs), "--games", str(points)]
        if other:
            args += ["--vs", other]
        if at:
            args += ["--vs-at", str(at)]
        args += ["--as-bot"] if options.get("as_bot") else ["--both-ways", "--log"]
        trains = bots.running(folder) is not None
        if trains and not other and not at:  # by its number: the oldest one can be another after the pause
            args += ["--vs-at", str(at := saves[0])]
        first = f"{name}'s newest save" + ("" if trains else f" ({bots._short(saves[-1])} steps)")
        return _Plan(args, hold=0 if other else at, extra={"first": first, "second": against})

    def _plan_measure(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro measure`: matches against its earlier saves and the scripted players, and the drills."""
        if not _saves(folder):
            raise ValueError(f"{folder.root.name} has no save yet to measure")
        return _Plan(
            ["measure", folder.root.name, "--runs", str(self._runs)], extra={"folder": str(folder.root)}
        )

    def _plan_skills(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro skills`: a save's scores on the practice skills."""
        name = folder.root.name
        saves = _saves(folder)
        if not saves:
            raise ValueError(f"{name} has no save yet to score")
        at = _whole(options.get("save"), "the save")
        if at and at not in saves:
            raise ValueError(f"{name} has no save at {at:,} steps")
        games = _within(options.get("situations", 512), 2, 100_000, "the situations a skill")
        args = ["skills", name, "--runs", str(self._runs), "--games", str(games)]
        if at:
            args += ["--at", str(at)]
        if options.get("as_bot"):
            args += ["--temperature", "0"]
        return _Plan(args, extra={"save": at or saves[-1]})

    def _plan_gauntlet(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro gauntlet`: the newest save against the fixed scripted players (the report card)."""
        name = folder.root.name
        if not folder.complete_checkpoints():
            raise ValueError(f"{name} has no save yet to play with")
        return _Plan(["gauntlet", name, "--runs", str(self._runs)], extra={"folder": str(folder.root)})

    def _plan_ab(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro ab`: two settings files compared on the same seeds, on a practice task or by speed. A bot's
        own settings go in as a copy that reads the same from the comparison's folder."""
        files: dict[Path, str] = {}
        labels, paths = [], []
        for side in ("a", "b"):
            label, path, text = self._settings_file(str(options.get(side) or ""))
            if text is None:
                load_toml(path, NitroConfig)  # a file with a mistake says so here, not minutes into the run
            if text is not None:
                files[path] = text
            labels.append(label)
            paths.append(path)
        if paths[0] == paths[1]:
            raise ValueError("pick two different settings files to compare")
        what = str(options.get("on") or "")
        tasks = [task["name"] for task in _tasks()]
        if what != "speed" and what not in tasks:
            raise ValueError("pick what to compare them on: a practice task, or training speed")
        made = f"{_plain_name(labels[0], 'a')}-vs-{_plain_name(labels[1], 'b')}-{what}"[:64].rstrip("-.")
        title = str(options.get("name") or "").strip() or made
        if not NAME.fullmatch(title):
            raise ValueError("the comparison's name uses letters, digits, '-', '_' and '.'")
        args = ["ab", str(paths[0]), str(paths[1])]
        if what == "speed":
            repeats = _within(options.get("repeats", 6), 2, 50, "the runs a setting")
            args += ["--speed", "--repeats", str(repeats)]
            training = [f.root.name for f in bots.bot_folders(self._runs) if bots.running(f) is not None]
            blocked = (
                f"A speed comparison needs a quiet PC: stop {', '.join(training)} first" if training else ""
            )
        else:
            seeds = _within(options.get("seeds", 10), 4, 50, "the seeds a setting")
            args += ["--task", what, "--seeds", str(seeds)]
            if options.get("with_rewards"):
                args += ["--with-rewards"]
            blocked = ""
        folder_ab = self._project / "ab"
        args += ["--folder", str(folder_ab), "--name", title]
        extra = {"a": labels[0], "b": labels[1], "name": title, "folder": str(folder_ab / title)}
        return _Plan(args, blocked, files=files, extra=extra)

    def _plan_surgery(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro surgery`: a new bot from the newest save with every hidden layer some times as wide."""
        name = folder.root.name
        network = _network(folder)
        if network is None:
            raise ValueError(f"{name}'s settings cannot be read: fix them first")
        if network["problem"]:
            raise ValueError(network["problem"])
        factor = _within(options.get("widen", 2), 2, 8, "how many times wider")
        made = str(options.get("new_name") or "").strip() or f"{name}-x{factor}"
        self._check_new_name(made)
        args = ["surgery", name, "--widen", str(factor), "--as", made, "--runs", str(self._runs)]
        return _Plan(args, extra={"made": made})

    def _plan_settings(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro check-settings`: a settings file's mistakes, its networks' size and the notes on it."""
        _, path, text = self._settings_file(str(options.get("file") or f"bot:{folder.root.name}"))
        return _Plan(["check-settings", str(path)], files={} if text is None else {path: text})

    def _plan_export(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro export`: the newest save as an RLBot bot folder, under the name RLBot shows for it."""
        name = folder.root.name
        if not folder.complete_checkpoints():
            raise ValueError(f"{name} has no save yet to make a bot of")
        shown = str(options.get("bot_name") or "").strip()
        if shown and not _SHOWN_NAME.match(shown):
            raise ValueError("the name RLBot shows is up to 40 characters, without quotes or backslashes")
        args = ["export", name, "--runs", str(self._runs)]
        if shown and shown != name:
            args += ["--bot-name", shown]
        files: dict[Path, str] = {}
        car = options.get("car")
        if car is not None:  # a design picked in the editor: kept in the bot's folder, given to the export
            try:
                design = loadout.checked(car)
            except loadout.LoadoutError as err:
                raise ValueError(f"the car design: {err}") from None
            path = folder.root / loadout.FILE
            files[path] = loadout.to_toml(design)
            args += ["--loadout", str(path)]
        making = self._jobs.get(name, "export")
        blocked = "Its RLBot bot is being made now" if making is not None and not making.done else ""
        extra = {"folder": str(self._project / "bots" / name), "shown": shown or name}
        return _Plan(args, blocked, files=files, extra=extra)

    def _plan_match(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro play-match`: a match in Rocket League. One at a time: there is one Rocket League."""
        args, files, extra = matches.plan(folder, _settings(folder), options, self._runs, self._project)
        going = [
            bot for (bot, kind), run in self._tool_runs().items() if kind == "match" and not run.job.done
        ]
        going += [bot for bot, kind in self._left_tools() if kind == "match"]
        blocked = f"{going[0]} is in a match already: end that one first" if going else ""
        if not going:
            (folder.root / rlbot_match.STOP).unlink(missing_ok=True)  # one asked of an earlier match
        return _Plan(args, blocked, files=files, extra=extra)

    def _plan_pack(self, folder: RunFolder, options: dict[str, Any]) -> _Plan:
        """`nitro pack`: the bot in one file in the packs folder, for another computer."""
        name = folder.root.name
        out = self._project / "packs" / f"{name}-{time.strftime('%Y-%m-%d-%H%M%S')}{pack.SUFFIX}"
        args = ["pack", name, "--runs", str(self._runs), "--to", str(out)]
        if options.get("all_saves"):
            args += ["--all-saves"]
        # The arena files (game files) only when asked for.
        args += ["--include-meshes"] if options.get("meshes") else ["--no-meshes"]
        if options.get("who") == "others":
            args += ["--for-others"]
        first = bots.running(folder) is not None and not _saves(folder)
        blocked = f"{name} has no save yet: pack it once it has one" if first else ""
        blocked = blocked or bots.unusable_saves(folder)
        return _Plan(args, blocked, extra={"file": str(out), "folder": str(out.parent)})

    def _settings_file(self, ident: str) -> tuple[str, Path, str | None]:
        """A settings file the page chose, by its id in `tool_choices`: a short label, its path, and for a
        bot's own settings ("bot:<name>") the text to write there first. A bot's file names its folders
        relative to where the bot was made, so a command reads a copy with them written in full."""
        if not ident:
            raise ValueError("pick a settings file")
        found = next((file for file in self._files() if file["id"] == ident), None)
        if found is None:
            raise ValueError(f"there is no settings file called {ident}")
        if not ident.startswith("bot:"):
            return found["path"].stem, found["path"], None
        folder = self._folder(ident[len("bot:") :])
        try:
            text = _standalone(folder)
        except ConfigError:  # a file with a mistake goes as it is: the command says what is wrong with it
            text = folder.settings.read_text(encoding="utf-8-sig")
        return folder.root.name, found["path"], text

    def _files(self) -> list[dict[str, Any]]:
        """Every settings file a tool can be pointed at: each bot's own (under "bot:<name>", read as a copy
        kept in the runs folder), then the presets, my-settings and library files. One that
        does not read is `broken`."""
        files: list[dict[str, Any]] = []
        listed: set[Path] = set()

        def add(ident: str, title: str, group: str, path: Path, about: str = "") -> None:
            listed.add(path.resolve())
            entry = {"id": ident, "title": title, "group": group, "path": path}
            files.append({**entry, "about": about or "has a mistake", "broken": not about})

        for folder in sorted(bots.bot_folders(self._runs), key=lambda f: f.root.name.lower()):
            name = folder.root.name
            try:
                config = bots.listed_settings(folder)[0]
                about = resources.describe_settings(config) if config is not None else ""
            except (ConfigError, OSError, ValueError, KeyError):
                about = ""
            copy = self._runs / ".dashboard" / "compare" / f"{name}.toml"
            add(f"bot:{name}", f"{name}'s settings", "bot", copy, about)
        presets = self._project / "configs" / "presets"
        for source in resources.settings_sources(self._project, self._library):
            ident = source["id"]
            path = Path(ident[len("file:") :]) if ident.startswith("file:") else presets / f"{ident}.toml"
            add(ident, source["title"], source["group"], path, source["about"])
        # The files those lists leave out because they do not read.
        mine = self._project / "my-settings"
        folders = {"preset": presets, "my-settings": mine}
        others = [
            (group, path) for group, folder in folders.items() for path in sorted(folder.glob("*.toml"))
        ]
        others += [
            ("library", Path(entry["path"]))
            for entry in self._library.entries()
            if entry["kind"] == "settings" and entry["problem"]
        ]
        for group, path in others:
            if path.resolve() not in listed:
                add("file:" + str(path.resolve()), path.stem.replace("_", " "), group, path)
        return files

    def _typed(self, args: list[str]) -> str:
        """`nitro <args>` as one would type it in NitroLearn's folder: without `--runs` when it is the usual
        runs folder, and with files inside the project named from there."""
        shown: list[str] = []
        usual = (self._project / "runs").resolve()
        skip = False
        for i, arg in enumerate(args):
            if skip:
                skip = False
            elif arg == "--runs" and Path(args[i + 1]).resolve() == usual:
                skip = True
            else:
                shown.append(self._short(arg))
        return f"{COMMAND} " + " ".join(f'"{arg}"' if " " in arg else arg for arg in shown)

    def _short(self, arg: str) -> str:
        path = Path(arg)
        if not path.is_absolute():
            return arg
        try:
            # Forward slashes on every OS: the command reads the same, and Windows takes them too.
            return path.resolve().relative_to(self._project.resolve()).as_posix()
        except ValueError:
            return arg

    def _rlbot_bot(self, name: str) -> dict[str, Any] | None:
        """The bot's RLBot bot folder as `nitro export` made it (bots/<name> in the project): the name RLBot
        shows, the steps of the save it holds, and whether its program is there. None when not made."""
        folder = self._project / "bots" / name
        try:
            text = (folder / "bot.toml").read_text(encoding="utf-8")
            made = (folder / "policy.nwt").stat().st_mtime
        except OSError:
            return None
        shown = re.search(r'^name = "(.*)"$', text, re.MULTILINE)
        steps = re.search(r"([\d,]+) agent steps", text)
        programs = re.findall(r'^run_command\w* = "(?:\./|\.\\\\)?(\S+)', text, re.MULTILINE)
        return {
            "folder": str(folder),
            "name": shown.group(1) if shown else name,
            "steps": int(steps.group(1).replace(",", "")) if steps else None,
            "program": any((folder / program).is_file() for program in programs),
            "problem": str(problem) if (problem := rlbot_match.folder_problem(folder)) is not None else "",
            "at": made,
        }

    def _comparisons(self) -> list[dict[str, Any]]:
        """The comparisons with a result in the project's ab folder, newest first."""
        found = []
        for result in (self._project / "ab").glob("*/result.txt"):
            try:
                verdict = read_verdict(result.read_text(encoding="utf-8"))
                at = result.stat().st_mtime
            except OSError:
                continue
            if verdict:
                found.append({"name": result.parent.name, "at": at, "folder": str(result.parent), **verdict})
        return sorted(found, key=lambda entry: -entry["at"])[:20]


# ---------- reading what a command printed ----------
def _state(job: Job) -> str:
    if not job.done:
        return "running"
    return "stopped" if job.stopped else "done" if job.code == 0 else "failed"


def _read_left(file: Path) -> dict[str, dict[str, Any]]:
    """The tools a `LEFT` file names; none for a damaged one, or one that came with a copy of the folder."""
    found = {}
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        for kind, one in json.loads(file.read_text(encoding="utf-8")).items():
            if kind in KINDS and one["bot"] == file.parent.name:
                found[kind] = {
                    "bot": file.parent.name,
                    "pid": int(one["pid"]),
                    "born": one["born"],
                    "started": float(one["started"]),
                    "command": str(one["command"]),
                    "offset": int(one["offset"]),
                    "extra": dict(one["extra"]),
                }
    return found


def _lives(left: dict[str, Any]) -> bool:
    """Whether the command a `LEFT` file names still runs, and is not another program with its number (Stop
    ends it: one whose start is not known is left alone)."""
    born = left["born"]
    return born is not None and bots.pid_alive(left["pid"]) and bots.pid_born(left["pid"]) == born


def _tail(text: str) -> str:
    """Its last lines. The trainer of a bot that pauses for it prints there too, before and after."""
    before, paused_now, own = text.partition(paused.PAUSED + "\n")
    if paused_now:
        text = own.partition("\n$ nitro ")[0]
    elif paused.SAVES in before:
        text = next(line for line in before.splitlines() if paused.SAVES in line)
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("$ nitro ")]
    return "\n".join(lines[-8:])


def _console_from(console: Path, offset: int) -> str:
    """The newest of what the bot's console holds from byte `offset` on."""
    try:
        with console.open("rb") as handle:
            handle.seek(max(offset, handle.seek(0, os.SEEK_END) - 200_000))
            return handle.read().decode("utf-8", errors="replace").replace("\r\n", "\n")
    except OSError:
        return ""


def _output(run: _Run, ended: bool) -> str:
    """What the bot's console holds from the run's start: to its end while it runs, and once it has `ended`
    to where the console ended then. Another command of the bot (its trainer) may print there meanwhile, so
    the readers below pick the run's own lines out by what they say."""
    try:
        with run.job.console.open("rb") as handle:
            handle.seek(run.offset)
            data = handle.read(2_000_000 if run.end is None else run.end - run.offset)
    except OSError:
        return ""
    if ended and run.end is None:
        run.end, run.ended = run.offset + len(data), time.time()
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.partition(_HEADER)[2].partition("\n")[2]


def _result(kind: str, text: str, extra: dict[str, Any]) -> dict[str, Any] | None:
    if kind == "eval":
        return read_eval(text, extra["first"], extra["second"])
    if kind == "measure":
        seen = measure.view(RunFolder(Path(extra["folder"])))
        return {
            **seen,
            "headline": seen["verdict"]["headline"] if seen["measured"] else "The drills are done.",
        }
    if kind == "skills":
        return read_skills(text)
    if kind == "gauntlet":
        card = gauntlet_card.newest(Path(extra["folder"]) / gauntlet_card.REPORT)
        return {"headline": "Its report card is ready: it is on the Overview tab.", "card": card}
    if kind == "ab":
        try:
            text = (Path(extra["folder"]) / "result.txt").read_text(encoding="utf-8")
        except OSError:
            return None
        verdict = read_verdict(text, extra["a"], extra["b"])
        return None if verdict is None else {**verdict, "text": text}
    if kind == "surgery":
        made = re.search(r"^Made '([^']+)' from ", text, re.MULTILINE)
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not problems.has_command(line) and not line.startswith("Continue with")
        ]
        return {"made": made.group(1), "lines": lines} if made else None
    if kind == "settings":
        return read_check(text)
    if kind == "export":
        return read_export(text, extra["folder"])
    if kind == "pack":
        notes = [_pack_note(line[len("Note: ") :]) for line in text.splitlines() if line.startswith("Note: ")]
        size = 0
        with contextlib.suppress(OSError):
            size = Path(extra["file"]).stat().st_size
        return {"file": extra["file"], "folder": extra["folder"], "notes": notes, "bytes": size}
    return None


def _pack_note(note: str) -> str:
    """A note of `nitro pack` as the page says it: a tick box, not the command's flag."""
    older = re.match(r"(\d+) older saves? left out", note)
    if older is None:
        return problems.plain_words(note)
    return f"{older[1]} older save{'' if older[1] == '1' else 's'} left out. Tick Every save to include them."


def read_eval(text: str, first: str, second: str) -> dict[str, Any] | None:
    """What `nitro eval` printed, in plain words: who took more of the goals, by how much and how sure.
    `first` and `second` name the two sides (the command's Blue and Orange; with --both-ways each plays
    both colours). None when the output holds no result."""
    reading = re.search(r"^\s*Reading: (.+)$", text, re.MULTILINE)
    both = re.search(
        r"As Blue it scored (\d+) and let in (\d+); as Orange it\s+scored (\d+) and let in (\d+); "
        r"(\d+) ended without a goal",
        text,
    )
    one = re.search(r"Blue scored (\d+), Orange (\d+); (\d+) ended without a goal", text)
    if reading is None or (both is None and one is None):
        return None
    if both is not None:
        scored, let_in = int(both[1]) + int(both[3]), int(both[2]) + int(both[4])
        no_goal = int(both[5])
    else:
        assert one is not None
        scored, let_in, no_goal = int(one[1]), int(one[2]), int(one[3])
    points = scored + let_in + no_goal
    share = re.search(r"(\d+)% \(95% interval (\d+)% to (\d+)%\)", text)
    said = reading[1].strip()
    out: dict[str, Any] = {
        "first": first,
        "second": second,
        "scored": scored,
        "let_in": let_in,
        "no_goal": no_goal,
        "points": points,
        "reading": problems.without_commands(said),
        "share": None,
    }
    if share is None or said.startswith("Nobody scored"):
        out["winner"] = "nobody"
        out["headline"] = "Nobody scored, so there is nothing to compare."
        out["lines"] = [
            f"All {points:,} points ran out of time. Bots early in training often cannot score yet: try "
            "again after more training, or with more points.",
        ]
        return out
    low, high = int(share[2]), int(share[3])
    out |= {"share": int(share[1]), "low": low, "high": high}
    counted = (
        f"{_capital(first)} scored {scored:,} goals and let in {let_in:,}: {share[1]}% of the goals, over "
        f"{points:,} points ({no_goal:,} ended with no goal)."
    )
    sure = f"How sure: allowing for luck, its real share is between {low}% and {high}% (95 times in 100)."
    if said.startswith(("The first is clearly better", "Blue is clearly better")):
        out["winner"] = "first"
        out["headline"] = f"{_capital(first)} is clearly better than {second}."
        sure += " All of that range is above half, so this is not luck."
    elif said.startswith(("The second is clearly better", "Orange is clearly better")):
        out["winner"] = "second"
        out["headline"] = f"{_capital(second)} is clearly better than {first}."
        sure += " All of that range is below half, so this is not luck."
    else:
        out["winner"] = "neither"
        out["headline"] = "No clear difference between the two."
        sure += " That range includes an even split, so this many points cannot tell them apart; more "
        sure += "points narrow it."
    out["lines"] = [counted, sure]
    return out


def read_skills(text: str) -> dict[str, Any] | None:
    """The table `nitro skills` printed: each skill with its score, its bar and whether the bot has it."""
    rows = skill_words.rows(text)
    if not rows:
        return None
    has = sum(1 for row in rows if row["has"])
    note = re.search(r"The bar is .+$", text, re.MULTILINE)
    who = re.search(r"^Scoring (.+?) on \d+ skills?, (\d+) situations each", text, re.MULTILINE)
    return {
        "rows": rows,
        "headline": f"It reaches the bar in {has} of the {len(rows)} skills."
        if len(rows) > 1
        else rows[0]["skill"],
        "who": who.group(1) if who else "",
        "situations": int(who.group(2)) if who else None,
        "note": note.group(0) if note else "",
    }


_VERDICTS = {
    "B IS BETTER": ("b", "{b} did clearly better than {a}."),
    "B IS WORSE": ("a", "{b} did clearly worse than {a}."),
    "BORDERLINE": ("", "Borderline: a hint that they differ, not a result."),
    "NO MEASURABLE DIFFERENCE": ("", "No measurable difference between the two."),
}


def read_verdict(text: str, a: str = "A", b: str = "B") -> dict[str, Any] | None:
    """The verdict of a comparison's result (what `nitro ab` printed last and kept in result.txt)."""
    found = re.search(r"^Verdict: ([A-Z ]+?) - (.+)$", text, re.MULTILINE)
    if found is None or found[1] not in _VERDICTS:
        early = re.search(r"^Too few finished runs.*$", text, re.MULTILINE)
        return {"verdict": "", "better": "", "headline": early[0], "meaning": ""} if early else None
    better, words = _VERDICTS[found[1]]
    headline = words.format(a=a, b=b)
    return {"verdict": found[1].capitalize(), "better": better, "headline": headline, "meaning": found[2]}


def read_progress(text: str) -> dict[str, int] | None:
    """How far a comparison is, from its newest "(3 of 20); about 85 min left" line."""
    found = re.findall(r"\((\d+) of (\d+)\); about (\d+) min left", text)
    if not found:
        return None
    done, of, minutes = (int(n) for n in found[-1])
    return {"done": done, "of": of, "minutes_left": minutes}


def _listed(mistakes: list[str]) -> list[str]:
    """Each mistake for a person, with its hint after it."""
    out: list[str] = []
    for line in mistakes:
        if not line.startswith("hint:"):
            out.append(problems.listed_mistake(line))
        elif out and (hint := problems.plain_words(line[len("hint:") :].strip())):
            out[-1] = f"{out[-1].rstrip('.')}. {hint[:1].upper()}{hint[1:]}"
    return out


def read_check(text: str) -> dict[str, Any]:
    """What `nitro check-settings` printed: fine or not, its mistakes, the networks' size and the notes."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    fine = any(line.endswith(": no problems found.") for line in lines)
    count = re.search(r"^(\d+) problems? in .*:$", text, re.MULTILINE)
    mistakes: list[str] = []
    if count:
        for line in text[count.end() :].lstrip("\n").splitlines():
            if not line.startswith("  "):
                break
            mistakes.append(line.strip())
    if fine:
        headline = "No problems found."
    elif count:
        headline = f"{count[1]} {'mistake' if count[1] == '1' else 'mistakes'} to fix."
    else:
        headline = "The check stopped before it was done."
    return {
        "fine": fine,
        "headline": headline,
        "networks": next((line for line in lines if line.startswith("Networks: ")), ""),
        "notes": [problems.plain_words(line[len("Note: ") :]) for line in lines if line.startswith("Note: ")],
        "problems": _listed(mistakes),
        "details": "\n".join(mistakes),
    }


def read_export(text: str, folder: str) -> dict[str, Any]:
    """What `nitro export` printed: where the bot folder is, and whether its program was built."""
    missing = re.search(r"^The bot program is missing: (.+)$", text, re.MULTILINE)
    written = "Exported to " in text
    return {
        "folder": folder,
        "written": written,
        "program": written and missing is None,
        "missing": (
            "The bot's folder is made, but the program that plays it in RLBot is missing. Your bot is safe. "
            "Repair NitroLearn: that brings the program. Then make the RLBot bot again."
            if missing
            else ""
        ),
        "details": text[missing.start() :].strip() if missing else "",
        "actions": [problems.REPAIR] if missing else [],
    }


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


# ---------- facts read from the bot's folder ----------
def _settings(folder: RunFolder) -> NitroConfig:
    """The bot's settings, or ValueError saying to fix them."""
    try:
        return folder.load_settings()
    except (ConfigError, KeyError):
        raise ValueError(f"{folder.root.name}'s settings cannot be read: fix them first") from None


def _saved_at(folder: RunFolder) -> dict[str, float]:
    """When each save was made, by its agent steps."""
    found = {}
    for save in bots.saves_of(folder):
        with contextlib.suppress(OSError):
            found[str(int(save.name))] = (save / "state.pt").stat().st_mtime
    return found


def _saves(folder: RunFolder) -> list[int]:
    return [int(p.name) for p in folder.complete_checkpoints()]


def _whole(value: Any, what: str) -> int:
    """A whole number from the page (0 for none), or ValueError naming `what`."""
    if value in (None, "", False):
        return 0
    try:
        number = float(str(value).replace(",", "").replace("_", ""))
    except ValueError:
        raise ValueError(f"{what} is a whole number") from None
    if number != int(number) or number < 0:
        raise ValueError(f"{what} is a whole number")
    return int(number)


def _within(value: Any, low: int, high: int, what: str) -> int:
    number = _whole(value, what)
    if not low <= number <= high:
        raise ValueError(f"{what}: between {low:,} and {high:,}")
    return number


def _recorded(folder: RunFolder) -> dict[str, Any] | None:
    """When a game of the bot was last recorded (`nitro watch` writes its page and its recording into the
    bot's folder); None when never."""
    return _newest(folder, "watch.html", "watch.nlrec")


def _watched(folder: RunFolder) -> dict[str, Any] | None:
    """When a game of the bot was last recorded or first seen live (watching.WATCHED); None when never."""
    return _newest(folder, "watch.html", "watch.nlrec", WATCHED)


def _newest(folder: RunFolder, *names: str) -> dict[str, Any] | None:
    times = []
    for file in (folder.root / name for name in names):
        try:
            times.append(file.stat().st_mtime)
        except OSError:
            continue
    return {"at": max(times)} if times else None


def _network(folder: RunFolder) -> dict[str, Any] | None:
    """The bot's hidden layers as its settings have them, and why `nitro surgery` cannot widen them ("" when
    it can). None when its settings cannot be read."""
    try:
        config = bots.listed_settings(folder)[0]  # asked for every 5 s
    except (ConfigError, OSError, ValueError, KeyError):
        return None
    if config is None:
        return None
    model = config.model
    name = folder.root.name
    problem = ""
    if not bots.saves_of(folder):
        problem = f"{name} has no save yet: widening starts from a save"
    elif model.uses_attention:
        problem = f"{name} has attention networks: only plain networks can be widened"
    elif model.residual or model.value_heads_apart:
        problem = f"{name} has residual blocks or value heads: only plain networks can be widened"
    elif not (model.shared or model.policy or model.value):
        problem = f"{name} has no hidden layers to widen"
    return {
        "shared": list(model.shared),
        "policy": list(model.policy),
        "value": list(model.value),
        "problem": problem,
    }


def _standalone(folder: RunFolder) -> str:
    """The bot's settings file as it reads from any folder: the folders it names (relative to where the bot
    was made) written in full."""
    config = folder.load_settings()
    changes: dict[str, Any] = {}
    for section in dataclasses.fields(config):
        part = getattr(config, section.name)
        if not dataclasses.is_dataclass(part):
            continue
        for item in dataclasses.fields(part):
            value = getattr(part, item.name)
            if isinstance(value, Path):
                changes[f"{section.name}.{item.name}"] = value.as_posix()
            elif isinstance(value, tuple) and value and all(isinstance(p, Path) for p in value):
                changes[f"{section.name}.{item.name}"] = [p.as_posix() for p in value]
    return edits.written(folder.settings.read_text(encoding="utf-8-sig"), changes)


def _tasks() -> list[dict[str, str]]:
    """The practice tasks `nitro ab` compares on, each with what it is (its file's first words
    where `_DRILLS` has none)."""
    found = []
    for file in sorted((Path(__file__).parents[1] / "tasks").glob("*.toml")):
        first = file.read_text(encoding="utf-8").split("\n", 1)[0]
        about = re.match(r"^# Practice task: ([^.]+)\.", first)
        words = about.group(1) if about else file.stem.replace("_", " ")
        found.append({"name": file.stem, "about": _DRILLS.get(file.stem) or _capital(words)})
    return found


_BACK = 512  # rows read at once going back over the newest


def _since(m: bots.Metrics, seconds: float) -> tuple[int, float]:
    """The first row of the newest `seconds` of training in `m`, and the seconds of training from it to the
    newest row: each row's steps over its speed, added up from the newest back."""
    steps, speed = m.columns.get("agent_steps"), m.columns.get("steps_per_second")
    if steps is None or speed is None or not m.count:
        return 0, 0.0
    if seconds > SPANS["hour"] * 2:  # a day can be 200,000 rows: the kept ones, spread over the run, will do
        covered, rows = 0.0, m.rows_from(0)
        table = m.values(["agent_steps", "steps_per_second"], rows)
        k = len(rows) - 1
        while k > 0 and covered < seconds:
            now, before = table["agent_steps"][k], table["agent_steps"][k - 1]
            rate = table["steps_per_second"][k]
            if now is not None and before is not None and rate and now > before:
                covered += (now - before) / rate
            k -= 1
        return rows[k], covered
    return m.once("since", None, lambda: _back(m, (600.0, 3600.0, 4200.0)))[seconds]


def _back(m: bots.Metrics, spans: Sequence[float]) -> dict[float, tuple[int, float]]:
    """For each of `spans` (seconds, the shortest first), `_since` read row by row from the newest back."""
    found = {}
    covered, row, first = 0.0, m.count - 1, m.count
    steps: list[float | None] = []
    speed: list[float | None] = []
    for seconds in spans:
        while row > 0 and covered < seconds:
            if row <= first:  # the next rows back, read together
                first = max(0, row - _BACK)
                table = m.values(["agent_steps", "steps_per_second"], range(first, row + 1))
                steps, speed = table["agent_steps"], table["steps_per_second"]
            now, before, rate = steps[row - first], steps[row - first - 1], speed[row - first]
            if now is not None and before is not None and rate is not None and now > before and rate > 0:
                covered += (now - before) / rate
            row -= 1
        found[seconds] = (row, covered)
    return found


def _range(folder: RunFolder, m: bots.Metrics, span: str) -> tuple[int, dict[str, Any]]:
    """The first row the charts show for `span`, and what the page is told of it (`Tools.bot_charts`)."""
    marks = changes.marks(folder)
    shown: dict[str, Any] = {"span": "all", "changes": marks}
    if span in SPANS:
        first, seconds = _since(m, SPANS[span])
        return first, shown | {"span": span, "seconds": seconds}
    if span == "change":
        return m.after(marks[-1]["steps"]) if marks else 0, shown | {"span": span}
    return 0, shown


def _paid_alike(one: RunFolder, two: RunFolder) -> str:
    """Whether two bots were paid by the same rewards, whatever order they are written in."""
    paid = [_paid_by(folder) for folder in (one, two)]
    if None in paid:
        return "unknown"
    before, after = ({"rewards": rewards} for rewards in paid)
    return "differ" if settings_history.changes(before, after) else "same"


def _paid_by(folder: RunFolder) -> list[Any] | None:
    """The rewards a bot trains with now, or trained with last: those of its newest save. Its settings file
    can have been changed since; it counts for a bot without a save (or one that does not say). None when
    neither can be read."""
    if bots.running(folder) is None and (saves := folder.complete_checkpoints()):
        rewards = bots.saved_settings(saves[-1] / "state.pt").get("rewards")
        if isinstance(rewards, list):
            return rewards
    config = bots.listed_settings(folder)[0]
    return None if config is None else list(all_settings(config)["rewards"])


def _trend(m: bots.Metrics) -> dict[str, float] | None:
    """Ball touches a minute over the newest ten minutes of training and over the ten minutes an hour of
    training before; None until the metrics hold that much."""
    if _TREND not in m.columns:
        return None
    last, covered = _since(m, 600.0)
    hour, back = _since(m, 3600.0)
    before, further = _since(m, 4200.0)
    if covered < 600.0 or further < 4200.0 or before >= hour:
        return None
    now = _mean(m, _TREND, last, m.count)
    then = _mean(m, _TREND, before, hour)
    return None if now is None or then is None else {"now": now, "before": then, "minutes": back / 60}


def _mean(m: bots.Metrics, column: str, first: int, end: int) -> float | None:
    values = [v for v in m.values([column], range(first, end))[column] if v is not None]
    return sum(values) / len(values) if values else None
