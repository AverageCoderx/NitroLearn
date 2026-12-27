"""The Ladder page: a table of your bots rated by matches against each other in the simulator, one for each
game size, and its Play everyone button. `LadderPage` is a part of `nitro.dashboard.api.Api`; the matches run
as their own process (`nitro ladder play --everyone`), which writes `ladder.json` after each one, so stopping
them (or closing the window) keeps every match played. Nothing here loads PyTorch."""

from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import goback, keeper, ladder, paused, problems
from nitro.dashboard import bots
from nitro.dashboard.jobs import CONSOLE, Jobs, read_console
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder

JOB = (".ladder", "ladder")  # the jobs list's entry for the matches
LEFT_OUT = "ladder_without"  # the preference holding the bots left out
STOPPED = "Stopped from the window."  # the console's last line then
BUSY = "The ladder is playing matches: wait until it is done, or stop it on the Ladder page"


class LadderPage:
    _runs: Path
    _jobs: Jobs

    if TYPE_CHECKING:

        def _prefs(self) -> dict[str, Any]: ...
        def _busy(self, name: str) -> str: ...
        def _note_running(self, name: str, state: dict[str, Any] | None) -> None: ...
        def set_pref(self, key: str, value: Any) -> dict[str, Any]: ...

    def _ladder_folder(self) -> Path:
        return self._runs / ".dashboard" / "ladder"

    # ---------- what the page shows ----------
    @_safe
    def ladder_page(self, size: int = 0, every_save: bool = False) -> dict[str, Any]:
        """The game sizes there are players of; `size`'s bots (each with why it cannot join, if so) and table;
        who cannot play whom; how many matches Play everyone would play; and the matches under way, or how
        the last ones ended."""
        table, fits, problem = self._ladder_table()
        folders = bots.bot_folders(self._runs)
        saves = ladder.saves_of(self._runs, [f.root.name for f in folders])
        out = set(self._prefs().get(LEFT_OUT, []))
        found = [self._ladder_bot(folder, saves[folder.root.name], table, out) for folder in folders]
        there = [e.team_size for e in table.newest(saves)] + [b["size"] for b in found]
        count = {s: sum(b["size"] == s for b in found) for s in sorted({s for s in there if s})}
        if size not in count:
            size = max(count, key=lambda s: count[s], default=1)
        part = table.sized(size)
        if size not in fits:
            fits[size] = ladder.fit_with_covariance(part)
        ours = [b for b in found if b["size"] in (0, size)]  # 0: settings with a mistake
        left, joined, names = self._to_play(table, size, ours, saves)
        playing = self._playing()
        if playing is not None:
            playing["now"] = [_bot_of(table, name) for name in playing["now"]]
        return {
            "sizes": [[s, n] for s, n in count.items()],
            "size": size,
            "bots": [{k: v for k, v in b.items() if k != "saved"} for b in ours],
            "table": ladder.view(part, saves, every_save, fits[size]),
            "moved_on": part.moved_on(saves),
            "to_play": left,
            "playing": playing,
            "last": None if playing else self._last_matches(),
            "apart": [
                {**line, "who": [_bot_of(joined, n) for n in line["who"]],
                 "whom": [_bot_of(joined, n) for n in line["whom"]]}
                for line in ladder.cannot_play(joined, names) if line["whom"]
            ],
            "blocked": self._ladder_blocked(folders, pause=True),
            "pauses": self._ladder_pauses(folders),
            "problem": problem.text,
            "problem_details": problem.details,
            "problem_actions": problem.actions,
        }  # fmt: skip

    def _ladder_table(self) -> tuple[ladder.Ladder, dict[int, ladder.Fit], problems.Problem]:
        """The ladder, its fits by game size, and why it cannot be read (an empty text when it can). Read
        and fitted anew only when its file changed: the page asks every two seconds."""
        file = self._runs / ladder.FILE
        try:
            stat = file.stat()
            version = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            version = (0, 0)
        kept = self.__dict__.get("_ladder_kept")
        if kept is None or kept[0] != version:
            try:
                kept = version, ladder.read(file), {}, problems.Problem("")
            except ladder.InUse as err:
                wait = "The ladder's results are in use by another program. Try again in a moment."
                return ladder.Ladder(), {}, problems.Problem(wait, str(err))
            except ladder.LadderError as err:
                damaged = (
                    "The ladder's results are damaged, so it cannot be shown. Your bots are not changed."
                )
                new = {"do": "new_ladder", "label": "Start a new ladder"}
                return ladder.Ladder(), {}, problems.Problem(damaged, str(err), [new])
            self.__dict__["_ladder_kept"] = kept
        return kept[1], kept[2], kept[3]

    def _ladder_bot(
        self, folder: RunFolder, saves: dict[int, int], table: ladder.Ladder, out: set[str]
    ) -> dict[str, Any]:
        name = folder.root.name
        config, broken = bots.listed_settings(folder)
        size = config.env.team_size if config is not None else 0
        steps = max(saves, default=0)
        why, again = "", False
        if config is None:
            why = "its settings have a mistake" if broken else "its settings cannot be read"
        elif goback.unfinished(folder.root) and not goback.going_on(folder.root):
            why = "its saves were being moved: press Finish in the Saves list on its page"
        elif not saves:
            why = "it has no save yet"
        elif config.selector.specialists:
            why = "a multi-model bot cannot join yet"
        elif not config.env.opponents:
            why = "it trains alone, without opponents"
        elif _changed(self._runs / ladder.FILE) >= _changed(folder.settings):
            # What the last matches found out about this save, unless its settings changed since.
            why = table.apart.get(frozenset((table.name_of(_entry(name, steps, saves[steps], size)),)), "")
            again = bool(why)  # the next round tries it again
        return {
            "name": name,
            "size": size,
            "steps": steps,
            "saved": saves.get(steps, 0),
            "why": why,
            "again": again,
            "out": name in out,
        }

    def _to_play(
        self, table: ladder.Ladder, size: int, ours: list[dict[str, Any]], saves: ladder.Saves
    ) -> tuple[int, ladder.Ladder, list[str]]:
        """How many matches Play everyone would play (the pairs that turn out apart then drop out), the ladder
        with everyone who joins it, and their names there."""
        joined = ladder.Ladder(list(table.entries), table.matches, table.apart)
        joined.put(ladder.scripted_entry(ladder.ANCHOR_SCRIPT))
        names = [
            joined.put(_entry(b["name"], b["steps"], b["saved"], size))
            for b in ours
            if not b["why"] and not b["out"]
        ]
        if not names:
            return 0, joined, []
        names = [e.name for e in joined.entries if e.kind == "scripted"] + names
        return len(ladder.pairs_left(joined, names)), joined, names

    def _last_matches(self) -> dict[str, Any] | None:
        """How the last matches started here ended: "done", "stopped" or "failed" with why. Read from what
        they printed, so it is still told after the window was closed."""
        text, _ = read_console(self._ladder_folder(), 0)
        lines = [line.strip() for line in text.rsplit("\n$ nitro ", 1)[-1].splitlines()[1:] if line.strip()]
        if not lines:
            return None
        if lines[-1].startswith(ladder.FINISHED):
            return {"state": "done", "why": ""}
        if STOPPED in lines[-3:] or lines[-1] == paused.STOPPED:
            return {"state": "stopped", "why": ""}
        job = self._jobs.get(*JOB)
        found = problems.from_output("\n".join(lines), job.code if job is not None and job.done else None)
        problems.keep(found)
        return {"state": "failed", **found.view("why")}

    # ---------- playing ----------
    def _playing(self) -> dict[str, Any] | None:
        """The matches under way, started here (also when they are only loading) or in a terminal."""
        if (playing := ladder.playing(self._runs)) is not None:
            return playing
        job = self._jobs.get(*JOB)
        if job is None or job.done:
            return None
        return {"size": 0, "done": 0, "of": 0, "now": ["", ""], "since": 0.0}

    def _ladder_busy(self) -> str:
        """Why nothing else may use the graphics card or move a bot's saves now: matches are played."""
        return BUSY if self._playing() is not None else ""

    def _ladder_pauses(self, folders: list[RunFolder]) -> list[str]:
        """The bots that train and can save and stop for the matches: those with a save to carry on from."""
        found = []
        for folder in folders:
            if (state := bots.running(folder)) is not None and folder.complete_checkpoints():
                self._note_running(folder.root.name, state)  # or it would still count as starting
                found.append(folder.root.name)
        return found

    def _ladder_blocked(self, folders: list[RunFolder] | None = None, pause: bool = False) -> str:
        """Why no matches can start now: a bot trains or is about to, or a heavy tool runs. `folders`: the
        bots there are, when known; `pause`: a bot that trains may pause for them."""
        slow = "matches beside training would slow both"
        folders = bots.bot_folders(self._runs) if folders is None else folders
        for folder in folders:
            if goback.going_on(folder.root):  # it holds the bot as a trainer does
                return goback.refusal(folder.root)
        training = [f.root.name for f in folders if bots.running(f) is not None]
        pausing = self._ladder_pauses(folders) if pause else []
        if training := [name for name in training if name not in pausing]:
            are, them = ("is", "it") if len(training) == 1 else ("are", "them")
            return f"{', '.join(training)} {are} training: stop {them} first ({slow})"
        for folder in folders:
            if folder.root.name not in pausing and keeper.alive(folder):
                return f"{folder.root.name} starts again by itself in a moment (auto restart): stop it first"
            if busy := self._busy(folder.root.name):
                return busy
        return ""

    @_safe
    def ladder_start(self, size: int, pause: bool = False) -> dict[str, Any]:
        """Play everyone: every bot of `size` not left out, each pair that met least once more. With `pause`,
        bots that train save and stop for it, and carry on by themselves afterwards."""
        folders = bots.bot_folders(self._runs)
        if busy := self._ladder_busy() or self._ladder_blocked(folders, pause):
            return {"error": busy}
        args = ["ladder", "play", "--everyone", "--runs", str(self._runs), "--team-size", str(int(size))]
        for name in self._prefs().get(LEFT_OUT, []):
            args += ["--without", str(name)]
        waits = self._ladder_pauses(folders) if pause else []
        if waits:
            others = [part for name in waits[1:] for part in ("--also", name)]
            args = ["paused", "--runs", str(self._runs), *others, waits[0], *args]
        self.__dict__["_ladder_waits"] = waits
        folder = self._ladder_folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONSOLE).unlink(missing_ok=True)
        self._jobs.start(*JOB, args, folder)
        return {"started": True}

    @_safe
    def new_ladder(self) -> dict[str, Any]:
        """Sets a ladder file that cannot be read aside, so a new one can begin; refused while it reads."""
        file = self._runs / ladder.FILE
        try:
            ladder.read(file)
        except ladder.InUse:
            return {"error": "The ladder's results are in use by another program. Try again in a moment"}
        except ladder.LadderError:
            kept = file.with_name(f"ladder-damaged-{time.strftime('%Y%m%d-%H%M%S')}.json")
            file.rename(kept)
            return {"kept": kept.name}
        return {"error": "The ladder can be read, so it stays"}

    @_safe
    def ladder_stop(self) -> dict[str, Any]:
        """Ends the matches, also those started before this window was opened; every one played is kept."""
        playing, job = ladder.playing(self._runs), self._jobs.get(*JOB)
        if playing is None and (job is None or job.done):
            return {"error": "no matches are being played"}
        if job is not None:
            job.stopped = True
        with contextlib.suppress(OSError):  # it ended just now
            if playing is not None:
                os.kill(int(playing["pid"]), signal.SIGTERM)
            elif job is not None:
                if waits := self.__dict__.get("_ladder_waits"):
                    # The program around the matches ends them and starts the bots again.
                    (self._runs / waits[0] / paused.STOP).write_text("stop\n", encoding="utf-8")
                    return {"stopped": True}
                job.process.terminate()  # still loading
        for _ in range(100):
            if self._playing() is None:
                break
            time.sleep(0.05)
        else:
            return {"error": "the matches did not stop: try again"}
        with contextlib.suppress(OSError):
            (self._runs / ladder.PLAYING).unlink(missing_ok=True)
        console = self._ladder_folder() / CONSOLE
        with contextlib.suppress(OSError), console.open("a", encoding="utf-8") as out:
            out.write(f"\n{STOPPED}\n")
        return {"stopped": True}

    # ---------- a bot renamed or deleted ----------
    def _ladder_renamed(self, name: str, new_name: str) -> str:
        """The bot's saves on the ladder, their matches and whether it is left out go with its new name. Gives
        what to tell the user when the matches could not."""
        self._ladder_forget(name, new_name)
        file = self._runs / ladder.FILE
        try:
            table = ladder.read(file)
            if table.rename_run(name, new_name):
                ladder.write(file, table)
        except ladder.InUse:
            return (
                f"Its matches on the ladder are still under {name}, because another program has {file.name} "
                f"open. To move them too, rename the bot back to {name}, then to {new_name} again."
            )
        except ladder.LadderError:  # one that cannot be read is left as it is
            pass
        return ""

    def _ladder_forget(self, name: str, new_name: str = "") -> None:
        """A bot of this name made later is not left out."""
        out = self._prefs().get(LEFT_OUT, [])
        if name in out:
            self.set_pref(LEFT_OUT, [n for n in out if n != name] + ([new_name] if new_name else []))


def _changed(file: Path) -> float:
    try:
        return file.stat().st_mtime
    except OSError:
        return 0.0


def _entry(name: str, steps: int, saved: int, size: int) -> ladder.Entry:
    shown = f"{name}@{ladder.steps_words(steps)}"
    return ladder.Entry(shown, "save", run=name, steps=steps, team_size=size, saved=saved)


def _bot_of(table: ladder.Ladder, name: str) -> str:
    """The bot a save on the ladder is of, or the name as it is."""
    return next((e.run for e in table.entries if e.name == name and e.kind == "save"), name)
