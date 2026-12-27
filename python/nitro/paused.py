"""`nitro paused NAME -- <command>`: runs one command of NitroLearn on a bot that trains: the bot saves and
stops, the command runs, and the bot carries on. A program of its own, so closing the window in between cannot
leave the bot standing. The window's Tools use it; its Stop button writes `STOP` instead of ending this
program, which would leave the bot stopped."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from nitro import ending
from nitro.runs import RunFolder

STOP = "paused.stop"  # in the bot's folder: ends the command, and the bot carries on
SAVES = "saves and stops for this, and carries on by itself afterwards."
PAUSED = "Training is paused."  # the command's own lines come after it
STOPPED = "Stopped. The bot carries on."
_LOOK = 0.2  # seconds between two looks


def run(
    folder: RunFolder, command: Sequence[str], hold: int | None = None, also: Sequence[RunFolder] = ()
) -> int:
    """The command's own exit code; 1 when it could not begin. `hold`: a save of the bot the command needs,
    kept meanwhile (the save made on stopping could push it out). `also`: other bots that
    train and wait too."""
    from nitro.dashboard import bots
    from nitro.dashboard.jobs import spawn

    stop = folder.root / STOP
    stop.unlink(missing_ok=True)
    held = hold is not None and not (folder.checkpoints / f"{hold:012d}" / "kept").exists()
    if hold is not None and held:
        try:
            folder.keep_save(hold, "")
        except OSError:
            print(f"The save at {hold:,} steps is gone: newer ones have pushed it out.", file=sys.stderr)
            return 1
    waiting: list[RunFolder] = []
    try:
        for bot in (folder, *also):
            if not _stopped(bot):
                return 1
            waiting.append(bot)
        print(PAUSED, flush=True)
        return _command(command, stop)
    finally:
        # Whatever went wrong above or goes wrong here: the bot it stopped starts again.
        try:
            with contextlib.suppress(OSError):
                stop.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                _let_go(folder, hold, held)
        finally:
            for bot in waiting:
                if bots.running(bot) is None:
                    args = ["resume", bot.root.name, "--runs", str(bot.root.parent)]
                    spawn(args, bot.root, Path.cwd())


def _let_go(folder: RunFolder, hold: int | None, held: bool) -> None:
    if hold is not None and held:
        folder.keep_save(hold, None)


def _stopped(folder: RunFolder) -> bool:
    """Asks the trainer to save and stop, and waits until its program is gone. False when the bot must not
    be started again either: it did not train, or a problem ended it."""
    from nitro.dashboard import bots

    name = folder.root.name
    state = bots.running(folder)
    if state is None:
        print(f"{name} does not train any more, so nothing was paused. Start this again.", file=sys.stderr)
        return False
    began = time.time()
    (folder.root / bots.STOP_REQUEST).write_text("stop\n", encoding="utf-8")
    print(f"{name} {SAVES}", flush=True)
    pid = int(state.get("pid") or 0)
    while bots.running(folder) is not None or (pid and bots.pid_alive(pid)):
        time.sleep(_LOOK)
    how = ending.read(folder.root)
    if how is not None and how["how"] == "problem" and how["at"] >= began - 1:
        print(f"{name} was stopped by a problem, so this was not run: {how['why']}", file=sys.stderr)
        return False
    return True


def _command(command: Sequence[str], stop: Path) -> int:
    child = subprocess.Popen([sys.executable, "-u", "-m", "nitro", *command], stdin=subprocess.DEVNULL)
    try:
        while (code := child.poll()) is None:
            if stop.exists():
                child.terminate()
                child.wait()
                print(STOPPED, flush=True)
                return 1
            time.sleep(_LOOK)
        return code
    except BaseException:
        child.kill()
        raise
