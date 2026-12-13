"""An RLBot v5 bot as an opponent: in `[opponents] games` games the Orange cars are driven by another bot,
started from its own RLBot bot folder exactly as RLBot would start it.

NitroLearn stands in for RLBot's server (`_core.OutsideBots`): it listens on 127.0.0.1 with a port the
system picks, each bot program is started with that port and its own id, and from then on every physics
tick of its game (or every `ticks_per_packet`) the bot is sent RLBot's game packet and answers with its
cars' controls. As RLBot does, a hivemind bot gets one program per game for all its cars, any other bot one
program per car. The learner learns only from its own (Blue) cars in those games, and only they count in
the statistics (`nitro.selfplay` keeps its rows apart). The listener and the bot programs exist only while
the run trains.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import shlex
import signal
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nitro import _core
from nitro.config.schema import NitroConfig

log = logging.getLogger("nitro")


class OutsideBotError(RuntimeError):
    """An outside bot could not be read, started or reached; the message says what to fix."""


@dataclass(frozen=True)
class BotProgram:
    name: str
    folder: Path  # where the command runs
    command: str
    hivemind: bool = False  # one program drives all its team's cars (else RLBot starts one per car)


# What `opponents.one_thread` gives each bot program, unless its environment already sets it.
ONE_THREAD = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# How long a bot program has to end after being asked to, before it is ended by force.
STOP_SECONDS = 10.0


def read_bot(path: Path) -> BotProgram:
    """An RLBot v5 bot from its bot.toml (or the folder holding one): its name and how RLBot starts it."""
    if path.suffix == ".cfg" or (
        path.is_dir() and (path / "bot.cfg").is_file() and not (path / "bot.toml").is_file()
    ):
        raise OutsideBotError(
            f"{path} is an RLBot v4 bot (bot.cfg); NitroLearn plays against RLBot v5 bots (bot.toml)"
        )
    file = path / "bot.toml" if path.is_dir() else path
    if not file.is_file():
        raise OutsideBotError(f"no RLBot bot at {path}: opponents.bot names a bot.toml or its folder")
    try:
        settings = tomllib.loads(file.read_text(encoding="utf-8")).get("settings", {})
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise OutsideBotError(f"{file} could not be read: {err}") from err
    key = "run_command" if sys.platform == "win32" else "run_command_linux"
    command = settings.get(key) or settings.get("run_command")
    if not isinstance(command, str) or not command.strip():
        raise OutsideBotError(f"{file} has no [settings] {key}, so there is nothing to start")
    folder = (file.parent / str(settings.get("root_dir", ""))).resolve()
    return BotProgram(
        str(settings.get("name", file.parent.name)),
        folder,
        in_folder(command, folder),
        settings.get("hivemind") is True,
    )


def in_folder(command: str, folder: Path) -> str:
    """The command with its program given by full path when the program sits in the bot folder. Windows'
    shell does not look there when NoDefaultCurrentDirectoryInExePath is set."""
    program, _, rest = command.strip().partition(" ")
    names = (program, program + ".exe") if sys.platform == "win32" else (program,)
    for name in names:
        path = folder / name
        if not program.startswith(('"', "'")) and path.is_file():
            quoted = (
                subprocess.list2cmdline([str(path)]) if sys.platform == "win32" else shlex.quote(str(path))
            )
            return f"{quoted} {rest}".rstrip()
    return command


def records_matches(command: str) -> bool:
    """Whether a nitro_bot command writes recordings or match logs (`--record`, `--log`)."""
    return any(flag in command.split() for flag in ("--record", "--log"))


def outside_arenas(config: NitroConfig) -> list[int]:
    """The RLBot bot's games: a block of arena ids beside self-play's (`NitroConfig.opponent_arenas`).
    Arena i sits in group i % groups, so a block of ids spreads over the groups and worker threads."""
    (start, stop), _ = config.opponent_arenas()
    return list(range(start, stop))


class OutsideGames:
    """The bot programs of one run and their connections."""

    def __init__(self, config: NitroConfig):
        self.config = config.opponents
        self.program = read_bot(self.config.bot)
        if records_matches(self.program.command):
            raise OutsideBotError(
                f"{self.program.name}'s command writes recordings or match logs (--record, --log): give it a "
                "copy of the bot folder whose bot.toml starts it without them"
            )
        self.arenas = outside_arenas(config)
        # As RLBot starts them: one program per game for a hivemind bot, else one per car.
        self.per_game = 1 if self.program.hivemind else config.env.team_size
        self.bots = _core.OutsideBots(len(self.arenas) * self.per_game)
        self.processes: list[subprocess.Popen[bytes]] = []

    def start(self) -> None:
        """Starts the bot programs (one per outside game, or per car) and waits until all have connected."""
        atexit.register(self.stop)  # whatever happens to the run, the bot programs do not outlive it
        start_programs(
            self.program, self.bots, self.processes, self.config.one_thread, self.config.start_seconds,
            "game" if self.per_game == 1 else "car", "is opponents.bot a working RLBot v5 bot?",
        )  # fmt: skip

    def attach(self, envs: Any) -> None:
        """Gives each outside game's Orange cars to its bot. Called for every new set of games (after every
        save too); `nitro.selfplay` leaves those cars out of learning and the statistics."""
        for k, arena in enumerate(self.arenas):
            envs.attach_outside(
                arena,
                self.bots,
                list(range(k * self.per_game, (k + 1) * self.per_game)),
                self.program.name,
                self.config.answer_ms,
                self.config.start_seconds,
                self.config.ticks_per_packet,
            )

    def late_ticks(self) -> tuple[int, int]:
        """All copies' ticks played and ticks answered late, so far."""
        status = self.bots.status()
        return sum(s[1] for s in status), sum(s[2] for s in status)

    def gone(self) -> list[str]:
        """The copies that left or broke the protocol, with why (empty when none)."""
        found = []
        for agent_id, (state, *_) in zip(self.bots.ids, self.bots.status(), strict=False):
            if state.startswith("gone: ") and state != "gone: closed":
                found.append(f"{agent_id}: {state[len('gone: ') :]}")
        return found

    def status(self) -> list[str]:
        """One line per bot program: how it is doing, ticks played, packets sent and ticks answered late."""
        return [
            f"{agent_id}: {state}, {ticks:,} ticks, {packets:,} packets, {late:,} answered late"
            for agent_id, (state, ticks, late, packets) in zip(
                self.bots.ids, self.bots.status(), strict=False
            )
        ]

    def stop(self) -> None:
        """Ends the matches and the bot programs (and anything they started). Safe to call twice."""
        stop_programs(self.bots, self.processes)


def start_programs(
    program: BotProgram, bots: Any, processes: list[subprocess.Popen[bytes]], one_thread: bool,
    start_seconds: float, each: str, hint: str = "is it a working RLBot v5 bot?",
) -> None:  # fmt: skip
    """Starts a copy of `program` for each id of `bots` (`_core.OutsideBots`), adding them to `processes`,
    and waits
    until all have connected; on failure every copy started is ended."""
    print(
        f"Starting {len(bots.ids)} copies of {program.name} (outside bot, one per {each}, port "
        f"{bots.port} on this PC only)...",
        flush=True,
    )
    base = dict(os.environ)
    if one_thread:
        base = {name: "1" for name in ONE_THREAD} | base
    for agent_id in bots.ids:
        env = base | {
            "RLBOT_SERVER_IP": "127.0.0.1",
            "RLBOT_SERVER_PORT": str(bots.port),
            "RLBOT_AGENT_ID": agent_id,
        }
        options: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined, unused-ignore]  # Windows only
            if sys.platform == "win32"
            else {"start_new_session": True}
        )
        try:
            processes.append(
                subprocess.Popen(  # the bot's own command, run as RLBot runs it
                    program.command,
                    shell=True,
                    cwd=program.folder,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    **options,
                )
            )
        except OSError as err:
            stop_programs(bots, processes)
            raise OutsideBotError(f"{program.name} could not be started: {err}") from err
    try:
        bots.accept(float(start_seconds))
    except RuntimeError as err:
        ended = [p.returncode for p in processes if p.poll() is not None]
        stop_programs(bots, processes)
        note = f" ({len(ended)} of the programs had already exited)" if ended else ""
        raise OutsideBotError(f"{err}{note}; {hint}") from err


def stop_programs(bots: Any, processes: list[subprocess.Popen[bytes]]) -> None:
    """Ends the matches of `bots` and the programs in `processes` (and anything they started). Safe to call
    twice."""
    bots.close()
    for process in processes:
        if process.poll() is not None:
            continue
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False
            )
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                process.kill()
            else:  # the whole group: its shell alone would leave the bot itself running
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=STOP_SECONDS)
    processes.clear()
