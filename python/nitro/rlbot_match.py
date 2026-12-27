"""`nitro play-match`: a match in Rocket League with a bot, from one press: its RLBot bot is made or
brought up to date, checked, RLBot v5's own server is started, the match asked for, and followed to its
end. Every step is written to a status file for the page, and a step that fails says why, in the words of
the program that failed.

RLBot's server is RLBot's program: NitroLearn starts it as RLBot's window does and connects to it on this
PC. Offline matches only: RLBot plays no other. Nothing here loads PyTorch except making the bot
(`Match.bring_up_to_date`)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nitro import problems, rlbot_find

PORT = 23234  # where RLBot's server listens unless told otherwise
SERVER = "RLBotServer.exe" if sys.platform == "win32" else "RLBotServer"
GAME = "RocketLeague.exe"
STATUS = "match.json"  # in the bot's runs folder: how the match goes, for the page
STOP = "match.stop"  # the page asks for the end of the match by making this file
SERVER_LOG = "match_server.log"  # what RLBot's server and the bots print
RESULTS = "matches.jsonl"  # a line per match played to its end
REMAKE = "match.remake"  # the bot's program would not run: the next match makes the RLBot bot anew
# All of a match's files in the runs folder: this computer's, with its folders in them (nitro.pack leaves
# them out).
FILES = (STATUS, STATUS + ".partial", STOP, SERVER_LOG, RESULTS, REMAKE)
BOT_LOG = "last_match.txt"  # what the bot's own program said, in its RLBot folder

LENGTHS = {5: "FiveMinutes", 10: "TenMinutes", 20: "TwentyMinutes", 0: "Unlimited"}
SKILLS = {"Beginner": "Beginner", "Rookie": "Rookie", "Pro": "Pro", "AllStar": "All-Star"}
MAPS = {
    "Stadium_P": "DFH Stadium",
    "EuroStadium_P": "Mannfield",
    "cs_p": "Champions Field",
    "Park_P": "Beckwith Park",
    "UtopiaStadium_P": "Utopia Coliseum",
    "TrainStation_P": "Urban Central",
}
YOU, ITSELF = "you", "itself"

# The seconds each part may take before it counts as stuck.
ANSWERS = 30.0  # RLBot's server, an antivirus reading it first
OPENS = 300.0  # Rocket League: Epic can open it twice, or update it
JOINS = 90.0  # the bots, once their programs run
KICKS_OFF = 120.0  # the map, once everybody is there
QUIET = 45.0  # no packets in the middle of a match
GOES = 15.0  # Rocket League, being closed: RLBot's server is gone first
STILL = 12.0  # seconds of play in which a bot that works has moved
AFTER = 12.0  # RLBot's server stays this long after the end, so the scoreboard is not cut off

OPEN_RLBOT: problems.Action = {"do": "open_rlbot", "label": "Open RLBot"}
SET_UP_RLBOT: problems.Action = {"do": "set_up_rlbot", "label": "Set up RLBot"}
AGAIN: problems.Action = {"do": "play_again", "label": "Try again"}
MAKE_AGAIN: problems.Action = {"do": "make_rlbot_bot", "label": "Make RLBot bot"}


class MatchError(RuntimeError):
    """The match cannot start or go on; the message says why, `details` what a program said, `actions` the
    buttons that help."""

    def __init__(self, text: str, details: str = "", actions: Sequence[problems.Action] = ()) -> None:
        super().__init__(text)
        self.details = details
        self.actions = list(actions)


# ---------- a bot's folder, as RLBot reads it ----------
def read_toml(file: Path) -> dict[str, Any]:
    """A .toml file as RLBot reads it. MatchError in plain words when it cannot be read."""
    try:
        return tomllib.loads(file.read_bytes().decode("utf-8-sig"))
    except OSError as err:
        raise MatchError(f"{file.name} cannot be read.", str(err)) from None
    except ValueError as err:  # damaged, or not UTF-8
        raise MatchError(
            f"{file.name} in the bot's folder is damaged, so RLBot cannot read it.", f"{file}: {err}"
        ) from None


def program_of(folder: Path, command: str) -> Path | None:
    """The program a run command starts, when it is a file named in the bot's folder; None for anything else
    (python, a script's launcher), which only running it can check."""
    found = re.match(r'\s*(?:"([^"]+)"|(\S+))', command)
    if found is None:
        return None
    name = (found[1] or found[2]).replace("\\", "/")
    path = Path(name)
    if not path.is_absolute() and not name.startswith("./") and path.suffix.lower() != ".exe":
        return None
    return path if path.is_absolute() else folder / path


def folder_problem(folder: Path) -> MatchError | None:
    """Why RLBot cannot play the bot in `folder`, or None: its bot.toml is there, whole, names the bot and a
    program, and the program is there."""
    try:
        car(folder, 0)
    except MatchError as err:
        return err
    return None


def run_command(settings: dict[str, Any]) -> str:
    keys = ("run_command",) if sys.platform == "win32" else ("run_command_linux", "run_command")
    return next((str(settings[key]) for key in keys if settings.get(key)), "")


def car(folder: Path, team: int, id_ends: str = "") -> dict[str, Any]:
    """A car of the bot in `folder` as `_core.RLBotMatch` takes it, read from its bot.toml as RLBot reads
    it."""
    file = folder / "bot.toml"
    if not file.is_file():
        raise MatchError("Its RLBot bot is not there any more: make it again.", str(file), [MAKE_AGAIN])
    read = read_toml(file)
    settings = read.get("settings")
    if not isinstance(settings, dict) or not settings.get("name"):
        raise MatchError(
            "bot.toml in the bot's folder is damaged: it does not name the bot.", str(file), [MAKE_AGAIN]
        )
    folder = (folder / str(settings.get("root_dir", ""))).resolve()
    command = run_command(settings)
    if not command:
        raise MatchError("bot.toml does not say which program plays the bot.", str(file), [MAKE_AGAIN])
    program = program_of(folder, command)
    if program is not None and not program.is_file():
        raise MatchError(
            "The program that plays the bot is missing from its folder. An antivirus sometimes takes it "
            "away: allow NitroLearn's folder there, then make the RLBot bot again.",
            str(program),
            [MAKE_AGAIN],
        )
    look: dict[str, Any] = {}
    if settings.get("loadout_file"):
        with contextlib.suppress(MatchError):  # a damaged look costs the car its paint, not the match
            tables = read_toml(file.parent / str(settings["loadout_file"]))
            look = tables.get("blue_loadout" if team == 0 else "orange_loadout") or {}
    return {
        "kind": "bot",
        "team": team,
        "name": str(settings["name"]),
        "root_dir": str(folder),
        "run_command": command,
        "agent_id": str(settings.get("agent_id") or f"nitrolearn/{folder.name}") + id_ends,
        "hivemind": bool(settings.get("hivemind", False)),
        "loadout": {key: value for key, value in look.items() if isinstance(value, int | dict)},
    }


def steps_of(folder: Path) -> int | None:
    """The agent steps of the save an RLBot bot was made from, as its bot.toml says; None when it does not."""
    try:
        found = re.search(r"([\d,]+) agent steps", (folder / "bot.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return int(found[1].replace(",", "")) if found else None


def kept_name(folder: Path) -> str | None:
    """The name RLBot shows, which a bot made again keeps; also from a bot.toml RLBot would refuse."""
    try:
        text = (folder / "bot.toml").read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None
    name = re.search(r'^\s*name\s*=\s*"([^"\\\r\n]+)"', text, re.MULTILINE)
    return name[1] if name else None


# ---------- who plays ----------
@dataclass(frozen=True)
class Plan:
    """What the person chose."""

    bot: str
    versus: str = YOU  # YOU, ITSELF, "psyonix:<skill>", or another bot's folder (its bot.toml's)
    size: int = 1
    team: int = 0  # the side of the person, or of the bot when nobody plays against it: 0 Blue, 1 Orange
    minutes: int = 5
    arena: str = "Stadium_P"
    launcher: str = "auto"

    @property
    def you_play(self) -> bool:
        return self.versus == YOU

    @property
    def bot_team(self) -> int:
        return 1 - self.team if self.you_play else self.team


@dataclass(frozen=True)
class Made:
    """A bot of NitroLearn's in the match: its RLBot bot is made anew when it is older than the newest
    save."""

    name: str
    folder: Path
    newest: int
    make: Callable[[], None]


def cars(plan: Plan, folder: Path) -> list[dict[str, Any]]:
    """Everybody in the match. Against you, the bot also fills the other places of your team."""
    own = [car(folder, plan.bot_team) for _ in range(plan.size)]
    other = 1 - plan.bot_team
    if plan.you_play:
        mates = [car(folder, other) for _ in range(plan.size - 1)]
        return [{"kind": "human", "team": other}, *mates, *own]
    if plan.versus == ITSELF:
        return own + [car(folder, other) for _ in range(plan.size)]
    if plan.versus.startswith("psyonix:"):
        skill = plan.versus.partition(":")[2]
        if skill not in SKILLS:
            raise MatchError("Pick one of Rocket League's own bots.")
        return own + [{"kind": "psyonix", "team": other, "skill": skill} for _ in range(plan.size)]
    theirs = Path(plan.versus)
    theirs = theirs.parent if theirs.suffix == ".toml" else theirs
    try:
        rivals = [car(theirs, other) for _ in range(plan.size)]
    except MatchError as err:
        raise MatchError(f"{theirs.name} cannot play: {err}", err.details) from None
    if rivals[0]["agent_id"] == own[0]["agent_id"]:  # RLBot would hand each program the other's cars
        for rival in rivals:
            rival["agent_id"] += "-2"
    return own + rivals


# ---------- this PC ----------
def _registry(path: str, name: str) -> str:
    """A value of the current user's registry, "" when it is not there (or this is not Windows)."""
    if sys.platform != "win32":
        return ""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except OSError:
        return ""


def on_steam(steam: str) -> bool:
    """Whether Steam (its folder) has Rocket League (252950) in one of its libraries."""
    if not steam:
        return False
    libraries = [Path(steam)]
    with contextlib.suppress(OSError):
        text = (Path(steam) / "steamapps" / "libraryfolders.vdf").read_text("utf-8", errors="replace")
        libraries += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', text)]
    return any((library / "steamapps" / "appmanifest_252950.acf").is_file() for library in libraries)


def on_epic(program_data: str) -> bool:
    """Whether the Epic Games Launcher has Rocket League installed ("Sugar" is its name there)."""
    if not program_data:
        return False
    for file in (Path(program_data) / "Epic/EpicGamesLauncher/Data/Manifests").glob("*.item"):
        with contextlib.suppress(OSError, ValueError):
            if json.loads(file.read_text("utf-8-sig")).get("AppName") == "Sugar":
                return True
    return False


def shops() -> list[str]:
    """Where this PC has Rocket League from: "Epic", "Steam", both or neither."""
    found = ["Epic"] if on_epic(os.environ.get("PROGRAMDATA", "")) else []
    return found + (["Steam"] if on_steam(_registry(r"Software\Valve\Steam", "SteamPath")) else [])


def game_runs() -> bool | None:
    """Whether Rocket League runs; None when Windows does not say."""
    if sys.platform != "win32":
        return None
    try:
        done = subprocess.run(
            ["tasklist", "/fi", f"IMAGENAME eq {GAME}", "/fo", "csv", "/nh"],
            capture_output=True, text=True, errors="replace", check=False, timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined, unused-ignore]
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return any(row and row[0].lower() == GAME.lower() for row in csv.reader(io.StringIO(done.stdout)))


def game_without_rlbot() -> bool:
    """Whether Rocket League was opened by hand: RLBot can only play in one it opened itself. False when that
    cannot be told."""
    if not game_runs():
        return False
    ask = f"(Get-CimInstance Win32_Process -Filter \"Name='{GAME}'\").CommandLine"
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ask],
            capture_output=True, text=True, errors="replace", check=False, timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW,  # type: ignore[attr-defined, unused-ignore]
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(done.stdout.strip()) and "-rlbot" not in done.stdout.lower()


# ---------- the status the page shows ----------
STEPS = (
    ("bot", "Your bot"),
    ("rlbot", "RLBot"),
    ("game", "Rocket League"),
    ("join", "The bot joins"),
    ("play", "Kick-off"),
)


@dataclass
class Status:
    """How the match goes, written whole each time it changes."""

    file: Path
    about: dict[str, Any]
    phase: str = "starting"  # starting, playing, ended, stopped, failed
    at: str = "bot"
    note: str = ""
    score: list[int] | None = None  # Blue, Orange
    clock: float | None = None
    overtime: bool = False
    warning: str = ""
    why: str = ""
    details: str = ""
    actions: list[problems.Action] = field(default_factory=list)
    _last: str = ""

    def step(self, at: str, note: str = "") -> None:
        if (at, note) != (self.at, self.note):
            print(f"{dict(STEPS)[at]}: {note}" if note else dict(STEPS)[at], flush=True)
        self.at, self.note = at, note
        self.write()

    def view(self) -> dict[str, Any]:
        order = [name for name, _ in STEPS]
        now = order.index(self.at)
        over = self.phase in ("playing", "ended")
        steps = []
        for i, (name, title) in enumerate(STEPS):
            state = "done" if i < now or over else "todo" if i > now else "now"
            if i == now and self.phase == "failed":
                state = "failed"
            steps.append(
                {"name": name, "title": title, "state": state, "note": self.note if state == "now" else ""}
            )
        kept = ("phase", "score", "clock", "overtime", "warning", "why", "details", "actions")
        return {**self.about, "steps": steps, **{key: getattr(self, key) for key in kept}}

    def write(self) -> None:
        text = json.dumps(self.view())
        if text == self._last:
            return
        partial = self.file.with_name(self.file.name + ".partial")
        with contextlib.suppress(OSError):  # the page reads it just now: the next change writes it
            partial.write_text(text, encoding="utf-8")
            os.replace(partial, self.file)
            self._last = text


# ---------- what RLBot's server prints ----------
class ServerLog:
    """What RLBot's server and the bots it started have printed since it was last read."""

    def __init__(self, file: Path) -> None:
        self.file = file
        self.at = 0
        self.lines: list[str] = []

    def news(self) -> list[str]:
        try:
            with self.file.open("rb") as handle:
                handle.seek(self.at)
                data = handle.read()
        except OSError:
            return []
        whole = data[: data.rfind(b"\n") + 1]
        self.at += len(whole)
        fresh = _COLOURS.sub("", whole.decode("utf-8", errors="replace")).splitlines()
        self.lines += fresh
        return fresh

    def tail(self, lines: int = 25) -> str:
        return "\n".join(self.lines[-lines:])


_COLOURS = re.compile(r"\x1b\[[0-9;]*m")
_AGENTS = re.compile(r"Agents ready: (\d+) / (\d+)")
_EXITED = re.compile(r"(?:Bot|bot) (.+?) exited with error code (-?\d+)")
_LAUNCHED = re.compile(r"Launched bot: (.+)")
_NO_PROGRAM = re.compile(
    r"is not recognized as an internal or external command|No such file or directory", re.I
)
_VIRUS = re.compile(
    r"contains a virus|potentially unwanted|Access is denied|error code 5\b|error code 225\b", re.I
)
_NO_GAME = re.compile(
    r"(?:could not|couldn't|unable to|failed to) (?:find|locate|launch|start).*(?:rocket league|steam|epic)",
    re.I,
)
_REFUSED = re.compile(r"ERROR RLBotServer\s+(?:ConfigParser|.*?:.*(?:toml|config))", re.I)


def why_a_bot_stopped(name: str, lines: Sequence[str]) -> MatchError:
    """The bot's program ended before the match: what it, or Windows, said."""
    text = "\n".join(lines[-25:])
    if _NO_PROGRAM.search(text):
        return MatchError(
            f"The program that plays {name} is missing or could not be started. An antivirus sometimes "
            "takes it away: allow NitroLearn's folder there, then try again: that makes its RLBot bot anew.",
            text,
            [AGAIN],
        )
    if _VIRUS.search(text):
        return MatchError(
            f"Windows or an antivirus did not let the program that plays {name} start. Allow NitroLearn's "
            "folder in your antivirus, then try again.",
            text,
            [AGAIN],
        )
    return MatchError(
        f"The program that plays {name} stopped before the match. Try again: that makes its RLBot bot anew.",
        text,
        [AGAIN],
    )


# ---------- the match ----------
class Match:
    """One match from the press to its end. What touches the PC comes in as arguments, for the tests."""

    def __init__(
        self,
        plan: Plan,
        run: Path,
        bot: Path,
        server: Path | None,
        *,
        port: int = PORT,
        connect: Callable[[int, float], Any] | None = None,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        made: Sequence[Made] = (),
    ) -> None:
        self.plan, self.run, self.bot, self.server, self.port = plan, run, bot, server, port
        self.now, self.sleep, self.made = now, sleep, made
        self._connect = connect or _connect
        self.begun = time.time()
        self.log = ServerLog(run / SERVER_LOG)
        self.stop_file = run / STOP
        self.own_server: subprocess.Popen[bytes] | None = None
        self.client: Any = None
        self.status = Status(
            run / STATUS,
            {
                "bot": plan.bot,
                "versus": plan.versus if plan.versus in (YOU, ITSELF) else self.other_name(),
                "you": plan.team if plan.you_play else None,
                "team": plan.bot_team,
                "size": plan.size,
                "minutes": plan.minutes,
                "options": (read_status(run) or {}).get("options", {}),  # the form's, for the next time
            },
        )

    def other_name(self) -> str:
        kind, _, skill = self.plan.versus.partition(":")
        if kind == "psyonix":
            return f"Rocket League's {SKILLS.get(skill, skill)} bot"
        path = Path(self.plan.versus)
        folder = path.parent if path.suffix == ".toml" else path
        with contextlib.suppress(MatchError, KeyError, TypeError):
            return str(read_toml(folder / "bot.toml")["settings"]["name"])
        return folder.name

    def play(self) -> int:
        """The whole match; the exit code. The status file says how it ended."""
        with contextlib.suppress(OSError):
            # An old one is an earlier match's; a new one came while the bot's training was still saving.
            if self.stop_file.exists() and self.stop_file.stat().st_mtime < self.begun - 600:
                self.stop_file.unlink()
        with contextlib.suppress(OSError):
            self.log.file.unlink(missing_ok=True)  # an earlier match's, when RLBot's own server is used
        self.status.write()
        status = self.status
        try:
            self.check_pc()
            self.ready_bot()
            self.ready_rlbot()
            self.start()
            self.follow()
        except _Stopped:
            status.phase, status.note = "stopped", ""
            print("The match was stopped.", flush=True)
        except MatchError as err:
            status.phase, status.why = "failed", str(err)
            status.details, status.actions = err.details, err.actions
            print(err, file=sys.stderr, flush=True)
            if err.details:
                print(f"Details:\n{err.details}", file=sys.stderr, flush=True)
        finally:
            status.write()
            self.close()
            with contextlib.suppress(OSError):
                self.stop_file.unlink(missing_ok=True)
        return 1 if status.phase == "failed" else 0

    def check_stop(self) -> None:
        if self.stop_file.exists():
            raise _Stopped

    # ---------- the steps ----------
    def check_pc(self) -> None:
        """What only the person can put right is said first, before anything is made or opened."""
        self.status.at = "rlbot"
        if self.reach_server() is None:
            if self.server is None:
                raise MatchError(
                    "RLBot v5 is not on this PC yet. It is the free program that lets bots play in Rocket "
                    "League.",
                    actions=[SET_UP_RLBOT],
                )
            if not self.server.is_file():
                raise MatchError(
                    "RLBot has not finished setting itself up: open it once and wait until its window shows. "
                    "Then come back and try again.",
                    f"{self.server} is missing",
                    [OPEN_RLBOT, AGAIN],
                )
        self.status.at = "game"
        if game_without_rlbot():
            raise MatchError(
                "Rocket League is open, but not through RLBot, and bots cannot join it. Close Rocket League, "
                "then try again: it opens by itself.",
                actions=[AGAIN],
            )
        self.status.at = "bot"

    def ready_bot(self) -> None:
        """The newest save in each RLBot bot, and its folder as RLBot needs it."""
        remake = (self.run / REMAKE).exists()
        for made in self.made:
            fine = folder_problem(made.folder) is None
            if fine and not (made.folder / "policy.nwt").is_file():
                continue  # no policy file: made by hand, or by another version
            if not fine or steps_of(made.folder) != made.newest or remake:
                self.status.step("bot", f"making {made.name}'s RLBot bot from its newest save")
                made.make()
            self.check_stop()
        (self.run / REMAKE).unlink(missing_ok=True)
        self.cars = cars(self.plan, self.bot)  # says what is wrong with a folder

    def reach_server(self) -> Any:
        """A new connection to RLBot's server when one runs, else None."""
        try:
            return self._connect(self.port, 0.5)
        except OSError:
            return None

    def ready_rlbot(self) -> None:
        """A connection to RLBot's server: the one running, or one started here."""
        self.status.step("rlbot", "starting")
        self.client = self.reach_server()
        if self.client is not None:
            return
        if self.server is None:  # it was there a moment ago (check_pc)
            raise MatchError("RLBot was closed just now. Open it, then try again.", actions=[AGAIN])
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined, unused-ignore]
        try:
            with self.log.file.open("wb") as out:
                self.own_server = subprocess.Popen(
                    [str(self.server), str(self.port)], cwd=self.server.parent, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=subprocess.STDOUT, creationflags=flags,
                )  # fmt: skip
        except OSError as err:
            raise MatchError(
                "RLBot's program did not start. An antivirus can hold it back: allow RLBot there, then try "
                "again.",
                str(err),
                [AGAIN],
            ) from None
        until = self.now() + ANSWERS
        while self.client is None:
            self.check_stop()
            self.log.news()
            if self.own_server.poll() is not None or self.now() > until:
                raise MatchError(
                    "RLBot started but did not answer. Open RLBot once: it repairs and updates itself. Then "
                    "try again.",
                    self.log.tail(),
                    [OPEN_RLBOT, AGAIN],
                )
            self.client = self.reach_server()
            if self.client is None:
                self.sleep(0.25)

    def start(self) -> None:
        """Asks for the match, once it is sure that Rocket League can be opened."""
        self.status.step("game", "opening")
        launcher = self.plan.launcher
        if launcher == "auto":
            found = shops() if sys.platform == "win32" else ["Steam"]
            if not found and not game_runs():
                raise MatchError(
                    "Rocket League was not found on this PC. Install it from Epic Games or Steam. If it is "
                    "installed, press Change the match and say which of the two yours is from.",
                    actions=[{"do": "change_match", "label": "Change the match"}],
                )
            launcher = found[0] if found else "Epic"
        wanted = {
            "launcher": launcher,
            "map": self.plan.arena,
            "length": LENGTHS[self.plan.minutes],
            "state_setting": any("--game-speed" in c.get("run_command", "") for c in self.cars),
            "cars": self.cars,
        }
        try:
            self.client.start(json.dumps(wanted))
        except RuntimeError as err:
            raise MatchError(
                "RLBot closed before the match could start.", f"{err}\n{self.log.tail()}", [AGAIN]
            ) from None

    def follow(self) -> None:
        """Watches the match come up, and then the match, until it ends."""
        status, begun = self.status, self.now()
        since = {"opened": 0.0, "launched": 0.0, "joined": 0.0}  # when each was seen
        first_play = 0.0
        last_packet = self.now()
        frame, moved = -1, False
        while True:
            self.check_stop()
            try:
                said = self.client.follow(0.5)
            except RuntimeError as err:
                said = "closed"
                self.log.lines.append(str(err))
            self.read_log(since)
            if said == "closed":
                if status.phase == "playing" and self.game_goes():
                    raise _Stopped
                raise MatchError("RLBot closed, and the match with it.", self.log.tail(), [AGAIN])
            now = self.now()
            seen = json.loads(said) if said else None
            live = seen is not None and seen["phase"] not in ("Inactive", "Ended")
            if seen is not None and seen["frame"] != frame:
                frame, last_packet = seen["frame"], now
            if live and status.phase != "playing":
                status.phase = "playing"
                status.step("play")
            if status.phase == "playing":
                if seen is not None:
                    if seen["phase"] == "Ended":
                        status.score = seen["score"]
                        return self.ended()
                    status.score, status.overtime = seen["score"], seen["overtime"]
                    status.clock = None if seen["unlimited"] else round(seen["time_remaining"])
                    if seen["phase"] == "Active":
                        first_play = first_play or now
                    moved = moved or self.moves(seen)
                    still = not moved and first_play and now - first_play > STILL
                    status.warning = self.standing_still() if still else ""
                if now - last_packet > QUIET:
                    if game_runs() is False:
                        raise _Stopped  # Rocket League was closed: that ends a match too
                    raise MatchError(
                        "Rocket League stopped answering RLBot. This happens when the match was left, or "
                        "while the screen is off or locked.",
                        self.log.tail(),
                        [AGAIN],
                    )
                status.write()
            else:
                self.stuck(now, begun, since)

    def game_goes(self) -> bool:
        """Whether Rocket League was closed, which ends a match too: it may still be on its way out."""
        until = self.now() + GOES
        while (runs := game_runs()) and self.now() < until:
            self.check_stop()
            self.sleep(0.5)
        return runs is False

    def read_log(self, since: dict[str, float]) -> None:
        """Follows the server's own words up to the kick-off; a bot whose program ended stops the match."""
        for line in self.log.news():
            if self.status.phase == "playing":
                continue
            if "Launching Rocket League" in line:
                epic = "via Epic" in line
                self.status.step(
                    "game",
                    "opening" + ("; with Epic Games it can open twice, that is normal" if epic else ""),
                )
            elif "Connected to Rocket League" in line:
                since["opened"] = self.now()
                self.status.step("join", "starting its program")
            elif _LAUNCHED.search(line):
                since["launched"] = since["launched"] or self.now()
            elif (ready := _AGENTS.search(line)) and ready[1] == ready[2]:
                since["joined"] = self.now()
                self.status.step("play", "loading the stadium")
            elif gone := _EXITED.search(line):
                with contextlib.suppress(OSError):
                    (self.run / REMAKE).touch()
                raise why_a_bot_stopped(gone[1], self.log.lines)
            elif _NO_GAME.search(line):
                raise MatchError(
                    "RLBot could not open Rocket League. Open it once by hand to see whether it wants an "
                    "update or a sign-in, close it, then try again.",
                    self.log.tail(),
                    [AGAIN],
                )
            elif _REFUSED.search(line):
                raise MatchError(
                    "RLBot refused the match. Make the RLBot bot again: that writes its files anew.",
                    self.log.tail(),
                    [MAKE_AGAIN, AGAIN],
                )

    def stuck(self, now: float, begun: float, since: dict[str, float]) -> None:
        """Nothing for longer than it can take: which part it is, and what helps."""
        if since["joined"]:
            if now - since["joined"] > KICKS_OFF:
                raise MatchError(
                    "The bot is there, but the match did not begin. Rocket League may be waiting for you: "
                    "look at its window for a message. Then try again.",
                    self.log.tail(),
                    [AGAIN],
                )
        elif since["launched"]:
            if now - since["launched"] > JOINS:
                raise MatchError(
                    f"{self.plan.bot}'s program started but never joined the match.",
                    self.words(),
                    [MAKE_AGAIN, AGAIN],
                )
        elif now - begun > OPENS:
            # With RLBot's window open its server's words are not ours to read: only that nothing came.
            here = game_runs()
            raise MatchError(
                "Rocket League did not open. Open it once by hand to see whether it wants an update or a "
                "sign-in, close it, then try again."
                if here is False
                else "Rocket League is open, but RLBot got no answer from it. Close Rocket League and RLBot, "
                "then try again.",
                self.words(),
                [AGAIN],
            )

    def moves(self, seen: dict[str, Any]) -> bool:
        """Whether one of the bot's cars has done anything."""
        return any(c["acting"] for c in seen["cars"] if c["is_bot"] and c["team"] == self.plan.bot_team)

    def standing_still(self) -> str:
        said = [line.partition(" ")[2] for line in self.bot_words().splitlines()]
        why = next((s for s in reversed(said) if "cannot play: " in s or "coasting" in s), "")
        if "ball prediction" in why:
            why = "it needs RLBot's ball prediction and gets none. Close RLBot, then play again"
        elif trained := re.search(r"trained for (.+?)(?:;|$)", why):
            why = f"it was trained for {trained[1]}, and this match is of another size"
        else:
            why = why.partition("cannot play: ")[2] or why.removeprefix("nitro_bot: ")
        return f"{self.plan.bot} is not moving" + (f": {why.rstrip('.')}." if why else ".")

    def bot_words(self) -> str:
        """The bot's own program's words about its newest match (`last_match.txt`)."""
        file = self.bot / BOT_LOG
        try:
            if file.stat().st_mtime < self.begun - 2:
                return ""  # an earlier match's
            return file.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            return ""

    def words(self) -> str:
        return "\n".join(part for part in (self.log.tail(), self.bot_words()) if part)

    def ended(self) -> None:
        """The end: the result kept, and a moment for the scoreboard."""
        status, plan = self.status, self.plan
        assert status.score is not None
        status.phase, status.warning, status.clock = "ended", "", None
        status.write()
        own, theirs = status.score[plan.bot_team], status.score[1 - plan.bot_team]
        print(f"The match ended: {plan.bot} {own}, {status.about['versus']} {theirs}.", flush=True)
        line = {
            "at": round(time.time()), "versus": status.about["versus"], "you": plan.you_play,
            "size": plan.size,
            "minutes": plan.minutes, "score": [own, theirs], "steps": steps_of(self.bot),
        }  # fmt: skip
        with contextlib.suppress(OSError), (self.run / RESULTS).open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
        until = self.now() + AFTER
        while self.now() < until and not self.stop_file.exists():
            with contextlib.suppress(RuntimeError):
                if self.client.follow(0.5) == "closed":
                    return

    def close(self) -> None:
        """Ends what was started here: the match, and RLBot's server when it is ours. RLBot's own window and
        Rocket League stay."""
        ours = self.own_server is not None
        if self.client is not None and (ours or self.status.phase != "ended"):
            with contextlib.suppress(RuntimeError):
                self.client.stop(ours)
        self.client = None
        if self.own_server is None:
            return
        try:
            self.own_server.wait(10)
        except subprocess.TimeoutExpired:
            self.own_server.kill()
            self.own_server.wait()


class _Stopped(Exception):
    """The person ended the match."""


def _connect(port: int, patience: float) -> Any:
    from nitro import _core

    return _core.RLBotMatch(port, patience)


def server_beside(program: Path | None) -> Path | None:
    """RLBot's server next to the RLBot program found (its launcher puts it there)."""
    if program is None:
        return None
    if sys.platform == "win32" and not rlbot_find.is_v5(program):
        return None
    return program.parent / SERVER


# ---------- what the page reads ----------
def read_status(run: Path) -> dict[str, Any] | None:
    """The match's status as last written; None when there is none."""
    try:
        found = json.loads((run / STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and "phase" in found else None


def results(run: Path) -> list[dict[str, Any]]:
    """The matches played to their end, newest first; damaged lines are left out."""
    found = []
    try:
        lines = (run / RESULTS).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        with contextlib.suppress(ValueError, KeyError, TypeError):
            one = json.loads(line)
            own, theirs = one["score"]
            found.append({**one, "score": [int(own), int(theirs)]})
    return found[::-1]
