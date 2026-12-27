"""A person with quick hands: every button about a bot and its saves in random order, while it trains.

    python tools/fuzz_bots.py --seconds 120 --seed 1 --out some-new-folder

Tiny bots, on the processor, in a runs folder of their own: start, stop, the trainer killed, keep a save or
not any more, go back, put back, copy, rename, grow, pack and unpack, now and then two at once. Afterwards
every bot is stopped and must train on. A find is:
- an answer of the window that is a raw error, a command or a page of Python errors;
- a save somebody keeps that is nowhere any more, one that does not read or holds other steps than its name;
- charts out of order; a bot that does not stop, or that cannot train on.
What was done is in log.txt in --out."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

from nitro import goback, problems
from nitro.build_info import check_core
from nitro.dashboard import bots
from nitro.dashboard.api import Api
from nitro.runs import RunFolder

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = """[paths]
collision_meshes = "{meshes}"
[run]
checkpoint_steps = 6000
milestone_steps = 60_000
keep_checkpoints = {keep}
console = "line"
console_seconds = 1
[env]
team_size = 1
num_arenas = 32
tick_skip = 8
[model]
policy = [32, 32]
value = [32, 32]
[ppo]
steps_per_iteration = 2048
epochs = 1
minibatches = 1
[selfplay]
enabled = {selfplay}
active_opponents = 1
past_share = 0.5
[[rewards]]
name = "face_ball"
weight = 0.25
[[rewards]]
name = "goal"
weight = 50
[[state_setters]]
name = "kickoff"
"""
MOST_BOTS = 5


class Person:
    def __init__(self, seed: int, out: Path) -> None:
        self.rng = random.Random(seed)
        self.out, self.runs = out, out / "runs"
        self.runs.mkdir(parents=True)
        self.began = time.monotonic()
        self.done: list[str] = []
        self.finds: list[str] = []
        self.kept: dict[str, str] = {}  # a kept save's contents -> which it was
        text = SETTINGS.format(
            meshes=(ROOT / "collision_meshes").as_posix(),
            keep=self.rng.choice([1, 2, 3]),
            selfplay=self.rng.choice(["true", "false"]),
        )
        (out / "bot.toml").write_text(text, encoding="utf-8")
        RunFolder.create(self.runs, "first", out / "bot.toml")
        self.api = Api(ROOT, self.runs)

    # ---------- what is there ----------
    def names(self) -> list[str]:
        return [folder.root.name for folder in bots.bot_folders(self.runs)]

    def folder(self, name: str) -> RunFolder:
        return RunFolder(self.runs / name)

    def busy(self, name: str) -> bool:
        return bots.running(self.folder(name)) is not None or self.api._starting(name)

    def note(self, words: str) -> None:
        self.done.append(f"{time.monotonic() - self.began:7.1f}  {' '.join(words.split())[:400]}")

    def find(self, words: str) -> None:
        self.finds.append(words)
        self.note(f"FIND: {words}")

    # ---------- the buttons ----------
    def press(self, what: str, button: Callable[..., Any], *args: Any) -> dict[str, Any]:
        try:
            answer: dict[str, Any] = button(*args)
        except Exception as err:  # the window catches what a button may raise
            self.find(f"{what} raised {type(err).__name__}: {err}")
            return {"error": "raised"}
        self.note(f"{what}: {json.dumps(answer, default=str)}")
        error = str(answer.get("error", ""))
        if problems.is_raw(error) or problems.has_command(error) or str(self.out) in error:
            self.find(f"{what} answered: {error}")
        return answer

    def nitro(self, what: str, *words: str) -> None:
        command = [sys.executable, "-m", "nitro", *words, "--runs", str(self.runs)]
        ended = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=300, check=False)
        said = ended.stdout + ended.stderr
        self.note(f"{what}: code {ended.returncode} {said[-300:]}")
        if "Traceback (most recent call last)" in said:
            self.find(f"{what}: {said[-1500:]}")

    def new_name(self) -> str:
        return f"bot{len(self.done)}-{self.rng.randrange(1000)}"

    def one_thing(self) -> None:
        name = self.rng.choice(self.names())
        folder, room = self.folder(name), len(self.names()) < MOST_BOTS
        saves = [int(path.name) for path in folder.complete_checkpoints()]
        steps = self.rng.choice(saves) if saves else 0
        things: list[tuple[int, Callable[[], object]]] = [
            (24, lambda: self.press(f"start {name}", self.api.start, name)),
            (14, lambda: self.press(f"stop {name}", self.api.stop, name)),
            (5, lambda: self.kill(name)),
            (4, lambda: time.sleep(self.rng.uniform(0.5, 3))),
        ]
        if saves:
            things += [
                (9, lambda: self.keep(name, steps, True)),
                (4, lambda: self.keep(name, steps, False)),
                (14, lambda: self.go_back(name, steps)),
            ]
        if set_aside := goback.stretches(folder.root):
            ident = self.rng.choice(set_aside)["id"]
            things.append(
                (10, lambda: self.press(f"put back {name}", self.api.put_training_back, name, ident))
            )
        if not self.busy(name):
            things.append(
                (4, lambda: self.press(f"rename {name}", self.api.rename_bot, name, self.new_name()))
            )
        if room:
            learned = self.rng.random() < 0.5
            things += [
                (4, lambda: self.press(f"copy {name}", self.api.copy_bot, name, self.new_name(), learned)),
                (4, lambda: self.grow(name)),
                (4, lambda: self.pack(name)),
            ]
        self.rng.choices([thing for _, thing in things], [often for often, _ in things])[0]()

    def kill(self, name: str) -> None:
        if (state := bots.running(self.folder(name))) is not None:
            self.note(f"kill {name}")
            os.kill(int(state["pid"]), signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)

    def keep(self, name: str, steps: int, on: bool) -> None:
        file = self.folder(name).checkpoints / f"{steps:012d}" / "state.pt"
        answer = self.press(f"keep {name} {steps} {on}", self.api.keep_save, name, steps, "" if on else None)
        try:
            contents = _digest(file)
        except OSError:
            return
        if answer.get("kept") is True:
            self.kept[contents] = f"{name} at {steps}"
        elif "error" not in answer:
            self.kept.pop(contents, None)

    def go_back(self, name: str, steps: int) -> None:
        plan = self.press(f"plan {name} {steps}", self.api.go_back_plan, name, steps)
        if "error" not in plan:
            which = self.rng.choice(["today", "save"])
            self.press(f"go back {name} {steps}", self.api.go_back, name, steps, which)

    def grow(self, name: str) -> None:
        self.nitro(f"grow {name}", "surgery", name, "--widen", "2", "--as", self.new_name())

    def pack(self, name: str) -> None:
        file = self.out / f"{self.new_name()}.zip"
        every = ["--all-saves"] if self.rng.random() < 0.5 else []
        self.nitro(f"pack {name}", "pack", name, "--to", str(file), "--no-meshes", *every)
        if file.exists():
            self.nitro("unpack", "unpack", str(file), "--name", self.new_name())
            file.unlink()

    # ---------- what must always hold ----------
    def look(self) -> None:
        there = set()
        for place, _, files in os.walk(self.runs):
            if "state.pt" in files:
                try:
                    there.add(_digest(Path(place) / "state.pt"))
                except OSError:  # pushed out this moment
                    continue
        for contents in [contents for contents in self.kept if contents not in there]:
            self.find(f"a kept save is gone: {self.kept.pop(contents)}")
        for name in self.names():
            folder = self.folder(name)
            if self.busy(name) or goback.going_on(folder.root):
                continue
            for save in folder.complete_checkpoints():
                try:
                    steps = int(folder._load(save)["agent_steps"])
                except Exception as err:
                    self.find(f"the save of {name} at {save.name} does not read: {err}")
                    continue
                if steps != int(save.name):
                    self.find(f"the save of {name} at {save.name} holds {steps} steps")
            if folder.metrics.is_file():
                with folder.metrics.open(encoding="utf-8") as file:
                    rows = [int(float(row["agent_steps"])) for row in csv.DictReader(file)]
                if rows != sorted(set(rows)):
                    self.find(f"the charts of {name} are out of order")

    def play(self, seconds: float) -> None:
        while time.monotonic() - self.began < seconds:
            hands = 2 if self.rng.random() < 0.2 else 1
            threads = [threading.Thread(target=self.one_thing) for _ in range(hands)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            time.sleep(self.rng.choice([0, 0, 0.2, 1, 2]))
            if self.rng.random() < 0.3:
                self.look()

    def end(self) -> None:
        """Stops every bot, looks once more and lets each train on a little."""
        for name in self.names():
            if self.busy(name):
                self.press(f"last stop {name}", self.api.stop, name)
        until = time.monotonic() + 90
        while time.monotonic() < until and any(self.busy(name) for name in self.names()):
            time.sleep(0.3)
        self.look()
        for name in self.names():
            if self.busy(name):
                self.find(f"{name} still trains 90 s after Stop")
                self.kill(name)
                continue
            before = max((int(p.name) for p in self.folder(name).complete_checkpoints()), default=0)
            self.nitro(f"train on {name}", "resume", name, "--steps", str(before + 3000))
            after = max((int(p.name) for p in self.folder(name).complete_checkpoints()), default=0)
            if after <= before:
                self.find(f"{name} did not train on from {before}: {self.done[-1]}")


def _digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the bots")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} is there already: give another --out")
    check_core()
    person = Person(args.seed, args.out.resolve())
    try:
        person.play(args.seconds)
    finally:
        person.end()
        (person.out / "log.txt").write_text("\n".join(person.done) + "\n", encoding="utf-8")
    print(f"{len(person.done)} things done, {len(person.finds)} finds; the bots now: {person.names()}")
    for find in person.finds:
        print(f"- {find[:600]}")
    return 1 if person.finds else 0


if __name__ == "__main__":
    raise SystemExit(main())
