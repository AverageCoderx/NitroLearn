"""Breaks training on purpose: tiny bots with random settings, on the processor.

    python tools/fuzz_training.py ends --seconds 600      train, stop, resume (often with other settings)
    python tools/fuzz_training.py resume --seconds 600    a run with a stop must equal one without

"ends": every case must end well or with a plain sentence; a page of Python errors, a crash or a hang is a
find. "resume": something a save forgets shows as weights that differ in a bit.
`--with models` makes multi-model bots.
Each find is written with its settings to report.txt in --out, its folder kept. The same --seed makes the same
cases. Runs start as forks of this process (Linux, macOS): a case takes a second or two. It judges no setting:
nothing here learns to play."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import shutil
import signal
import sys
import time
import traceback
import types
import typing
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch

from nitro import cli, exploiters, training  # noqa: F401 - loaded once, before the forks
from nitro.build_info import check_core
from nitro.config import schema
from nitro.config.schema import NitroConfig
from nitro.dashboard import edits

ROOT = Path(__file__).resolve().parents[1]
Settings = dict[str, dict[str, Any]]

# Sections that need other programs, files or the network, and settings that need a card, start processes that
# outlive a case, or only make it slow.
SKIPPED_SECTIONS = {"paths", "wandb", "opponents", "pretrain", "start_from"}
SKIPPED = {
    "run.device", "run.cards", "run.precision", "run.auto_restart", "env.threads",
    "ppo.steps_per_iteration", "strength.anchors",
}  # fmt: skip
BASE: Settings = {
    "run": {"checkpoint_steps": 1000, "keep_checkpoints": 3, "console": "line", "console_seconds": 1.0},
    "env": {"team_size": 1, "num_arenas": 16, "observation": "nitro_v2", "tick_skip": 8},
    "model": {"policy": [16, 16], "value": [16, 16]},
    "ppo": {"steps_per_iteration": 512, "epochs": 1, "minibatches": 2},
}
POOL: Settings = {"selfplay": {"enabled": True, "active_opponents": 1, "past_share": 0.5}}
SMALL_ATTENTION = {"attention_width": 16, "attention_heads": 2, "attention_blocks": 1}
SMALL_TRANSFORMER = {
    "transformer_width": 16, "transformer_heads": 2, "transformer_layers": 1, "transformer_ff": 32
}  # fmt: skip
# What works together as one: settings that need each other, which random values would hardly ever meet.
FEATURES: list[Settings] = [
    POOL,
    {"model": {"encoder": "attention", **SMALL_ATTENTION}},
    {"model": {"encoder": "transformer", **SMALL_TRANSFORMER}},
    {"model": {"residual": True}},
    {"model": {"value_heads": ["main", "goal"]}, "ppo": {"goal_critic_weight": 0.5}},
    {"ppo": {"popart": True}},
    {"ppo": {"optimizer": "muon"}},
    {"ppo": {"microbatch": 64}},
    {"env": {"team_size": 2}},
    {"env": {"team_size": 3}},
    {"env": {"obs_team_size": 2}},
    {"env": {"team_size": 3, "obs_team_size": 3, "team_sizes": [1, 2, 3], "num_arenas": 18}},
    {"env": {"observation": "native"}},
    {"env": {"ball_prediction": [0.5, 1.0]}},
    {"env": {"groups": 1}},
    {"env": {"opponents": False}},
    {"run": {"skills_every": 1, "skills_games": 16}},
    {"run": {"saves_disk_gb": 0.0001}},
    {"run": {"metrics_max_mb": 0.001}},
]
KINDS = ("plain", "models")


@dataclasses.dataclass
class Case:
    settings: Settings
    blocks: dict[str, list[dict[str, Any]]]  # "rewards", "state_setters"
    later: dict[str, Any]  # setting -> value, changed between the stop and the resume

    def text(self) -> str:
        lines = [f"[paths]\ncollision_meshes = {json.dumps((ROOT / 'collision_meshes').as_posix())}"]
        for name, values in self.settings.items():
            lines += [f"[{name}]", *(f"{key} = {toml(value)}" for key, value in values.items())]
        for name, blocks in self.blocks.items():
            for block in blocks:
                lines += [f"[[{name}]]", *(f"{key} = {toml(value)}" for key, value in block.items())]
        return "\n".join(lines) + "\n"


def toml(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(toml, value)) + "]"
    return json.dumps(value)


class Maker:
    """Random cases, the same for the same seed."""

    def __init__(self, seed: int, kind: str, changes: int) -> None:
        self.rng = random.Random(seed)
        self.kind = kind
        self.changes = changes
        hints = typing.get_type_hints(NitroConfig)
        self.scalars = [
            (f"{section.name}.{name}", values)
            for section in dataclasses.fields(NitroConfig)
            if section.name not in SKIPPED_SECTIONS and dataclasses.is_dataclass(hints[section.name])
            for name, values in self.settings_of(hints[section.name]).items()
            if f"{section.name}.{name}" not in SKIPPED
        ]
        self.rewards = self.blocks_of(hints["rewards"])
        # Starts from files need the files.
        self.starts = {
            name: values
            for name, values in self.blocks_of(hints["state_setters"]).items()
            if not {"file", "files"} & set(values)
        }

    def values(self, hint: Any, rule: Any, default: Any) -> list[Any]:
        """Values of a setting's type inside its rule: small, big and odd ones."""
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        if hint is bool:
            return [True, False]
        if origin is typing.Literal:
            return list(args)
        if origin in (typing.Union, types.UnionType):
            return [v for arg in args if arg is not type(None) for v in self.values(arg, rule, default)]
        if origin is tuple:
            inner = self.values(args[0], rule, None)
            sizes = range(1, 4) if Ellipsis in args else [len(args)]
            if not inner:
                return []
            return [[self.rng.choice(inner) for _ in range(self.rng.choice(sizes))] for _ in range(6)]
        numbers: list[Any] = []
        if hint is int:
            numbers = [0, 1, 2, 3, 4, 8, 16, 33, 64, 1000]
        elif hint is float:
            numbers = [0.0, 1e-6, 0.01, 0.3, 0.5, 0.99, 1.0, 1.5, 10.0, 1e6]
        if numbers and isinstance(default, int | float):
            numbers += [hint(default * 2), hint(default / 2)]
        low, high = rule.minimum, rule.maximum
        return [v for v in numbers if (low is None or v >= low) and (high is None or v <= high)]

    def settings_of(self, cls: Any) -> dict[str, list[Any]]:
        hints, found = typing.get_type_hints(cls), {}
        for field in dataclasses.fields(cls):
            rule = field.metadata.get("rule")
            default = None if field.default is dataclasses.MISSING else field.default
            if rule is not None and field.name != "name":
                values = [v for v in self.values(hints[field.name], rule, default) if v != default]
                if values:
                    found[field.name] = values
        return found

    def blocks_of(self, hint: Any) -> dict[str, dict[str, list[Any]]]:
        """Every kind of block with a fixed name (a reward, a start) and its settings' values."""
        found = {}
        for cls in typing.get_args(typing.get_args(hint)[0]):
            name = next((f.default for f in dataclasses.fields(cls) if f.name == "name"), "")
            if isinstance(name, str) and name and name != "all_of":
                found[name] = self.settings_of(cls)
        return found

    def some(self, values: dict[str, list[Any]], most: int) -> dict[str, Any]:
        names = self.rng.sample(sorted(values), min(self.rng.randint(0, most), len(values)))
        return {name: self.rng.choice(values[name]) for name in names}

    def block(self, kinds: dict[str, dict[str, list[Any]]]) -> dict[str, Any]:
        name = self.rng.choice(sorted(kinds))
        # Most blocks refuse a potential on its own: rarely, or few cases would train.
        rare = () if self.rng.random() < 0.1 else ("potential",)
        values = {k: v for k, v in kinds[name].items() if k not in rare}
        return {"name": name, **self.some(values, 2)}

    def case(self) -> Case:
        rng = self.rng
        settings = {name: dict(values) for name, values in BASE.items()}
        features = rng.sample(FEATURES, rng.randint(0, 3 if self.kind == "plain" else 1))
        if self.kind == "models":
            own = self.settings_of(schema.SelectorConfig)
            own.pop("specialists", None)
            features.append({"selector": {**self.some(own, 3), "specialists": ["one", "two"]}})
        for feature in features:
            for name, values in feature.items():
                settings.setdefault(name, {}).update(values)
        for path, choices in rng.sample(self.scalars, rng.randint(0, self.changes)):
            section, name = path.split(".")
            settings.setdefault(section, {})[name] = rng.choice(choices)
        rewards = [{"name": "goal", "weight": 50.0}, {"name": "face_ball", "weight": 0.25}]
        rewards += [self.block(self.rewards) for _ in range(rng.randint(0, 2))]
        starts = [{"name": "random"}, *(self.block(self.starts) for _ in range(rng.randint(0, 2)))]
        later = {}
        if rng.random() < 0.6:
            later = {path: rng.choice(v) for path, v in rng.sample(self.scalars, rng.randint(1, 2))}
        return Case(settings, {"rewards": rewards, "state_setters": starts}, later)


def forked(work: Callable[[], int], log: Path, limit: float = 60.0) -> int:
    """`work`'s exit code from a process of its own whose output goes to `log`: 99 for an exception, 98 for a
    hang, below 0 for a signal (a crash of the core)."""
    child = os.fork()
    if child == 0:
        code = 99
        try:
            os.setsid()
            out = os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND)
            os.dup2(out, 1)
            os.dup2(out, 2)
            code = work()
        except SystemExit as err:
            code = err.code if isinstance(err.code, int) else 1
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    until = time.monotonic() + limit
    while time.monotonic() < until:
        done, status = os.waitpid(child, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.02)
    os.killpg(child, signal.SIGKILL)
    os.waitpid(child, 0)
    return 98


def nitro(folder: Path, name: str, words: Sequence[str]) -> tuple[int, str]:
    """`nitro <words>` in `folder`: its exit code and what it said."""
    log = folder / f"{name}-{words[0]}.txt"

    def work() -> int:
        os.chdir(folder)
        return cli.main(list(words))

    return forked(work, log), log.read_text(encoding="utf-8", errors="replace")


def leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from leaves(item, f"{path}[{i}]")
    else:
        yield path, value


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.nan_to_num(), b.nan_to_num())
    return bool(a == b or (a != a and b != b))


def differences(a: Any, b: Any) -> list[str]:
    """Where two saves differ, by name."""
    left, right = dict(leaves(a)), dict(leaves(b))
    unlike = [key for key in left.keys() & right.keys() if not same(left[key], right[key])]
    return sorted([*(left.keys() ^ right.keys()), *unlike])


def newest(folder: Path, name: str) -> dict[str, Any]:
    save = max((folder / "runs" / name / "checkpoints").glob("*/state.pt"))
    state: dict[str, Any] = torch.load(save, weights_only=True)
    return state


def bad(code: int, said: str) -> bool:
    return code not in (0, 1) or "Traceback (most recent call last)" in said


def ends(folder: Path, case: Case) -> tuple[str, str]:
    """How a case went ("trained", "refused" or "find") and what a find said."""
    code, said = nitro(folder, "b", ["train", "case.toml", "--name", "b", "--steps", "1500"])
    if code == 0:
        settings = folder / "runs" / "b" / "settings.toml"
        settings.write_text(edits.written(settings.read_text(encoding="utf-8"), case.later), encoding="utf-8")
        code, said = nitro(folder, "b", ["resume", "b", "--steps", "2600"])
    if bad(code, said):
        return "find", f"exit code {code}\n{said[-1500:]}"
    return ("refused" if code else "trained"), ""


def resume(folder: Path, case: Case) -> tuple[str, str]:
    """A run to 3,000 steps against one stopped at 1,000 and resumed."""
    code, said = nitro(folder, "straight", ["train", "case.toml", "--name", "straight", "--steps", "3000"])
    if code == 1 and not bad(code, said):
        return "refused", ""
    for words in (
        ["train", "case.toml", "--name", "stopped", "--steps", "1000"],
        ["resume", "stopped", "--steps", "3000"],
    ):
        if code == 0:
            code, said = nitro(folder, "stopped", words)
    if code:
        return "find", f"exit code {code}\n{said[-1500:]}"
    found = differences(newest(folder, "straight"), newest(folder, "stopped"))
    if found:  # what two straight runs differ in (a time, a rate) is no find
        nitro(folder, "again", ["train", "case.toml", "--name", "again", "--steps", "3000"])
        usual = set(differences(newest(folder, "straight"), newest(folder, "again")))
        found = [name for name in found if name not in usual]
    return ("find", f"{len(found)} values differ: {', '.join(found[:8])}") if found else ("trained", "")


def donors(out: Path) -> Path:
    """Two small bots for a multi-model bot."""
    folder = out / "donors"
    folder.mkdir()
    case = Case(BASE, {"rewards": [{"name": "goal"}], "state_setters": [{"name": "random"}]}, {})
    (folder / "case.toml").write_text(case.text(), encoding="utf-8")
    for name in ("one", "two"):
        code, said = nitro(folder, name, ["train", "case.toml", "--name", name, "--steps", "1000"])
        if code:
            raise SystemExit(f"could not make the bots the cases start from:\n{said[-1000:]}")
    return folder / "runs"


def run(check: str, kind: str, seed: int, seconds: float, cases: int, changes: int, out: Path) -> int:
    """Tries cases until `seconds` or `cases` are up; the number of finds."""
    torch.set_num_threads(1)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: give another --out")
    out.mkdir(parents=True, exist_ok=True)
    maker = Maker(seed, kind, changes)
    bots = donors(out) if kind == "models" else None
    tally = {"trained": 0, "refused": 0, "find": 0}
    until, n = time.monotonic() + seconds, 0
    while time.monotonic() < until and n < cases:
        case, folder = maker.case(), out / f"case-{n:05d}"
        n += 1
        folder.mkdir()
        if bots is not None:
            shutil.copytree(bots, folder / "runs")
        (folder / "case.toml").write_text(case.text(), encoding="utf-8")
        how, why = (ends if check == "ends" else resume)(folder, case)
        tally[how] += 1
        if how == "find":
            after = f"\nchanged before the resume: {case.later}" if check == "ends" else ""
            with (out / "report.txt").open("a", encoding="utf-8") as report:
                report.write(f"## {folder.name}\n{case.text()}{after}\n{why}\n\n")
            print(f"{folder.name}: {' '.join(why.split())[-300:]}", flush=True)
        else:
            shutil.rmtree(folder)
    print(
        f"{n} cases: {tally['trained']} went well, {tally['refused']} refused in words, {tally['find']} finds"
    )
    return tally["find"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("check", choices=("ends", "resume"))
    parser.add_argument("--with", dest="kind", choices=KINDS, default="plain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--cases", type=int, default=10**9)
    parser.add_argument("--changes", type=int, default=2, help="the most odd single settings in a case")
    parser.add_argument("--out", type=Path, default=Path("fuzz"), help="a new folder for the cases")
    args = parser.parse_args(argv)
    if not hasattr(os, "fork"):
        raise SystemExit("This tool starts its runs as forks: run it on Linux or macOS")
    check_core()  # an outdated one would refuse every case in words
    finds = run(args.check, args.kind, args.seed, args.seconds, args.cases, args.changes, args.out.resolve())
    return 1 if finds else 0


if __name__ == "__main__":
    raise SystemExit(main())
