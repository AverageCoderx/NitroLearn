"""The `nitro` command.

PyTorch is imported only by the commands that train, so `nitro doctor` still runs when PyTorch is broken.
"""

from __future__ import annotations

import _thread
import argparse
import contextlib
import dataclasses
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

from nitro import __version__, idle_threads
from nitro.config import ConfigError, NitroConfig, default_config, load_config
from nitro.config.loader import ConfigIssue
from nitro.doctor import Status, as_data, format_report, run_checks
from nitro.typed import COMMAND

if TYPE_CHECKING:
    from nitro.eval import Side
    from nitro.ladder import Ladder
    from nitro.runs import RunFolder
    from nitro.training import TrainingRun
    from nitro.transfer import Source
    from nitro.watch import Live


# How often `nitro watch --follow` looks for a newer save.
_FOLLOW_SECONDS = 20.0
DEFAULT_PRACTICE_WEIGHT = 0.2  # nitro.practice.DEFAULT_WEIGHT (not imported here: it needs NumPy)


def _settings(file: Path | None) -> NitroConfig:
    return load_config(file) if file is not None else default_config(Path.cwd())


def _no_run(name: str, runs: Path) -> str:
    from nitro.runs import no_run

    return no_run(name, runs)


def _bot_settings(file: Path, runs: Path) -> NitroConfig:
    """The settings in `file`; when there is no such file, the error also says what was probably meant."""
    if file.exists():
        return load_config(file)
    raise ConfigError(file, [ConfigIssue("", "the settings file does not exist", hint=_meant(file, runs))])


def _meant(file: Path, runs: Path) -> str:
    """What someone who typed the missing settings file `file` probably wanted: to carry a bot on, or one of
    their settings files or the starters. "" when nothing is close."""
    import difflib

    from nitro.config.schema import PROJECT
    from nitro.runs import RunFolder, resume_command

    bot = RunFolder(runs / file)
    if bot.root.parent == runs and bot.info.is_file():
        return f"'{file}' is a bot you already have. To carry it on: {resume_command(bot)}"
    folders = (Path("my-settings"), PROJECT / "my-settings", PROJECT / "configs" / "presets")
    files = {f.stem.lower(): f for folder in reversed(folders) for f in sorted(folder.glob("*.toml"))}
    typed = file.stem.lower()
    close = [name for name in files if name.startswith(typed)] if typed else []
    close = close or difflib.get_close_matches(typed, files, n=1, cutoff=0.6)
    if not close:
        return ""
    found = files[close[0]].resolve()
    here = Path.cwd().resolve()
    shown = str(found.relative_to(here) if found.is_relative_to(here) else found)
    return "did you mean " + (f'"{shown}"' if " " in shown else shown) + "?"


def _name_refused(name: str | None) -> bool:
    """Whether a new bot cannot be called `name`, which is then said; nothing has been made yet."""
    from nitro.runs import name_problem

    if name is None or not (why := name_problem(name)):
        return False
    print(f"Nothing was made: {why}. For example: my-bot", file=sys.stderr)
    return True


def _window_hint() -> str:
    """How to get a window when the system has no toolkit pywebview can use (Linux without Qt or GTK)."""
    if sys.platform.startswith("linux"):
        return (
            "On Linux the window needs Qt or GTK for Python. The simplest is Qt, inside NitroLearn's own "
            'Python: .venv/bin/python -m pip install "pywebview[qt]" - then start it again.'
        )
    return (
        "Your bots and saves are safe. Restart the PC and try again. If it still does not open, install "
        "NitroLearn again into the same folder, so its window parts are complete."
    )


def _dashboard(args: argparse.Namespace) -> int:
    from nitro.dashboard import app

    project = Path(__file__).resolve().parents[2]  # the project folder (python/nitro/cli.py)
    if not (project / "configs" / "presets").is_dir():
        project = Path.cwd()
    try:
        from webview.errors import WebViewException
    except ImportError:
        return app.run(project, args.runs.resolve(), debug=args.debug)  # it says how to install pywebview
    # pywebview logs a traceback for each window toolkit it cannot load before it gives up; the message
    # below says the same in plain words.
    logging.getLogger("pywebview").addFilter(lambda record: "cannot be loaded" not in record.getMessage())
    try:
        return app.run(project, args.runs.resolve(), debug=args.debug)
    except WebViewException as err:
        print("NitroLearn could not open its window.", file=sys.stderr)
        print(_window_hint(), file=sys.stderr)
        print(f"Details: {err}", file=sys.stderr)
        return 1


def _specialist(args: argparse.Namespace) -> int:
    """`nitro specialist`: specialist packages for lessons."""
    from nitro import specialist

    try:
        if args.action == "list":
            found = specialist.listing()
            if not found:
                print(f"No specialist packages in {specialist.FOLDER} yet.")
            for entry in found:
                if "problem" in entry:
                    print(f"{entry['name']}: cannot be used: {entry['problem']}")
                    continue
                state = "checked" if entry["checked"] else "not checked yet"
                print(
                    f"{entry['name']} ({entry['title']}): tick skip {entry['tick_skip']}, "
                    f"{len(entry['stages'])} stage(s), {state}"
                )
            return 0
        if args.action == "package":
            path = specialist.package_run(
                args.runs / args.run_folder
                if not Path(args.run_folder).is_absolute()
                else Path(args.run_folder),
                args.name,
                success=args.success,
                min_pay=args.min_pay,
                max_seconds=args.max_seconds,
                title=args.title,
                about=args.about,
                made_by=args.made_by,
                at=args.at,
                replace=args.replace,
            )
            print(
                f"Packaged as {path}. Its stages are its own training starts and its recommended rewards its "
                "own rewards, unless you write a starts.toml or a rewards.toml (docs/guide/lessons.md). "
                f"Next: {COMMAND} specialist check {args.name}"
            )
            return 0
        if args.action == "import":
            path = specialist.import_package(args.folder)
            own = sorted((path / "rewards").glob("*.rs"))
            print(f"Imported as {path}.")
            if own:
                print(
                    "It brings Rust rewards of its own: "
                    + ", ".join(p.name for p in own)
                    + ". Add them on the dashboard's Resources page and Build (or list them in "
                    f"my-settings/rust-files.txt and run {COMMAND} rebuild)."
                )
            return 0
        from nitro import lessons

        package = specialist.load(args.name)
        report = lessons.check(
            package,
            games=args.games,
            arenas=args.arenas,
            meshes=args.meshes,
            progress=lambda text: print(f"  {text}", flush=True),
        )
    except specialist.PackageError as err:
        print(err, file=sys.stderr)
        return 1
    print(f"{package.title}: the specialist's success rate from each stage")
    for entry in report["auto"]:
        print(f"  {entry['rate']:6.0%}  {entry['name']} (automatic, {entry['moments']} recorded moments)")
    for entry in report["stages"]:
        print(f"  {entry['rate']:6.0%}  {entry['name']}")
    for note in report["notes"]:
        print(f"Note: {note}")
    print(f"Written to {package.folder / specialist.CHECK}; the specialist can now teach in [[lessons]].")
    return 0


def _rebuild(args: argparse.Namespace) -> int:
    from nitro import rebuild

    root = Path(__file__).resolve().parents[2]
    if args.files is not None:
        rebuild.write_list(root, args.files)
    return rebuild.rebuild(root)


def _update(args: argparse.Namespace) -> int:
    from nitro import update

    root = Path(__file__).resolve().parents[2]
    return update.command(
        root,
        args.runs.resolve(),
        check_only=args.check,
        yes=args.yes,
        installer=args.installer,
        result=args.result,
    )


def _doctor(args: argparse.Namespace) -> int:
    config = _settings(args.settings)
    results = run_checks(config.paths.collision_meshes, __version__)
    print(json.dumps(as_data(results, __version__)) if args.json else format_report(results, __version__))
    return 1 if any(result.status is Status.FAIL for result in results) else 0


def _pc_test(args: argparse.Namespace) -> int:
    from nitro import pc_power

    return pc_power.test(Path(__file__).resolve().parents[2], args.runs.resolve())


def _fetch_meshes(args: argparse.Namespace) -> int:
    from nitro.fetch_meshes import MeshFetchError, fetch_meshes

    try:
        fetch_meshes(args.dest, args.archive)
    except MeshFetchError as err:
        print(f"Fetching the meshes failed: {err}", file=sys.stderr)
        return 1
    return 0


def _fetch_recordings(args: argparse.Namespace) -> int:
    from nitro.recordings import RecordingFetchError, fetch_recordings

    try:
        fetch_recordings(args.dest)
    except RecordingFetchError as err:
        print(f"Fetching RocketSim's recordings failed: {err}", file=sys.stderr)
        return 1
    return 0


def _install_rlbot(args: argparse.Namespace) -> int:
    from nitro import rlbot_install

    if args.status:
        return rlbot_install.status(args.runs)
    return rlbot_install.install(args.runs)


def _check_settings(args: argparse.Namespace) -> int:
    from nitro.runs import RunFolder

    folder = RunFolder(args.settings.parent)
    if args.settings == folder.settings and folder.info.is_file():  # a bot's own copy: read as its run does
        config = folder.load_settings()
    else:
        config = _bot_settings(args.settings, Path("runs"))
    if (missing := _meshes_problem(args.settings, config)) is not None:
        print(missing, file=sys.stderr)
    else:
        print(f"{args.settings}: no problems found.")
    if not config.selector.specialists:  # a selector's network reads more than the game's observation
        print(_observation_size(config))
        print(_network_size(config))
    for note in config.advice():
        print(f"Note: {note}")
    return 0 if missing is None else 1


def _meshes_problem(file: Path, config: NitroConfig) -> ConfigError | None:
    """What is wrong with the arena meshes the settings in `file` point at, checked as `nitro doctor` checks
    them: a run cannot start without them. None when they are fine."""
    from nitro.config.loader import KeyLocator
    from nitro.doctor import meshes_result

    meshes = meshes_result(config.paths.collision_meshes)
    if meshes.status is not Status.FAIL:
        return None
    where = "paths.collision_meshes"
    line = KeyLocator(file.read_text(encoding="utf-8-sig")).line_of(where)
    if _from_dashboard():
        what = f"the arena files are {meshes.detail}"
        return ConfigError(file, [ConfigIssue(where, what, line, meshes.fix)])
    return ConfigError(file, [ConfigIssue(where, meshes.raw, line, f"run {meshes.typed}")])


def _observation_size(config: NitroConfig) -> str:
    """The observation's size in one line, with what the ball prediction adds."""
    from nitro.model import BALL_PREDICTION_VALUES, observation_size

    size = observation_size(config)
    times = config.env.ball_prediction
    if not times:
        return f"Observation: {size} numbers."
    steps = config.env.ball_prediction_steps()
    rounded = ", ".join(f"{step * config.env.tick_skip / 120:.3g}" for step in steps)
    return (
        f"Observation: {size} numbers, {BALL_PREDICTION_VALUES * len(times)} of them the ball prediction at "
        f"{rounded} s ahead (rounded to whole decisions)."
    )


def _network_size(config: NitroConfig) -> str:
    """The networks' parameters in one line."""
    from nitro.model import parameter_counts

    n = parameter_counts(config)
    parts = [f"shared trunk {n['shared']:,}"] if "shared" in n else []
    parts += [f"policy {n['policy']:,}", f"value {n['value']:,}"]
    heads = [f"{key[5:]} {value:,}" for key, value in n.items() if key.startswith("head_")]
    if heads:
        parts[-1] += f" (critic trunk {n['critic_trunk']:,}; heads: {', '.join(heads)})"
    runs = "the shared trunk and the policy" if "shared" in n else "the policy"
    return f"Networks: {n['total']:,} parameters: {'; '.join(parts)}. The bot runs {n['playing']:,} ({runs})."


class _Unbroken:
    """A text stream whose writes stop quietly once the other end has gone (a closed pipe)."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._gone = False

    def write(self, text: str) -> int:
        if not self._gone:
            try:
                return int(self._stream.write(text))
            except OSError:  # BrokenPipeError among them
                self._gone = True
        return len(text)

    def flush(self) -> None:
        if not self._gone:
            try:
                self._stream.flush()
            except OSError:
                self._gone = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _train(args: argparse.Namespace) -> int:
    from nitro.runs import RunFolder, bots_hint

    if _name_refused(args.name):
        return 1
    config = _bot_settings(args.settings, args.runs)
    given = {"run": args.start_from, "at": args.start_at} if args.start_from is not None else None
    if given and config.pretrain.enabled:
        print(
            "--from and [pretrain] enabled = true both choose what the run starts from: use one.",
            file=sys.stderr,
        )
        return 1
    if given and not config.start_from.enabled:
        print(
            "--from asks for transfer learning, but the settings file switches it off ([start_from] "
            "enabled = false): set enabled = true there, or leave out --from.",
            file=sys.stderr,
        )
        return 1
    theirs: dict[str, Any] = {}
    if given:  # transfer learning, as [start_from] run = ... would
        config = dataclasses.replace(config, start_from=dataclasses.replace(config.start_from, **given))
        from nitro.transfer import TransferError

        # The source is checked before the run's folder is made, so a refused start leaves nothing behind.
        try:
            theirs = _check_source(config, args.runs)
        except (TransferError, OSError) as err:
            there = (args.runs / args.start_from).exists() or Path(args.start_from).exists()
            hint = "" if there else " " + bots_hint(args.start_from, args.runs)
            why = str(err).removeprefix("start_from.run: ").removeprefix("start_from: ").removesuffix(".")
            print(f"Nothing was made. --from {args.start_from}: {why}.{hint}", file=sys.stderr)
            return 1
    if (missing := _meshes_problem(args.settings, config)) is not None:
        print(f"Nothing was made. {missing}", file=sys.stderr)
        return 1
    try:
        folder = RunFolder.create(args.runs, args.name, args.settings, given)
    except FileExistsError as err:
        print(err, file=sys.stderr)
        return 1
    if theirs:
        from nitro.runs import with_settings

        config = with_settings(config, theirs)
        folder.copy_settings(folder.settings.read_text(encoding="utf-8"), theirs)
        if own := theirs.pop("model.activation", None):
            print(f'model.activation set to "{own}", the networks\' own: the run starts from them.')
        if theirs:
            sizes = ", ".join(f"{path} = {value}" for path, value in theirs.items())
            print(
                f"{sizes}: {args.start_from}'s own size, which a run that starts from it needs. (nitro "
                "surgery makes a copy of a bot with wider ones.)"
            )
            if config.start_from.parts == "matching" and "model.value" not in theirs:
                print(
                    f'model.value stays {list(config.model.value)} (parts = "matching"): what fits of '
                    f"{args.start_from}'s value network is taken, the rest starts fresh."
                )
    print(
        f"The run keeps its own copy of the settings: {folder.settings}. To change a setting later, stop "
        "the run, edit that copy, and resume."
    )
    if (limit := _keeper_limit(folder)) is not None:
        from nitro import keeper

        return keeper.keep(folder, args.steps, args.then_train, limit)
    return _run(config, folder, None, args.steps, args.then_train)


def _keeper_limit(folder: RunFolder) -> int | None:
    """run.auto_restart_limit when this start should keep the run training through crashes (run.auto_restart)
    and is not itself the trainer a keeper started; None otherwise (also for settings with mistakes: the
    trainer then says what is wrong)."""
    from nitro import keeper

    if keeper.kept():
        return None
    try:
        run = load_config(folder.settings).run
    except (ConfigError, OSError):
        return None
    return run.auto_restart_limit if run.auto_restart else None


def _check_source(config: NitroConfig, runs: Path) -> dict[str, Any]:
    """Checks that the save a transfer starts from (`config.start_from`, looked for in `runs`) can start
    this run, raising TransferError when not. Returns the settings the run takes over from it."""
    from nitro import transfer
    from nitro.runs import actions_problem, with_settings

    source = transfer.find_source(config.start_from, runs)
    if source is None:
        return {}
    if problem := actions_problem(source.state["learner"]["model"], f"start_from: {source.label}"):
        raise transfer.TransferError(problem)
    theirs = _source_networks(source, config)
    transfer.check(source, with_settings(config, theirs))
    return theirs


def _source_networks(source: Source, config: NitroConfig) -> dict[str, Any]:
    """The settings a run takes over from the bot it starts from (`source`), where its own differ: they are
    that bot's networks, so they keep their activation and their layer sizes (the starters' are bigger than
    they were). The sizes only when nothing else differs: the refusal then lists it all."""
    from nitro import transfer
    from nitro.runs import fixed_settings, saved_settings, with_settings

    saved, mine = saved_settings(source.state), fixed_settings(config)
    activation = {p: str(saved[p]) for p in ("model.activation",) if saved[p] != mine[p]}
    layers = ["model.shared", "model.policy", "model.value"]
    if (source.parts or config.start_from.parts) == "matching":
        layers.remove("model.value")  # a value network of another size is what "matching" is for
    sizes = {p: list(saved[p]) for p in layers if list(saved[p]) != list(mine[p])}
    sized = with_settings(config, activation | sizes)
    if not transfer.problems(source, sized) and not sized.problems():
        return activation | sizes
    return activation


def _changed_settings(folder: RunFolder, runs: Path) -> str | None:
    """`refresh_settings` of a run with no save yet, with what it takes over from the bot it starts from."""
    from nitro import transfer

    def theirs(config: NitroConfig) -> dict[str, Any] | None:
        try:
            source = transfer.find_source(config.start_from, runs)
        except (transfer.TransferError, OSError):
            return None  # training says why
        return _source_networks(source, config) if source is not None else {}

    return folder.refresh_settings(theirs)


def _new(args: argparse.Namespace) -> int:
    from nitro.runs import RunFolder

    if _name_refused(args.name):
        return 1
    _bot_settings(args.settings, args.runs)  # a settings file with mistakes makes no bot
    try:
        folder = RunFolder.create(args.runs, args.name, args.settings)
    except FileExistsError as err:
        print(err, file=sys.stderr)
        return 1
    from nitro.config.schema import PROJECT

    if args.settings.resolve().parent == PROJECT / "configs" / "presets":
        from nitro.dashboard.machine import new_bot_precision

        config = folder.load_settings()
        if fast := new_bot_precision(config, other=bool(config.start_from.run)):
            text = folder.settings.read_text(encoding="utf-8")
            folder.copy_settings(text, {"run.precision": fast})
            print(
                "It trains in fp16, which is faster on this PC's RTX card ([run] precision in its settings)."
            )
    from nitro.runs import resume_command

    name = folder.root.name
    print(
        f"Made the bot '{name}' (not started; settings: {folder.settings}). Start it here with "
        f"`{resume_command(folder)}`, or carry it to another computer with `{COMMAND} pack {name}`."
    )
    return 0


def _convert_replays(args: argparse.Namespace) -> int:
    from nitro import replays

    if args.reconvert and not args.fit_timing:
        print(
            "--reconvert converts again with the timing fit, so it cannot go with --no-fit-timing",
            file=sys.stderr,
        )
        return 1
    sources = args.folders or replays.game_folders(replays.documents())
    missing = [str(f) for f in sources if not f.is_dir()]
    if missing:
        print(f"Not a folder: {', '.join(missing)}", file=sys.stderr)
        return 1
    replays.lower_priority()
    try:
        done = replays.convert_to_store(
            sources,
            args.meshes,
            args.limit,
            args.workers,
            fit_timing=args.fit_timing,
            reconvert=args.reconvert,
        )
    except replays.ReplayError as err:
        print(f"Cannot convert: {err}", file=sys.stderr)
        return 1
    summary = replays.store_summary(replays.store_folder(args.fit_timing))
    kinds = ", ".join(f"{k} {v:,}" for k, v in summary["counts"].items()) or "none"
    if done.left_out:
        print(f"Left out: {done.left_out:,} that are broken, there twice or of a mode without a normal ball.")
    for reason, count in done.failed.most_common():
        print(f"Could not be converted ({count:,}): {reason}")
    which = "with the timing fit" if args.fit_timing else "without the timing fit"
    print(
        f"Done: {done.done:,} converted, {done.kept:,} kept, {sum(done.failed.values()):,} could not be. "
        f"The store of replays converted {which} holds {kinds} ({summary['bytes'] / 2**30:.1f} GB)."
    )
    if args.fit_timing and not args.reconvert:
        older = sum(replays.store_summary(replays.store_folder(False))["counts"].values())
        if older:
            if _from_dashboard():
                print(
                    f"{older:,} replays converted before without the timing fit were left as they are. To "
                    "convert them again too, tick Also convert those again and press Convert (this takes "
                    "hours for a big store)."
                )
                return 0
            print(
                f"{older:,} replays converted before without the timing fit were left as they are; "
                f"`{COMMAND} convert-replays --reconvert` converts them again with it (this takes hours "
                "for a big store)."
            )
    return 0


def _get_replays(args: argparse.Namespace) -> int:
    from nitro import replay_dataset, replays

    url = args.source
    if url and "://" not in url:
        url = Path(url).resolve().as_uri()  # a manifest on this computer (a packed copy, before uploading)
    url = url or (replay_dataset.CONVERTED_URL if args.converted else replay_dataset.MANIFEST_URL)
    try:
        if args.list:
            manifest = replay_dataset.fetch_manifest(url, converted=args.converted)
            print(f"To download: {manifest.about}.")
            print(manifest.credit)
            for size, row in sorted(manifest.available().items()):
                each = 1000 * row["bytes"] / row["replays"]
                print(
                    f"{size}: {row['replays']:,} replays in {row['chunks']} chunks, "
                    f"{row['bytes'] / 2**30:.1f} GB (about {each / 2**30:.1f} GB for 1,000)"
                )
            if args.converted:
                print(f"Made with {manifest.made_with()}.")
                replay_dataset.store_for(manifest)  # says so when this NitroLearn could not use them
            return 0
        convert = args.convert and not args.converted
        if convert and not (args.meshes / "soccar").is_dir():
            raise replay_dataset.DatasetError(replay_dataset.NO_ARENA)
        with replay_dataset.only_one(stoppable=True):  # the converting is part of it
            replay_dataset.get_replays(
                args.size,
                args.count,
                url,
                convert=args.convert,
                converted=args.converted,
                carry_on=args.carry_on,
            )
            if convert and any(replay_dataset.size_folder(args.size).glob("*.replay")):
                replays.lower_priority()
                done = replays.convert_to_store(
                    [replay_dataset.size_folder(args.size)],
                    args.meshes,
                    0,
                    args.workers,
                    fit_timing=args.fit_timing,
                )
                failed = sum(done.failed.values())
                if done.todo:
                    print(
                        f"Converted {done.kept:,} replays"
                        + (f"; {failed:,} could not be." if failed else ".")
                    )
            if convert and (replay_dataset.progress() or {}).get("state") == "downloaded":
                replay_dataset.note_state("ready")
    except replay_dataset.DatasetError as err:
        if err.details:
            print(f"Details for whoever helps you: {err.details}", file=sys.stderr)
        print(err, file=sys.stderr)  # last: the window shows the last words of a command
        return 1
    except replays.ReplayError as err:
        note = (
            f"The replays are downloaded and stay, but they could not be converted: {err}. Press Download "
            "again to carry on."
        )
        replay_dataset.note_state("failed", note)
        print(note, file=sys.stderr)
        return 1
    if _from_dashboard():
        if replay_dataset.places(args.size, args.converted):
            print(
                f"To teach a bot with them, press Use the {args.size} replays for a bot, under Download "
                "replays."
            )
    elif words := replay_dataset.how_to_use(args.size, args.converted):
        print(words)
    return 0


def _pretrain(args: argparse.Namespace) -> int:
    from nitro import pretrain, tracking
    from nitro.recordings import RecordingFetchError, needed_recordings
    from nitro.runs import RunFolder, all_settings, portable
    from nitro.training import resolve_device

    if _name_refused(args.name):
        return 1
    config = _bot_settings(args.settings, args.runs)
    notes: list[str] = []
    try:
        files = pretrain.recordings(args.recordings) if args.recordings else []
        if args.rocketsim:
            try:
                files += needed_recordings()
            except RecordingFetchError as err:
                raise pretrain.PretrainError(
                    f"RocketSim's recordings are not on this computer: {err}"
                ) from None
        if not files:
            raise pretrain.PretrainError(
                "Name some recordings to copy (or add --rocketsim for RocketSim's own)."
            )
        print(f"Reading {len(files)} recording(s)...")
        samples = pretrain.load(files, config, args.softness, notes, args.rows)
        train_set, held = pretrain.split(samples, args.held_out, config.run.seed)
    except pretrain.PretrainError as err:
        print(f"Cannot pretrain: {err}", file=sys.stderr)
        return 1
    for note in notes:
        print(note)
    replicar, recorded = samples.read_as["replicar"], samples.read_as["recorded"]
    if replicar or recorded:  # what each recording's rows were taken to hold
        how = "by folder" if args.rows == "auto" else "as --rows says"
        print(
            f"Read {replicar} recording(s) as made from replays with replicar and {recorded} as recorded by "
            f"the bot or RocketSim ({how})."
        )
    print(
        f"{len(samples):,} samples ({samples.skipped:,} decision steps left out at gaps); learning from "
        f"{len(train_set):,}, measuring on {len(held):,} from recordings it does not learn from."
    )
    try:
        folder = RunFolder.create(args.runs, args.name, args.settings)
    except FileExistsError as err:
        print(err, file=sys.stderr)
        return 1

    def report(epoch: pretrain.Epoch) -> None:
        print(
            f"epoch {epoch.epoch}: loss {epoch.train_loss:.3f} | held back: loss {epoch.held_loss:.3f}, "
            f"first choice agrees {epoch.held_agreement:.1%}",
            flush=True,
        )

    model, history = pretrain.train(
        config,
        train_set,
        held,
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        device=resolve_device(config.run),
        seed=config.run.seed,
        report=report,
    )
    details = {
        "recordings": [portable(f) for f in samples.files],
        "left_out": notes,
        "rows": args.rows,
        "read_as": samples.read_as,  # how many recordings were read each way
        "samples": len(samples),
        "held_out_samples": len(held),
        "softness": args.softness,
        "prev_action_dropout": config.pretrain.prev_action_dropout,  # from the settings file
        "epochs": [dataclasses.asdict(e) for e in history],
    }
    pretrain.save(folder, model, config, details)
    tracking.chart_passes(config.wandb, folder.root, all_settings(config, folder.root), details["epochs"])
    print(
        f"Saved the cloned bot as '{folder.root.name}'. Watch it with: {COMMAND} watch {folder.root.name}\n"
        f"Train on from it with: {COMMAND} train <settings> --from {folder.root.name} (it takes the clone's "
        "policy only, since cloning trains no value network: the new run's starts fresh). "
        "For your own replays, [pretrain] in the settings does all of this when a run starts."
    )
    return 0


def _resume(args: argparse.Namespace) -> int:
    from nitro import ending, goback
    from nitro.runs import RunFolder, UnreadableSave

    applied = _wait_for_previous_trainer()
    folder = RunFolder(args.runs / args.name)
    from nitro import mending

    if not folder.info.is_file() and not mending.looks_like_a_bot(folder.root):
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:  # going back to an earlier save, cut short by a power cut, ends first
        if finished := goback.finish(folder.root):
            print(f"{finished}.", flush=True)
    except goback.GoBackError as err:
        print(f"{err}.", file=sys.stderr)
        return 1
    if _training_now(folder):  # before its save is read: its trainer writes and replaces them
        return _already_training(folder)
    for line in mending.mend(folder):
        print(line, flush=True)
    if not folder.settings.is_file():
        print(
            f"The settings file of '{args.name}' is missing, and it has no save to take its settings from. "
            f"Put a copy of it back ({folder.settings}), or make a new bot.",
            file=sys.stderr,
        )
        return 1
    if (limit := _keeper_limit(folder)) is not None:
        from nitro import keeper

        return keeper.keep(folder, args.steps, args.then_train, limit)
    turns = len(goback.history(folder.root))
    so_far = folder.copy_so_far()
    try:
        # A copy so far: the copy carries on.
        state = None if so_far is not None else folder.load_latest(training=True)
    except Exception as err:  # it ends before _run, which notes every later ending
        if isinstance(err, UnreadableSave):
            ending.note(folder.root, "problem", err.in_window, unreadable=not err.locked, details=err.reader)
        else:
            ending.note(folder.root, "problem", ending.unexpected(err), details=ending.trace(err))
        raise
    if state is not None and "pretrained" in state:
        print(
            f"'{args.name}' holds a bot that only copied recordings, so it cannot train on by itself. Press "
            "New bot from this one: that bot starts with what it learned."
            if _from_dashboard()
            else f"'{args.name}' holds a bot cloned from recordings (nitro pretrain), not a training run. "
            f"Start a run from it with: {COMMAND} train <settings> --from {args.name}",
            file=sys.stderr,
        )
        return 1
    if state is not None and args.steps is not None and int(state["agent_steps"]) >= args.steps:
        print(
            f"{args.name} already has {int(state['agent_steps']):,} agent steps, past the {args.steps:,} "
            "asked for: nothing was done."
        )
        return 0
    saves = folder.complete_checkpoints()
    now = int(state["agent_steps"]) if state is not None else 0
    used = folder.checkpoints / f"{now:012d}" / "state.pt"
    # Said once: a save made since then is newer than the damaged one, whatever its steps.
    if (
        state is not None
        and now < int(saves[-1].name)
        and used.is_file()
        and used.stat().st_mtime <= (saves[-1] / "state.pt").stat().st_mtime
    ):
        ending.mishap(
            folder.root,
            "save",
            "Its newest save could not be used",
            f"It carries on from the one before, at {now:,} steps. What it learned after that is lost. "
            "Nothing was deleted.",
        )
    if state is None and so_far is None and (note := _changed_settings(folder, args.runs)):
        print(note)  # a run that stopped before its first save takes its fixed settings file
    if state is not None and (note := folder.own_copy_note()):
        print(f"Note: {note}")
    try:
        config = folder.load_settings(state)
    except ConfigError as err:
        ending.note(folder.root, "problem", f"It could not start.\n{err}")
        raise
    if state is None and config.pretrain.enabled:
        then = "then trains" if args.then_train else "stops once the copy is saved (start it again to train)"
        made = "goes on with" if (folder.root / "pretrained").is_dir() else "makes"
        has = (
            f"a save of its copy so far only ({so_far.get('learned', 0):,} replays)"
            if so_far is not None
            else "no save yet"
        )
        print(f"'{args.name}' has {has}: it {made} its copy of the replays, {then}.")
    elif state is None and _played(folder):
        file = "" if _from_dashboard() else f" with {folder.settings}"
        print(f"'{args.name}' has no save yet, so it starts again from the beginning{file}.")
    return _run(config, folder, state, args.steps, args.then_train, applied, turns=turns)


def _training_now(folder: Any) -> bool:
    from nitro.dashboard.bots import running

    return running(folder) is not None


def _already_training(folder: RunFolder) -> int:
    from nitro import goback

    print(
        f"{goback.refusal(folder.root)}."
        if goback.going_on(folder.root)
        else f"'{folder.root.name}' is already training."
        if _from_dashboard()
        else f"'{folder.root.name}' is already training in another process: one trainer a bot. Stop that "
        "one first (the dashboard's Stop, or Ctrl+C in its window).",
        file=sys.stderr,
    )
    return 1


def _played(folder: Any) -> bool:
    """Whether the bot trained before: it has a row of numbers, or a note of how training ended."""
    from nitro import ending

    try:
        with open(folder.metrics, encoding="utf-8", errors="replace") as file:
            return len(list(zip(file, range(2), strict=False))) == 2
    except OSError:
        return bool((folder.root / ending.FILE).exists())


def _carry_on(args: argparse.Namespace) -> int:
    from nitro import keeper

    return keeper.carry_on(args.runs)


TRAIN_LOG = "this bot's log (train.log in its folder)"


class _WindowWords(logging.Formatter):
    """A log line for the Console tab: settings by their names on the Settings tab, no commands."""

    def format(self, record: logging.LogRecord) -> str:
        from nitro.problems import plain_words

        said = super().format(record)
        words = plain_words(said)
        # Never dropped without a word: the whole of it is in the bot's log.
        return (
            words if len(words.partition(": ")[2]) > 1 else f"{record.levelname}: a note is in {TRAIN_LOG}."
        )


def _log_to(file: Path) -> None:
    """Everything goes to the run's train.log; warnings and errors also to the console."""
    logger = logging.getLogger("nitro")
    logger.setLevel(logging.INFO)
    # A line that cannot be written (a full disk) is dropped, not answered with logging's own traceback:
    # the run stops with a plain message when its saves cannot be written.
    logging.raiseExceptions = False
    to_file = logging.FileHandler(file, encoding="utf-8")
    to_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    to_console = logging.StreamHandler()
    to_console.setLevel(logging.WARNING)
    line = "%(levelname)s: %(message)s"
    to_console.setFormatter(_WindowWords(line) if _from_dashboard() else logging.Formatter(line))
    logger.addHandler(to_file)
    logger.addHandler(to_console)


def _run(
    config: NitroConfig,
    folder: RunFolder,
    state: dict[str, Any] | None,
    steps: int | None,
    then_train: bool = False,
    applied: bool = False,
    turns: int | None = None,
) -> int:
    """Trains `folder`, noting in running.json that it runs and taking a stop.request file (the dashboard's
    Stop and Apply) as Ctrl+C once: save, then stop. A run that copies replays first ([pretrain]) stops
    once the copy is saved, unless `then_train`. `applied`: started again after the dashboard's Apply.
    `turns`: how often the bot had gone back to a save when `state` was read."""
    import torch

    from nitro import ending, goback, keeper, training
    from nitro.dashboard.bots import (
        APPLY_RESTART,
        RUNNING,
        STOP_REQUEST,
        claim,
        start_was_stopped,
        take_request,
    )
    from nitro.dashboard.jobs import AFTER_PID, JOB_TOKEN, spawn

    request = folder.root / STOP_REQUEST
    marker = folder.root / RUNNING
    # One trainer a bot: two would delete each other's saves (a double click on Start).
    info = {
        "pid": os.getpid(),
        "started": time.time(),
        "command": sys.argv[1:2],
        "job": os.environ.get(JOB_TOKEN, ""),
        "bot": folder.root.name,  # tells a copy of this folder from the bot that trains
    }
    if not claim(folder, info):
        return _already_training(folder)
    if why := goback.went_elsewhere(folder.root, turns):  # its saves moved while this one was starting
        marker.unlink(missing_ok=True)
        print(f"{why}.", file=sys.stderr)
        return 1
    if keeper.kept() and request.is_file():
        # The dashboard's Stop while the keeper started this trainer (the keeper cleared older requests).
        what = take_request(request, wait=2.0)
        if what is not None and what != "apply":
            keeper.note_user_stop(folder)
            marker.unlink(missing_ok=True)
            print("Stop asked for from the dashboard: not starting.", flush=True)
            return 0
    elif start_was_stopped(folder):
        request.unlink(missing_ok=True)
        ending.note(folder.root, "stopped")
        marker.unlink(missing_ok=True)
        print("Stop asked for while it was starting: it did not train.", flush=True)
        return 0
    else:
        take_request(request)  # an old one from before this start (none while it is still being written)
    ending.clear(folder.root)
    finished = threading.Event()
    then = {"after": "stop"}

    def watch_requests() -> None:
        asked = False
        while not finished.wait(1.0):
            what = take_request(request)
            if what is None:
                continue  # none, or the dashboard is still writing it: next second
            if what != "apply":
                keeper.note_user_stop(folder)
            if not asked:  # once only: a second Ctrl+C would quit without saving
                asked = True
                then["after"] = "apply" if what == "apply" else "stop"
                if what == "apply":
                    training.APPLYING.set()
                print(
                    "Saving, then starting again with the changes made in the dashboard."
                    if what == "apply"
                    else "Stop asked for from the dashboard.",
                    flush=True,
                )
                _thread.interrupt_main(signal.SIGINT)  # as Ctrl+C: the handler below saves first
            elif what == "stop" and then["after"] == "apply":
                then["after"] = "stop"
                print("Stop asked for: it saves and stops, without starting again.", flush=True)

    threading.Thread(target=watch_requests, name="nitro-stop-request", daemon=True).start()
    try:
        code = _run_until_stopped(config, folder, state, steps, then_train, applied)
        if then["after"] == "apply" and code == 0:
            ending.note(folder.root, "applied")
    except torch.cuda.OutOfMemoryError as err:
        logging.getLogger("nitro").info("Training stopped: %s", err, exc_info=True)  # train.log
        why = _card_full(config, folder, copying=state is None and config.pretrain.enabled and not then_train)
        print(f"\nTraining stopped: {why}", file=sys.stderr)
        ending.note(folder.root, "problem", why)
        code = 1
    except KeyboardInterrupt:
        ending.note(folder.root, "stopped")
        raise
    except BaseException as err:
        ending.note(folder.root, "problem", ending.unexpected(err), details=ending.trace(err))
        raise
    finally:
        finished.set()
        marker.unlink(missing_ok=True)
        request.unlink(missing_ok=True)
    if then["after"] == "apply" and keeper.kept():
        if code == 0:
            print("Starting again with the changes.", flush=True)
            return keeper.RESTART_CODE  # its keeper starts it again (run.auto_restart)
        return code
    if then["after"] == "apply":
        # Here, not in the dashboard: closing its window after Apply must not leave the bot stopped. The new
        # trainer waits for this process to end first, so the graphics card's memory is free.
        outcome: dict[str, Any] = {"at": time.time(), "restarted": code == 0}
        if code == 0:
            spawn(
                ["resume", folder.root.name, "--runs", str(folder.root.parent)],
                folder.root,
                Path.cwd(),
                env={AFTER_PID: str(os.getpid())},
            )
            print("Starting again with the changes.", flush=True)
        else:
            outcome["why"] = (
                "it stopped with a problem before it could start again (its Console tab says what); "
                "fix that and press Start"
            )
            print(f"Not starting again: {outcome['why']}.", flush=True)
        (folder.root / APPLY_RESTART).write_text(json.dumps(outcome), encoding="utf-8")
    return code


def _wait_for_previous_trainer(limit: float = 300.0) -> bool:
    """A trainer started by the one before it (after an Apply) waits until that process has ended, so its
    graphics card memory is free: starting while the old trainer still held it could run out of memory and
    leave the bot stopped. True for such a trainer."""
    from nitro.dashboard.bots import pid_alive
    from nitro.dashboard.jobs import AFTER_PID

    pid = int(os.environ.pop(AFTER_PID, "0") or 0)
    began = time.monotonic()
    while pid and pid_alive(pid) and time.monotonic() - began < limit:
        time.sleep(0.5)
    return pid > 0


def _from_dashboard() -> bool:
    """Started by the dashboard (its Start, or a trainer starting itself again after Apply): the output goes
    to its Console tab, where Ctrl+C means nothing; its Stop button stops the run."""
    from nitro.typed import in_window

    return in_window()


def _capital(words: str) -> str:
    return words[:1].upper() + words[1:]


def _doing(err: OSError, what: str) -> str:
    """`what` failed on a file: why and what to do, for the window."""
    from nitro.dashboard.safe import plain

    why = plain(err).rstrip(".")
    return f"{what}: {why[:1].lower() if not why.startswith('NitroLearn') else why[:1]}{why[1:]}."


def _start_again(folder: RunFolder, words: str) -> str:
    """How to start `folder` again: what to press on its page, or in a terminal `words` with the command."""
    from nitro.dashboard import bots
    from nitro.runs import resume_command

    if not _from_dashboard():
        return f"{words}: {resume_command(folder)}"
    try:
        return f"press {bots.summary(folder)['start_word']} on its page"
    except Exception:  # the reason it stopped must still be said
        return "start it again on its page"


def _card_full(config: NitroConfig, folder: RunFolder, copying: bool) -> str:
    """What to say when the graphics card's memory ran out."""
    fewer = (
        "" if copying else f", or lower Games played at once (now {config.env.num_arenas:,}) in its settings"
    )
    kept = "Its last save is safe" if folder.complete_checkpoints() else "Nothing was saved yet"
    return (
        f"the graphics card ran out of memory. Close games and browsers{fewer}, then "
        f"{_start_again(folder, 'start again with')}. {kept}."
    )


def _run_until_stopped(
    config: NitroConfig,
    folder: RunFolder,
    state: dict[str, Any] | None,
    steps: int | None,
    then_train: bool,
    applied: bool = False,
) -> int:
    from nitro import winprocess

    _log_to(folder.log)
    with winprocess.while_training():
        return _train_until_stopped(config, folder, state, steps, then_train, applied)


def _train_until_stopped(
    config: NitroConfig,
    folder: RunFolder,
    state: dict[str, Any] | None,
    steps: int | None,
    then_train: bool,
    applied: bool,
) -> int:
    from nitro import _core, ending, exploiters, pretrain, problems
    from nitro.exploiter_folders import ExploiterError
    from nitro.health import TrainingProblem
    from nitro.selector import SelectorError
    from nitro.specialist import PackageError
    from nitro.tracking import TrackingError
    from nitro.training import TrainingRun
    from nitro.transfer import TransferError

    def cannot_start(err: Exception) -> int:
        ending.note(folder.root, "problem", f"It could not start: {err}")
        return 1

    copy_only = state is None and config.pretrain.enabled and not then_train
    if signal.getsignal(signal.SIGINT) in (signal.SIG_IGN, signal.SIG_DFL):
        # Started where Ctrl+C is ignored (a background shell): the page's Stop comes as one and was lost.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if state is None and config.pretrain.enabled:
        # Here, so the console shows the progress; the run then finds the copy ready.
        log = logging.getLogger("nitro")

        def say(line: str) -> None:
            print(line, flush=True)
            log.info(line)  # train.log too

        try:
            pretrain.start_source(
                config, folder, say, save_so_far=lambda learned: _save_so_far(folder, learned, say)
            )
        except pretrain.PretrainError as err:
            print(f"\nCannot start: {err}.", file=sys.stderr)
            print(_before_first_save(folder), file=sys.stderr)
            return cannot_start(err)
        except KeyboardInterrupt:
            print(f"\nStopped. {_capital(_start_again(folder, 'To start again'))}")
            ending.note(folder.root, "stopped")
            return 1
    stop = threading.Event()
    # Output piped to a program Ctrl+C also stops (`| tee train.log`) must not stop training mid-iteration: a
    # failed print would, and with several cards the others then wait for it. train.log keeps it all.
    sys.stdout = _Unbroken(sys.stdout)

    dashboard = _from_dashboard()

    def on_ctrl_c(signum: int, frame: FrameType | None) -> None:
        if stop.is_set():
            raise KeyboardInterrupt
        stop.set()
        again = "" if dashboard else " Press Ctrl+C again to quit at once without saving."
        print(f"Stopping after this iteration and saving.{again}")

    signal.signal(signal.SIGINT, on_ctrl_c)
    if not copy_only:
        print(
            f"Training '{folder.root.name}'."
            + ("" if dashboard else f" Progress: {folder.report} (open it in a browser). Ctrl+C stops.")
        )
    try:
        if copy_only:
            code = _save_copy(TrainingRun(config, folder, state, applied=applied), folder)
            ending.note(folder.root, "finished")
            return code
        # The bot's training, and with [exploiters] its exploiters' phases in turn.
        exploiters.train(
            config, folder, state, stop, steps, lambda line: print(line, flush=True), applied=applied
        )
    except TrackingError as err:
        print(f"\nCannot start: {err}", file=sys.stderr)
        return cannot_start(err)
    except (
        TransferError, pretrain.PretrainError, ExploiterError, SelectorError, PackageError
    ) as err:  # fmt: skip
        print(f"\nCannot start: {err}", file=sys.stderr)
        if not folder.complete_checkpoints():
            lost = isinstance(err, TransferError) and str(err).startswith("start_from.run:")
            print(_before_first_save(folder, lost), file=sys.stderr)
        return cannot_start(err)
    except (TrainingProblem, _core.EnvError) as err:  # EnvError: the games stopped
        logging.getLogger("nitro").info("Training stopped: %s", err)  # train.log too
        why = str(err)
        arena = isinstance(err, _core.EnvError) and ("collision mesh" in why or ".cmf" in why)
        if dashboard and arena:
            why = (
                "the arena files (the stadium your bot trains in) are missing or damaged. Press Get the "
                "arena files (Check this PC has that button too), then start it again."
            )
        told = (
            problems.from_words(f"Training stopped: {why}").text if dashboard else f"Training stopped: {why}"
        )
        print(f"\n{told}", file=sys.stderr)
        ending.note(folder.root, "problem", why)
        if folder.complete_checkpoints():
            again = _start_again(folder, "To continue from the last save")
            print(f"To go on from its last save, {again}." if dashboard else again, file=sys.stderr)
        elif not (dashboard and arena):  # e.g. at the first start: nothing saved yet
            print(_before_first_save(folder), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\nStopped without saving. {_capital(_start_again(folder, 'To continue from the last save'))}")
        ending.note(folder.root, "stopped", "It was stopped at once, without saving.")
        return 1
    except OSError as err:  # a save, the metrics or the report could not be written: a full disk, mostly
        why = _write_failed(err, folder)
        print(f"\n{why}", file=sys.stderr)
        ending.note(folder.root, "problem", why)
        return 1
    print(f"Saved. {_capital(_start_again(folder, 'To continue'))}")
    ending.note(folder.root, "stopped" if stop.is_set() else "finished")
    return 0


def _write_failed(err: OSError, folder: RunFolder) -> str:
    """What to say when training stops because a file could not be written, with where the last good save
    is (a save cut short is removed, so the newest finished one is good)."""
    import errno

    log = logging.getLogger("nitro")
    log.info("Training stopped: %s", err, exc_info=True)  # train.log, when there is room for it
    saves = folder.complete_checkpoints()
    if err.errno == errno.ENOSPC:
        what = "Training stopped: the disk is full" + (
            "." if _from_dashboard() else f" (the disk that holds {folder.root})."
        )
        fix = "free some space on that disk"
    else:
        file = Path(str(err.filename)).name if _from_dashboard() else err.filename
        where = f" ({file})" if err.filename else ""
        what = f"Training stopped: a file could not be written{where}: {err.strerror or err}."
        fix = "fix that"
        if _from_dashboard():
            what = f"Training stopped: NitroLearn could not write into this bot's folder{where}."
    if _from_dashboard():
        fix = (
            "Free some space on the disk your bots are on"
            if err.errno == errno.ENOSPC
            else "Close programs that may use it (an antivirus, a backup, OneDrive)"
        )
        last = f"Its last good save is at {int(saves[-1].name):,} steps" if saves else "Nothing was saved yet"
        return f"{what} {fix}, then {_start_again(folder, '')}. {last}."
    last = (
        f"The last good save is at {int(saves[-1].name):,} agent steps ({saves[-1]})"
        if saves
        else "Nothing was saved yet"
    )
    return f"{what}\n{last}; {fix}, then {_start_again(folder, 'start again with')}"


def _before_first_save(folder: RunFolder, source: bool = False) -> str:
    """What to do when a run stops before its first save: fix the settings, then start it again. `source`:
    what it starts from cannot be used at all, and one given with --from (kept in run.json) wins over the
    file."""
    if _from_dashboard():
        return f"Nothing was saved yet. Fix it in its Settings tab, then {_start_again(folder, '')}."
    original = folder.started_with()
    if source and "start_from" in json.loads(folder.info.read_text(encoding="utf-8")):
        return (
            f"No save yet. This bot remembers the --from it was made with, whatever the settings say: delete "
            f"the folder {folder.root} and run {COMMAND} train again with the right --from."
        )
    where = (
        f"in the settings file it was started from ({original}) or in the run's own copy ({folder.settings})"
        if original is not None
        else f"in the run's settings ({folder.settings})"
    )
    again = (
        " It has no save yet, so it reads the file it was started from again if that changed."
        if original is not None
        else ""
    )
    return f"No save yet. Fix it {where}, then {_start_again(folder, 'start it again with')}.{again}"


def _save_copy(training: TrainingRun, folder: RunFolder) -> int:
    """The copy of the replays kept as the run's first save, at 0 agent steps, without training: it can
    be watched, exported and have rewards tried on it (nitro reward-check) before the next start trains it."""
    from nitro.runs import resume_command

    try:
        training.checkpoint(continue_after=False)
        training.write_report()
    finally:
        training.metrics.close()
    name = folder.root.name
    if _from_dashboard():
        print(
            "The copy of the replays is ready and saved. Training has not started. Try its rewards on it "
            "first (Rewards tab, Try these rewards), or press Start training."
        )
        return 0
    print(
        f"The copy of the replays is ready and saved as '{name}''s first save (0 agent steps). Training has "
        f"not started. Try rewards on it first with: {COMMAND} reward-check {name} (the dashboard: Rewards, "
        f"Try these rewards). Start training with: {resume_command(folder)} (the dashboard: Start training)."
    )
    return 0


def _save_so_far(folder: RunFolder, learned: int, say: Callable[[str], None]) -> None:
    """The copy of replays so far saved as the bot's save, by `nitro copy-save` in a process of its own, so
    the copy's memory and random numbers stay as they were; the copy goes on either way."""
    began = time.perf_counter()
    # No console window of its own on Windows (a copy started by the dashboard has none to share).
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # type: ignore[attr-defined, unused-ignore]
    try:
        done = subprocess.run(
            [sys.executable, "-m", "nitro", "copy-save", folder.root.name, "--runs", str(folder.root.parent)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3600,
            check=False,
            creationflags=flags,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        say(f"  the copy so far was not saved ({type(err).__name__}); the copy goes on")
        return
    if done.returncode != 0:
        lines = [line for line in (done.stderr or done.stdout).splitlines() if line.strip()]
        why = lines[-1][:300] if lines else "no reason given"
        say(f"  the copy so far was not saved ({why}); the copy goes on")
        return
    took = time.perf_counter() - began
    say(
        f"  saved the copy so far ({learned:,} replays) as the bot's save in {took:.0f} s: it can be watched,"
        " made into an RLBot bot and have rewards tried on it now"
    )


def _copy_save(args: argparse.Namespace) -> int:
    """Saves a bot's unfinished copy of replays as its save; the copy runs this itself."""
    from nitro import pretrain
    from nitro.runs import RunFolder
    from nitro.training import TrainingRun

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    if folder.complete_checkpoints() and folder.copy_so_far() is None:
        print(f"'{args.name}' has a save of its own already: nothing to do.", file=sys.stderr)
        return 1
    try:
        config = folder.load_settings()
        source, learned = pretrain.copy_so_far(config, folder)
        training = TrainingRun(config, folder, None, start=source)
    except (ConfigError, pretrain.PretrainError) as err:
        print(f"Cannot save the copy so far: {err}", file=sys.stderr)
        return 1
    try:
        training.written = config
        training.copy_so_far = learned
        training.checkpoint(continue_after=False)
        training.write_report()
    finally:
        training.metrics.close()
    print(
        f"Saved the copy so far ({learned['learned']:,} of {learned['limit']:,} replays) as the bot's save."
    )
    return 0


def _score_replay(args: argparse.Namespace) -> int:
    from nitro import replay_score, viewer
    from nitro.runs import RunFolder
    from nitro.viewer import recording as recordings

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:
        from nitro import reward_check

        config = folder.load_settings(text=reward_check.trial_settings(folder, args.rewards))
        data = replay_score.score(config, args.game, args.seconds, args.fps)
    except (replay_score.ScoreError, reward_check.CheckError, ConfigError, OSError) as err:
        print(err, file=sys.stderr)
        return 1
    data["title"] = f"{args.game.name} scored with {args.name}'s rewards"
    data["subtitle"] = (
        f"A recorded game's players, not the bot; the chart is what {args.name}'s rewards would have paid "
        "them."
    )
    shared = folder.root.parent / ".viewer"
    arena = viewer.keep_arena_script(shared, config.paths.collision_meshes)
    out = folder.root / "replay_score.html"
    _replace_text(out, viewer.page(data, arena_src=f"../{shared.name}/{arena.name}" if arena else None))
    recordings.save(folder.root / f"replay_score{recordings.SUFFIX}", data)
    totals = replay_score.totals(data)
    print(f"What {args.name}'s rewards paid each player over the game (Blue first):")
    for label, paid in totals.items():
        print(f"  {label:<28}" + "".join(f"{v:>10.1f}" for v in paid))
    print(f"Wrote {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def _reward_play(args: argparse.Namespace) -> int:
    from nitro import recordings, replay_score, reward_check, reward_plays
    from nitro.runs import RunFolder
    from nitro.watch import WatchError

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    (folder.root / recordings.PLAY_FOUND).unlink(missing_ok=True)
    try:
        out = reward_plays.show(folder, args.rewards, args.label, args.own)
    except (replay_score.ScoreError, reward_check.CheckError, WatchError, ConfigError, OSError) as err:
        print(err, file=sys.stderr)
        return 1
    if not out["found"]:
        print("It paid nothing in the games looked through.")
        return 0
    for moment in out["focus"]["moments"]:
        print(f"  at {moment['t']:.1f} s, car {moment['car'] + 1}: {moment['pay']:g}")
    for line in (*out["focus"]["signs"], *out["focus"]["words"]):
        print(f"  {line}")
    return 0


def _practice(args: argparse.Namespace) -> int:
    from nitro import practice
    from nitro.runs import RunFolder
    from nitro.viewer import recording as recordings

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:
        if args.file is not None:
            file = args.file
            # The match viewer saves the file as a download and shows its bare name in the command.
            downloaded = Path.home() / "Downloads" / file.name
            if not file.exists() and file.parent == Path() and downloaded.is_file():
                file = downloaded
            moments = practice.read_moments(file.read_text(encoding="utf-8-sig"))
        elif args.at is not None:
            source = args.recording or folder.root / f"watch{recordings.SUFFIX}"
            if not source.is_file():
                print(
                    f"No recording at {source}: record one with  {COMMAND} watch {args.name} --moments",
                    file=sys.stderr,
                )
                return 1
            moment = practice.from_recording(recordings.load(source), args.at, args.car)
            moments = [(args.group, moment)]
        elif args.weight is not None:
            moments = []
        else:
            print("Give a moments file, or --at SECONDS (from a recording), or --weight.", file=sys.stderr)
            return 1
        csv_file = practice.add(folder, moments, args.weight)
    except (practice.PracticeError, ValueError, OSError) as err:
        print(f"Nothing was added: {err}", file=sys.stderr)
        return 1
    except ConfigError as err:
        print(f"Nothing was added: the settings would not load afterwards.\n{err}", file=sys.stderr)
        return 1
    total = practice.count(folder)
    print(
        f"'{args.name}' has {total} practice start{'s' if total != 1 else ''} in {csv_file}"
        f"{f' ({len(moments)} added)' if moments else ''}. They are used from the run's next start "
        f"({COMMAND} resume {args.name})."
    )
    return 0


def _reward_check(args: argparse.Namespace) -> int:
    from nitro import reward_check
    from nitro.runs import RunFolder

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:
        text = reward_check.trial_settings(folder, args.rewards)
        result = reward_check.check(folder, text, args.steps, out=args.out)
    except (reward_check.CheckError, OSError) as err:
        print(f"Cannot check the rewards: {err}.", file=sys.stderr)
        return 1
    except ConfigError as err:
        print(err, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped: nothing kept.")
        return 1
    print("\n".join(reward_check.table(result)))
    return 0


def _wandb(args: argparse.Namespace) -> int:
    """Sends what a run has not sent to W&B yet: its copy of replays and its training."""
    import csv
    import dataclasses

    from nitro import pretrain, tracking
    from nitro.runs import RunFolder, all_settings
    from nitro.training import setter_labels

    folder = RunFolder(args.runs / args.name)
    if not folder.root.is_dir():
        print(f"No run named '{args.name}' in {args.runs}.", file=sys.stderr)
        return 1
    if not tracking.logged_in():
        print("W&B has no login on this PC yet: run `.venv\\Scripts\\wandb login` once, then this again.")
        return 1
    config = folder.load_settings()
    if not config.wandb.enabled:
        print("W&B is off in this run's settings: sending anyway (turned on, it sends while training).")
    settings = dataclasses.replace(config.wandb, enabled=True, mode="online")  # asked to send: online
    everything = all_settings(config, folder.root)
    if waiting := tracking.offline_runs(folder.root):  # sessions W&B kept offline: uploaded first, in order
        print(f"Uploading {len(waiting)} part(s) W&B kept on this PC while offline ...", flush=True)
        try:
            synced = subprocess.run(
                [sys.executable, "-m", "wandb", "sync", *map(str, waiting)], check=False, timeout=600
            ).returncode
        except subprocess.TimeoutExpired:  # no connection: W&B waits for ever
            synced = 1
        if synced != 0:
            print("The upload did not work (no internet?); they stay on this PC for the next try.")
    rounds, passes = pretrain.copy_for_charts(folder.root)
    rows: list[dict[str, str]] = []
    if folder.metrics.is_file():
        with folder.metrics.open(encoding="utf-8") as metrics:
            rows = list(csv.DictReader(metrics))
    try:
        labels = setter_labels(config)
        mode, sent_rounds, sent_passes, sent_rows = tracking.send_all(
            settings, folder.root, everything, labels, rounds, passes, rows
        )
    except tracking.TrackingError as err:
        print(f"Cannot send: {err}", file=sys.stderr)
        return 1
    print(
        f"'{args.name}' to W&B (project '{settings.project}'): {sent_rounds} rounds of its copy of replays, "
        f"{sent_passes} passes and {sent_rows:,} training iterations sent (the rest were there already)"
        + (". Kept on this PC (offline): run this again when online." if mode == "offline" else ".")
    )
    return 0


def _watch(args: argparse.Namespace) -> int:
    from nitro.runs import RunFolder

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    state = folder.load_checkpoint(args.at) if args.at is not None else folder.load_latest()
    if state is None and args.at is not None:
        saves = ", ".join(f"{int(p.name):,}" for p in folder.complete_checkpoints()) or "none"
        print(f"'{args.name}' has no save at {args.at:,} agent steps. Saves: {saves}.", file=sys.stderr)
        return 1
    if state is None:
        print(
            f"'{args.name}' has no save yet. Start training; its first save comes after a while (15 minutes "
            "unless its settings say otherwise)."
            if _from_dashboard()
            else f"'{args.name}' has no save yet; the first comes after run.checkpoint_minutes (or "
            "run.checkpoint_steps).",
            file=sys.stderr,
        )
        return 1
    from nitro.runs import actions_problem

    if problem := actions_problem(state["learner"]["model"], f"'{args.name}'"):
        print(f"{problem}.", file=sys.stderr)
        return 1
    follow = args.follow and args.at is None
    if args.vs_bot is not None and (args.live or args.feed or follow):
        print("--vs-bot records one game; it does not go with --live or --follow.", file=sys.stderr)
        return 1
    if args.vs_bot is not None and args.against is not None:
        print("Pick one for Orange: another bot (--against) or an RLBot bot (--vs-bot).", file=sys.stderr)
        return 1
    if (args.rewards or args.moments) and (args.live or args.feed):
        print("--rewards and --moments are for a recorded game; they do not go with --live.", file=sys.stderr)
        return 1
    from nitro.eval import EvalError
    from nitro.outside import OutsideBotError
    from nitro.watch import WatchError

    try:
        if args.feed:
            return _watch_feed(folder, state, args, follow)
        if args.live:
            return _watch_live(folder, state, args, follow)
        out = _write_watch(folder, state, args, follow)
    except (WatchError, EvalError) as err:
        print(str(err) if args.against else f"'{args.name}' cannot be watched: {err}", file=sys.stderr)
        return 1
    except OutsideBotError as err:
        print(err, file=sys.stderr)
        return 1
    print(f"Wrote {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    if not follow:
        return 0
    print("Watching for new saves: the page shows the newest one from its next game on. Ctrl+C stops.")
    shown = int(state["agent_steps"])
    try:
        while True:
            time.sleep(_FOLLOW_SECONDS)
            complete = folder.complete_checkpoints()
            if complete and int(complete[-1].name) > shown:
                newest = folder.load_latest()
                if newest is not None:
                    _write_watch(folder, newest, args, follow)
                    shown = int(newest["agent_steps"])
                    print(f"Updated to the save at {shown:,} agent steps.")
    except KeyboardInterrupt:
        return 0


def _step_back() -> None:
    """This process runs behind everything else on the PC: a bot may be training."""
    try:
        if sys.platform == "win32":
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)  # below normal
        else:
            os.nice(10)
    except OSError:
        pass  # then it runs as any other


def _best_plays(args: argparse.Namespace) -> int:
    from nitro import best_plays
    from nitro.ladder import steps_words
    from nitro.runs import RunFolder, actions_problem
    from nitro.watch import WatchError

    folder = RunFolder(args.runs / args.name)
    state = folder.load_latest() if folder.info.is_file() else None
    if state is None:
        there = folder.info.is_file()
        print(f"'{args.name}' has no save yet." if there else _no_run(args.name, args.runs), file=sys.stderr)
        return 1
    if problem := actions_problem(state["learner"]["model"], f"'{args.name}'"):
        print(f"{problem}.", file=sys.stderr)
        return 1
    steps, seen = int(state["agent_steps"]), best_plays.read_seen(folder.root)

    def told(share: float) -> None:
        print(f"Looked through {share:.0%}", flush=True)

    _step_back()
    config = folder.load_settings(state)
    try:
        found = best_plays.search(
            config,
            state,
            args.minutes,
            args.seed,
            title=f"{args.name} at {steps:,} agent steps",
            seen=seen,
            before=best_plays.earlier(folder.root, config),
            told=told,
        )
    except WatchError as err:
        print(f"'{args.name}' cannot be watched: {err}", file=sys.stderr)
        return 1
    best_plays.keep(folder.root, found, steps, seen)
    if not found.plays:
        print(
            f"No goal, save or special move in {found.minutes:g} minutes of play "
            f"at {steps_words(steps)} steps."
        )
        return 0
    print(f"Looked through {found.minutes:g} minutes of play. The best plays of the last day:")
    for number, play in enumerate(found.plays, 1):
        print(f"  {number}. {play.words()}{'  (first time seen)' if play.new else ''}")
    return 0


def _live_game(
    folder: RunFolder, state: dict[str, Any], config: NitroConfig, args: argparse.Namespace, follow: bool
) -> tuple[Live, Callable[[], tuple[NitroConfig, dict[str, Any], str] | None] | None]:
    """The live game of a run's save, played with `config`, and with `follow` where it finds a newer save
    to carry on with."""
    from nitro.watch import Live

    shown = int(state["agent_steps"])
    rival = _watch_rival(args)

    def title(steps: int) -> str:
        return f"{folder.root.name} at {steps:,} agent steps"

    def newer() -> tuple[NitroConfig, dict[str, Any], str] | None:
        nonlocal shown
        complete = folder.complete_checkpoints()
        if not complete or int(complete[-1].name) <= shown:
            return None
        newest = folder.load_latest()
        if newest is None:
            return None
        shown = int(newest["agent_steps"])
        return _watch_settings(folder, newest, args), newest, title(shown)

    size = config.env.team_size
    names = _watch_names(folder, shown, rival)
    subtitle = (
        f"{size}v{size}, played live on this computer (seed {args.seed}); {_watch_drives(names)}. "
        + _watch_starts(args)
        + (" Each new save takes over from its next game." if follow else "")
    )
    short = _watch_short(config, names[1] if names else "")
    live = Live(
        config, state, title(shown), subtitle, args.seed, args.fps, short, rival, args.kickoffs, names,
        folder.root.name,
    )  # fmt: skip
    return live, newer if follow else None


def _watch_live(folder: RunFolder, state: dict[str, Any], args: argparse.Namespace, follow: bool) -> int:
    """The live game in its own window, played on a thread of this process until the window is closed."""
    from nitro import viewer
    from nitro.viewer import feed, window

    if not window.available():
        print(
            "The live view opens its own window and needs pywebview for it. Install it with:  "
            ".venv\\Scripts\\python -m pip install pywebview",
            file=sys.stderr,
        )
        return 1
    config = _watch_settings(folder, state, args)
    live, newer = _live_game(folder, state, config, args, follow)
    chunks = feed.Chunks()
    chunks.add(live.header)
    header = chunks.header or {}
    # The window takes a page of this size only from a file. The page stays on this computer and goes when
    # the window closes, so the arena's meshes are inside it.
    page = folder.root / viewer.LIVE_PAGE
    _replace_text(page, viewer.page(header, arena=viewer.arena_blob(config.paths.collision_meshes)))
    stop = threading.Event()

    def play() -> None:
        try:
            live.play(chunks.add, stop, newer, _FOLLOW_SECONDS)
        finally:
            chunks.close()

    player = threading.Thread(target=play, name="nitro-live-game", daemon=True)
    player.start()
    print("Playing live in its own window (nothing is served on any port). Close the window to stop.")
    try:
        window.show(page, str(header.get("title", folder.root.name)), chunks, stop.set)
    except KeyboardInterrupt:
        pass
    except window.NoWindow as err:
        print(f"The live view could not open its window: {err}", file=sys.stderr)
        print(_window_hint(), file=sys.stderr)
        return 1
    finally:
        stop.set()
        player.join(timeout=30)
        _remove(page)
    print("Stopped the live view.")
    return 0


def _watch_feed(folder: RunFolder, state: dict[str, Any], args: argparse.Namespace, follow: bool) -> int:
    """The live game as the feed's lines on standard output, until the input closes or the command is
    ended. Standard output carries the lines and nothing else."""
    lines = sys.stdout
    sys.stdout = sys.stderr  # whatever else prints goes beside the feed, not into it
    stop = threading.Event()

    def write(line: str) -> None:
        try:
            lines.write(line + "\n")
            lines.flush()
        except (OSError, ValueError):
            stop.set()  # the reader is gone

    def until_input_closes() -> None:
        try:
            # Read below Python's own buffer, which a waiting thread would hold locked at exit.
            descriptor = sys.stdin.fileno()
            while os.read(descriptor, 4096):
                pass
        except (AttributeError, OSError, ValueError):
            pass
        stop.set()

    try:
        live, newer = _live_game(folder, state, _watch_settings(folder, state, args), args, follow)
        threading.Thread(target=until_input_closes, name="nitro-feed-input", daemon=True).start()
        write(live.header)
        live.play(write, stop, newer, _FOLLOW_SECONDS)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout = lines
    return 0


def _watch_rival(args: argparse.Namespace) -> Any:
    """The save that drives Orange (`--against NAME` or `NAME@STEPS`), or None."""
    from nitro.eval import load_side
    from nitro.runs import RunFolder

    if getattr(args, "against", None) is None:
        return None
    name, _, at = args.against.partition("@")
    return load_side(RunFolder(args.runs / name), int(at.replace("_", "")) if at else None)


def _watch_names(folder: RunFolder, steps: int, rival: Any) -> list[str] | None:
    """What the scoreboard calls the two sides; two saves of one bot are told apart by their steps."""
    from nitro.ladder import steps_words

    if rival is None:
        return None
    if rival.name != folder.root.name:
        return [folder.root.name, rival.name]
    return [f"{folder.root.name} {steps_words(steps)}", f"{rival.name} {steps_words(rival.agent_steps)}"]


def _watch_drives(names: list[str] | None) -> str:
    if names:
        return f"{names[0]} drives Blue and {names[1]} Orange, choosing as they do in training"
    return "the saved bot drives every car, choosing as it does in training"


def _watch_starts(args: argparse.Namespace) -> str:
    from nitro.watch import IDLE

    if getattr(args, "kickoffs", False):
        return f"Every point starts from a kick-off; {IDLE:g} seconds without a touch start the next."
    return "The games start and end as in its training."


def _watch_short(config: NitroConfig, against: str) -> str:
    size = config.env.team_size
    if not config.env.opponents:
        return f"{size} car{'s' * (size > 1)}, no opponent"
    return f"{size}v{size}, against {against or 'itself'}"


def _watch_settings(folder: RunFolder, state: dict[str, Any], args: argparse.Namespace) -> NitroConfig:
    """The run's settings for a game to watch, at `--team-size` when the bot can play that size."""
    from nitro.dashboard.bots import watch_sizes
    from nitro.model import play_settings

    config = folder.load_settings(state)
    size = getattr(args, "team_size", None)
    if size is None or size == config.env.team_size:
        return config
    if size not in watch_sizes(config):
        raise ConfigError(
            folder.settings,
            [
                ConfigIssue(
                    "env.team_size",
                    f"this bot reads {config.env.team_size}v{config.env.team_size} games only, so it cannot "
                    f"play {size}v{size} (a padded observation, env.obs_team_size, lets a bot play smaller "
                    "games; an attention network, model.encoder, every size)",
                )
            ],
        )
    return play_settings(config, size)


def _write_watch(folder: RunFolder, state: dict[str, Any], args: argparse.Namespace, follow: bool) -> Path:
    """Records a game and writes its page (`watch.html`) and the recording itself (`watch.nlrec`) into the
    run folder. The arena's meshes stay out of the page, which may be passed on: they go into one script
    file for all the runs' pages, and a page without that file draws a generated arena."""
    from nitro import viewer
    from nitro.outside import read_bot
    from nitro.viewer import recording as recordings
    from nitro.watch import page, record

    config = _watch_settings(folder, state, args)
    bot = getattr(args, "vs_bot", None)
    rival = _watch_rival(args)
    recording = record(
        config,
        state,
        args.seconds,
        args.seed,
        args.fps,
        rewards=getattr(args, "rewards", False),
        moments=getattr(args, "moments", False),
        rival=rival,
        kickoffs=getattr(args, "kickoffs", False),
        bot=bot,
        name=folder.root.name,
    )
    names = _watch_names(folder, int(state["agent_steps"]), rival)
    title = f"{folder.root.name} at {state['agent_steps']:,} agent steps"
    size = config.env.team_size
    outside = read_bot(bot).name if bot is not None else ""
    drives = (
        f"the saved bot drives Blue and {outside} (an outside RLBot bot) Orange; Orange's "
        "numbers are what the saved bot would have chosen there, not the outside bot's"
        if bot is not None
        else _watch_drives(names)
    )
    if bot is not None:
        names = [folder.root.name, outside]
    subtitle = f"{size}v{size}, {args.seconds:g} seconds of play (seed {args.seed}); {drives}. "
    subtitle += _watch_starts(args) + (
        " The page loads the newest save at the end of each game." if follow else ""
    )
    short = _watch_short(config, names[1] if names else "")
    shared = folder.root.parent / ".viewer"
    arena = viewer.keep_arena_script(shared, config.paths.collision_meshes)
    arena_src = f"../{shared.name}/{arena.name}" if arena is not None else None
    out = folder.root / "watch.html"
    _replace_text(
        out,
        page(
            recording,
            title,
            subtitle,
            follow=follow,
            arena_src=arena_src,
            run=folder.root.name,
            short=short,
            names=names,
        ),
    )
    recordings.save(folder.root / f"watch{recordings.SUFFIX}", recording.data(title, subtitle, short, names))
    return out


def _remove(file: Path, seconds: float = 10.0) -> None:
    """Removes `file`, trying again for up to `seconds` while something still holds it open (on Windows the
    closed window's web engine can keep the page open a moment longer); a file that stays held is left."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            file.unlink(missing_ok=True)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                print(f"Could not remove {file}: it is still in use.", file=sys.stderr)
                return
            time.sleep(0.2)


def _replace_text(file: Path, text: str) -> None:
    """Writes `file` whole: a page that is open never reads half of a new one."""
    partial = file.with_name(file.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, file)


def _eval(args: argparse.Namespace) -> int:
    from nitro.eval import EvalError, load_side, pick_line, play, randomness_line
    from nitro.evaluate import SAMPLED
    from nitro.runs import RunFolder

    if args.as_bot and (args.blue_temperature is not None or args.orange_temperature is not None):
        print(
            "--as-bot sets both sides to their likeliest action: leave out the temperatures.", file=sys.stderr
        )
        return 1
    blue_t = 1.0 if args.blue_temperature is None else args.blue_temperature
    orange_t = 1.0 if args.orange_temperature is None else args.orange_temperature
    pick = (0.0, 0.0) if args.as_bot else (blue_t, orange_t)
    entropy: list[float] = []
    if args.both_ways and (
        args.as_bot or args.blue_temperature is not None or args.orange_temperature is not None
    ):
        print(
            "--both-ways plays both sides sampled as in training; leave out --as-bot and the temperatures.",
            file=sys.stderr,
        )
        return 1
    if args.log and not args.both_ways:
        print("--log records both-ways matches only: add --both-ways.", file=sys.stderr)
        return 1
    try:
        blue = load_side(RunFolder(args.runs / args.name), args.at)
        if args.vs is not None:
            orange = load_side(RunFolder(args.runs / args.vs), args.vs_at)
        elif args.vs_at is not None:
            orange = load_side(RunFolder(args.runs / args.name), args.vs_at)
        else:
            orange = load_side(RunFolder(args.runs / args.name), None, oldest=True)
            if orange.agent_steps == blue.agent_steps:
                print(
                    f"'{args.name}' has only one save, so there is nothing older to play against. Train "
                    "more, "
                    + (
                        "or pick another bot."
                        if _from_dashboard()
                        else "or name an opponent with --vs or --vs-at."
                    ),
                    file=sys.stderr,
                )
                return 1
        if args.both_ways:
            return _eval_both_ways(args, blue, orange)
        began = time.monotonic()
        print(f"Playing {args.games} points: {blue.label} (Blue) vs {orange.label} (Orange)...")
        print(pick_line(pick))
        result = play(
            blue,
            orange,
            args.games,
            args.seed,
            args.team_size,
            args.max_seconds,
            pick=pick,
            entropy=entropy,
            progress=_still_playing(),
        )
    except EvalError as err:
        print(err, file=sys.stderr)
        return 1
    print("\n".join(result.lines(blue.label, orange.label)))
    print(randomness_line(entropy))
    if pick == SAMPLED:
        goals = result.blue_goals, result.orange_goals
        _note_match(args.runs / args.name, blue, orange, goals, result.points, time.monotonic() - began)
    return 0


def _note_match(
    root: Path, blue: Side, orange: Side, goals: tuple[int, int], points: int, seconds: float
) -> None:
    """Writes a match's result into the bot's folder (`nitro.measured`). Its own rules may differ from
    `nitro measure`'s, so it stays out of the strength chart."""
    from nitro import measured
    from nitro.ladder import steps_words

    own = orange.name == blue.name
    words = f"{'its' if own else orange.name + chr(39) + 's'} save at {steps_words(orange.agent_steps)} steps"
    steps = orange.agent_steps if own else None
    line = measured.match(
        blue.agent_steps, *goals, points, words, against_steps=steps, seconds=round(seconds, 1)
    )
    try:
        measured.append(root, line)
    except OSError as err:  # the answer is on the screen all the same
        print(f"The result could not be kept: {err}", file=sys.stderr)


def _measure(args: argparse.Namespace) -> int:
    from nitro.eval import EvalError
    from nitro.measuring import measure
    from nitro.runs import RunFolder

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:
        measure(folder, args.points, args.situations, told=lambda text: print(text, flush=True))
    except EvalError as err:
        print(err, file=sys.stderr)
        return 1
    return 0


def _still_playing(every: float = 30.0) -> Callable[[int, int], None]:
    """A line now and then while points are played, which takes minutes on a slow PC."""
    said = [time.monotonic()]

    def tell(over: int, points: int) -> None:
        if time.monotonic() - said[0] >= every:
            said[0] = time.monotonic()
            print(f"Still playing: {over} of {points} points are over.", flush=True)

    return tell


def _eval_both_ways(args: argparse.Namespace, a: Side, b: Side) -> int:
    """`nitro eval --both-ways`: `a` as Blue, then as Orange, from the same starts; with --log, a row
    in runs/<name>/evals.csv."""
    from nitro.eval import EVAL_COLUMNS, append_row, eval_row, play_both_ways

    print(
        f"Playing {args.games} points each way: {a.label} as Blue, then as Orange, against {b.label}, "
        "from the same starts..."
    )
    began = time.monotonic()
    result = play_both_ways(a, b, args.games, args.seed, args.team_size, args.max_seconds, _still_playing())
    print("\n".join(result.lines(a.label, b.label)))
    goals, points = (result.goals_for, result.goals_against), result.as_blue.points + result.as_orange.points
    _note_match(args.runs / args.name, a, b, goals, points, time.monotonic() - began)
    if args.log:
        path = args.runs / args.name / "evals.csv"
        try:
            append_row(path, EVAL_COLUMNS, eval_row(a, b, result, args.seed))
        except OSError as err:  # the match is played: its result stands
            why = "" if _from_dashboard() else f": {err.strerror or err}"
            print(f"The result could not be added to its list, {path.name}{why}.", file=sys.stderr)
            return 0 if _from_dashboard() else 1  # a script must hear that the row is missing
        else:
            print(f"Added to {path}.")
    return 0


def _skills(args: argparse.Namespace) -> int:
    from nitro.eval import EvalError, load_side
    from nitro.evaluate import check_pick, pick_rule
    from nitro.runs import RunFolder
    from nitro.selector import not_yet
    from nitro.skills import DEFAULT_TASKS, run_battery, save_results, skills_file
    from nitro.weakness import REPORT, describe

    folder = RunFolder(args.runs / args.name)
    try:
        check_pick((args.temperature, 1.0))
    except ValueError:
        print(
            f"--temperature must be 0 (likeliest) or a positive number (got {args.temperature:g}).",
            file=sys.stderr,
        )
        return 1
    try:
        side = load_side(folder, args.at)
    except EvalError as err:
        print(err, file=sys.stderr)
        return 1
    if why := not_yet(side.config, "scored on skills"):
        print(f"'{args.name}' cannot be scored on skills: {why}.", file=sys.stderr)
        return 1
    tasks = tuple(args.tasks) if args.tasks else DEFAULT_TASKS
    print(f"Scoring {side.label} on {len(tasks)} skills, {args.games} situations each...")
    if args.temperature != 1:
        print(f"Picking actions: {pick_rule(args.temperature)}.")
    skipped: list[str] = []
    results = run_battery(
        side,
        tasks,
        args.games,
        args.seed,
        args.temperature,
        skipped,
        told=lambda result: print(result.line(), flush=True),
    )
    for line in skipped:
        print(line)
    save_results(folder.root, side.agent_steps, results, args.seed, args.games, args.temperature)
    if args.weak:
        print("Where it does worst (groups by how the situation started, worst first):")
        for result in results:
            if result.weak is not None:
                for line in describe(result.weak):
                    print("  " + line)
    saved = folder.root / skills_file(args.temperature)
    also = f" and {folder.root / REPORT}" if args.temperature == 1 else ""
    print(
        f"Saved to {saved}{also}. The bar is what a fresh bot trained on that one skill alone reaches "
        "(for the kickoff, the 50/50 and the side wall: what a scripted player reaches in the same "
        "situations); it says whether the skill is there, not how good the bot is."
    )
    return 0


def _gauntlet(args: argparse.Namespace) -> int:
    from nitro.eval import EvalError, load_side
    from nitro.gauntlet import DEFAULT_OPPONENTS, append_report, run_gauntlet
    from nitro.gauntlet_card import REPORT, verdict
    from nitro.runs import RunFolder
    from nitro.selector import not_yet

    folder = RunFolder(args.runs / args.name)
    try:
        side = load_side(folder, args.at)
    except EvalError as err:
        print(err, file=sys.stderr)
        return 1
    if why := not_yet(side.config, "played in the gauntlet"):
        print(f"'{args.name}' cannot play the gauntlet: {why}.", file=sys.stderr)
        return 1
    opponents = tuple(args.opponents) if args.opponents else DEFAULT_OPPONENTS
    print(f"{side.label} against {', '.join(opponents)}, {args.games} points each...")
    try:
        lines = run_gauntlet(side, opponents, args.games, args.seed)
    except EvalError as err:
        print(err, file=sys.stderr)
        return 1
    append_report(folder.root / REPORT, side.agent_steps, lines, args.seed, args.games)
    for line in lines:
        print("  " + verdict(line.entry()))
    print(
        f"Saved to {folder.root / REPORT}. The share is of the goals scored, with a 95% interval; points "
        "start at kickoff. For your own reading: the scripted players are a fixed yardstick, not proof that "
        "one setting beats another."
    )
    return 0


def _strength(args: argparse.Namespace) -> int:
    from nitro.runs import RunFolder
    from nitro.strength import FILE, lines, read

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    print("\n".join(lines(read(folder.root / FILE))))
    return 0


def _ladder(args: argparse.Namespace) -> int:
    from nitro import ladder as ld

    path = args.runs / ld.FILE
    try:
        if args.action == "show":
            print("\n".join(ld.lines(ld.read(path))))
            return 0
        with ld.claimed(args.runs, args.team_size) as note:
            lad = ld.read(path)
            if args.action == "add":
                if args.scripted:
                    entry = ld.scripted_entry(args.scripted, args.name)
                elif args.target:
                    run, _, at = args.target.partition("@")
                    entry = ld.save_entry(args.runs, run, ld.steps_in(args.runs, run, at), args.name)
                else:
                    print("Say what to add: a bot (name or name@steps) or --scripted.", file=sys.stderr)
                    return 1
                lad.add(entry)
                ld.write(path, lad)
                print(f"Added {entry.name} ({entry.describe()}). Play matches with `{COMMAND} ladder play`.")
            elif args.action == "remove":
                lad.remove(args.target or "")
                ld.write(path, lad)
                print(f"Removed {args.target} and its matches.")
            else:
                _play_ladder(args, lad, note)
    except (ld.LadderError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


def _play_ladder(args: argparse.Namespace, lad: Ladder, note: Callable[[int, int, str, str], None]) -> None:
    """`nitro ladder play`: every bot against every other (`--everyone`), or the pairs that teach the most."""
    from nitro import ladder as ld
    from nitro.dashboard.bots import bot_folders

    def told(line: str) -> None:
        print("  " + line, flush=True)
        ld.follow(args.runs / ld.FILE, lad)
        ld.write(args.runs / ld.FILE, lad)  # every match kept as soon as it is played

    runs = args.add or []
    # A save that could not be read may be back; two that see another game always will.
    lad.apart = {who: why for who, why in lad.apart.items() if len(who) == 2}
    if args.everyone:
        runs = [f.root.name for f in bot_folders(args.runs) if f.root.name not in args.without]
    joined: list[str] = []
    for run in runs:  # its newest save joins (once)
        try:
            entry = ld.save_entry(args.runs, run, None)
        except ld.LadderError as err:
            if not args.everyone:
                raise
            if would_be := ld.newest_entry(args.runs, run):
                lad.apart[frozenset((lad.name_of(would_be),))] = str(err)
            told(f"{ld.SKIPPED}{run}: {err}")
            continue
        if args.team_size and entry.team_size != args.team_size:
            continue
        before = len(lad.entries)
        joined.append(lad.put(entry))
        if len(lad.entries) > before:
            print(f"Added {joined[-1]} ({entry.describe()}).", flush=True)
    if joined:
        lad.put(ld.scripted_entry(ld.ANCHOR_SCRIPT))  # the scale's 0
    ld.write(args.runs / ld.FILE, lad)
    play, meet = ld.simulator(args.runs)
    played = 0
    if args.everyone:
        scripts = [e.name for e in lad.entries if e.kind == "scripted"]
        for size in lad.sizes():
            names = [*scripts, *(n for n in joined if lad.entry(n).team_size == size)]
            if len(names) == len(scripts):
                continue
            ld.find_apart(lad, meet, names, told)
            played += ld.play_everyone(lad, play, size, names, args.games, args.seed, told, note)
    else:
        played = ld.play_round(lad, play, args.matches, args.games, args.seed, told)
    ld.write(args.runs / ld.FILE, lad)
    print("\n".join(ld.lines(lad)))
    if not played and lad.apart:
        print("No match played: the reasons are above.")
    elif not played:
        print("No match played: it takes a bot with a save that plays against opponents, and another player.")
    print(f"{ld.FINISHED}{played}.")


def _paused(args: argparse.Namespace) -> int:
    from nitro import paused
    from nitro.runs import RunFolder

    also = [RunFolder(args.runs / name) for name in args.also]
    return paused.run(RunFolder(args.runs / args.name), args.rest, args.hold, also)


def _surgery(args: argparse.Namespace) -> int:
    if _name_refused(args.as_name):
        return 1
    from nitro.surgery import SurgeryError, widen_run

    try:
        report = widen_run(args.runs, args.name, args.widen, args.as_name, args.at)
    except SurgeryError as err:
        print(err, file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    return 0


def _import_gigalearn(args: argparse.Namespace) -> int:
    from nitro.gigalearn_import import GigaLearnImportError, import_bot

    try:
        report = import_bot(
            args.checkpoint,
            args.source,
            args.into,
            args.runs,
            activation=args.activation,
            meshes=args.meshes,
            keep_action_delay=args.keep_action_delay,
        )
    except (GigaLearnImportError, FileNotFoundError) as err:
        print(f"Cannot import: {err}", file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    return 0 if report.run is not None else 1


def _import_rlgym(args: argparse.Namespace) -> int:
    from nitro.rlgym_import import RlgymImportError, import_bot

    try:
        report = import_bot(
            args.checkpoint,
            args.source,
            args.into,
            args.runs,
            fresh=args.fresh,
            meshes=args.meshes,
            keep_action_delay=args.keep_action_delay,
        )
    except (RlgymImportError, FileNotFoundError, SyntaxError) as err:
        print(f"Cannot import: {err}", file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    return 0 if report.run is not None else 1


def _pack(args: argparse.Namespace) -> int:
    from nitro import pack

    if not (args.runs / args.name / "run.json").is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    try:
        out, notes = pack.pack(
            args.runs / args.name,
            args.to,
            args.all_saves,
            args.include_meshes and not args.no_meshes,
            args.for_others,
        )
    except pack.PackError as err:
        print(f"Cannot pack {args.name}: {err}", file=sys.stderr)
        return 1
    except OSError as err:  # the file cannot be written there (no such folder, a full disk)
        if _from_dashboard():
            print(_doing(err, "The pack was not made") + " Your bot is not changed.", file=sys.stderr)
            return 1
        where = str(err.filename or "").removesuffix(".partial")
        print(f"Cannot pack {args.name}: {err.strerror or err} ({where})", file=sys.stderr)
        return 1
    print(f"Packed {args.name} into {out} ({out.stat().st_size / 2**20:,.1f} MB).")
    for note in notes:
        print(f"Note: {note}")
    if _from_dashboard():
        print("On the other computer, open NitroLearn and choose Add a packed bot.")
        return 0
    print(
        f"On the other computer, in NitroLearn's folder: nitro unpack {out.name}, then "
        f"nitro resume {args.name} (typed .\\nitro on Windows, ./nitro.sh on Linux)."
    )
    return 0


def _unpack(args: argparse.Namespace) -> int:
    from nitro import pack
    from nitro.runs import RunFolder, resume_command

    try:
        done = pack.unpack(args.file, args.runs, args.name, args.replace)
    except (pack.PackError, OSError, KeyError, ValueError) as err:
        print(f"Cannot unpack {args.file}: {err}", file=sys.stderr)
        return 1
    name = done.folder.name
    print(f"Unpacked {name} into {done.folder}.")
    for note in done.notes:
        print(f"Note: {note}")
    if done.rust:
        print(
            f"It uses Rust rewards of its own, now added to NitroLearn: build them in with {COMMAND} rebuild."
        )
    print(f"Carry on training it with: {resume_command(RunFolder(done.folder))}")
    return 0


def _export(args: argparse.Namespace) -> int:
    from nitro import loadout
    from nitro.export import ExportError, export_run
    from nitro.runs import RunFolder

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    out = args.out or Path("bots") / args.name
    if out.is_file():
        print(f"{out} is a file: give a folder.", file=sys.stderr)
        return 1
    car = None
    if args.loadout is not None:
        try:
            car = loadout.read(args.loadout)
        except loadout.LoadoutError as err:
            print(f"The car design cannot be used: {err}", file=sys.stderr)
            return 1
        for note in loadout.notes(car):
            print(f"Note: {note}")
    try:
        exported = export_run(folder, out, args.bot_name, build=not args.no_build, car=car)
    except ExportError as err:
        print(err, file=sys.stderr)
        return 1
    except OSError as err:
        if not _from_dashboard():
            raise
        print(_doing(err, "The RLBot bot was not made"), file=sys.stderr)
        return 1
    print(f"Exported to {exported.folder}:")
    for file in exported.files:
        print(f"  {file.name}")
    if exported.built:
        print("Add this folder to RLBot v5 as a bot folder and the bot is ready to play (README.md there).")
        return 0
    if args.no_build:
        print("Building the bot program was skipped (--no-build): export again without it to add it.")
        return 0
    print(f"The bot program is missing: {exported.build_message}", file=sys.stderr)
    if _from_dashboard():
        print(
            "The bot's folder is made, but the program that plays it in RLBot is missing. Your bot is safe. "
            "Repair NitroLearn: that brings the ready-made one. Then make the RLBot bot again.",
            file=sys.stderr,
        )
        return 1
    print("The folder's README.md says how to build it.", file=sys.stderr)
    return 1


def _match_bot(folder: RunFolder, out: Path) -> None:
    """The RLBot bot of `folder`'s newest save, for a match: one made before keeps its name in RLBot and its
    car's look."""
    from nitro import problems, rlbot_match
    from nitro.export import ExportError, export_run

    try:
        made = export_run(folder, out, rlbot_match.kept_name(out))
    except ExportError as err:
        raise rlbot_match.MatchError(f"The RLBot bot could not be made: {err}") from None
    except OSError as err:
        raise rlbot_match.MatchError(_doing(err, "The RLBot bot was not made")) from None
    if not made.built and rlbot_match.folder_problem(out) is None:
        print(
            f"The bot's program was not built anew, so the one it had plays. {made.build_message}", flush=True
        )
    elif not made.built:
        raise rlbot_match.MatchError(
            "The program that plays your bot could not be made on this PC. Your bot is safe. Repair "
            "NitroLearn: that brings what is missing.",
            made.build_message,
            [problems.REPAIR],
        )


def _play_match(args: argparse.Namespace) -> int:
    """A match in Rocket League with a bot (the dashboard's Play a match), followed to its end."""
    from functools import partial

    from nitro import rlbot_install, rlbot_match
    from nitro.doctor import find_rlbot
    from nitro.runs import RunFolder

    folder = RunFolder(args.runs / args.name)
    if not folder.info.is_file():
        print(_no_run(args.name, args.runs), file=sys.stderr)
        return 1
    versus = args.versus
    names = {args.name: Path(args.bot_folder or Path("bots") / args.name).resolve()}
    if versus.startswith("bot:"):
        rival = versus.removeprefix("bot:")
        names[rival] = Path("bots").resolve() / rival
        versus = str(names[rival])
    made = [
        rlbot_match.Made(
            name, out, int(saves[-1].name), partial(_match_bot, RunFolder(args.runs / name), out)
        )
        for name, out in names.items()
        if (saves := RunFolder(args.runs / name).complete_checkpoints())
    ]
    program = find_rlbot([args.runs], rlbot_install.local_app_data())
    plan = rlbot_match.Plan(
        args.name, versus, args.size, ("blue", "orange").index(args.team), args.minutes, args.map,
        args.launcher,
    )  # fmt: skip
    server = args.server.resolve() if args.server else rlbot_match.server_beside(program)
    match = rlbot_match.Match(plan, folder.root, names[args.name], server, port=args.port, made=made)
    return match.play()


def _ab(args: argparse.Namespace) -> int:
    from nitro.ab import Experiment, compare_on_task, compare_speed, curve_marks, differences, not_measured
    from nitro.tasks import TASKS, practice_config

    settings = {"A": load_config(args.a), "B": load_config(args.b)}
    task = TASKS[args.task] if args.task else None
    if args.with_rewards and task is None:
        print(
            "--with-rewards compares two reward designs on a practice task: add --task TASK.",
            file=sys.stderr,
        )
        return 1
    if (args.also_likeliest or args.likeliest_decides) and task is None:
        print(
            "--also-likeliest and --likeliest-decides score a practice task: add --task TASK.",
            file=sys.stderr,
        )
        return 1
    if task is None and (args.checkpoints or args.decide != "final" or args.auc_smallest is not None):
        print(
            "--checkpoints, --decide and --auc-smallest score a practice task's learning curve: add "
            "--task TASK.",
            file=sys.stderr,
        )
        return 1
    if task is not None:
        try:
            curve_marks(
                args.steps or task.steps,
                args.checkpoints,
                args.decide,
                args.auc_smallest,
                likeliest_decides=args.likeliest_decides,
            )
        except ValueError as err:
            print(err, file=sys.stderr)
            return 1
    if task is None:
        # Left out of the speed runs (nitro.ab.not_measured), so no difference of its own to measure.
        changed = [c for c in differences(settings["A"], settings["B"]) if not c.startswith("replay_mix.")]
    else:
        changed = differences(*(practice_config(task, settings[s], 0, args.with_rewards) for s in ("A", "B")))
    unused = not_measured(settings.values(), task is not None)
    if not changed:
        for line in unused:
            print(line, file=sys.stderr)
        print(
            "A and B would train exactly the same way here. (On a practice task only the settings for how "
            "the bot learns count: [model], [ppo], [run] precision and deterministic, the observation and "
            "actions, and how the training data is arranged; add --with-rewards to compare the files' "
            "[[rewards]] as well.)",
            file=sys.stderr,
        )
        return 1
    try:
        name = args.name or f"{args.a.stem}-vs-{args.b.stem}-{args.task or 'speed'}"
        experiment = Experiment(args.folder / name, {"A": args.a, "B": args.b})
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    header = [f"A: {args.a}", f"B: {args.b}", "What differs:", *(f"  {line}" for line in changed)]
    header += unused
    print("\n".join(header))
    print(f"Results go to {experiment.folder}. If this stops, the same command carries on where it was.")
    try:
        if task is None:
            lines = compare_speed(experiment, settings, args.repeats)
        else:
            lines = compare_on_task(
                experiment,
                task,
                settings,
                list(range(args.seeds)),
                args.steps or task.steps,
                with_rewards=args.with_rewards,
                also_likeliest=args.also_likeliest,
                likeliest_decides=args.likeliest_decides,
                checkpoints=args.checkpoints,
                decide=args.decide,
                auc_smallest=args.auc_smallest,
            )
    except ValueError as err:  # the folder holds a comparison made with other settings
        print(err, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on.")
        return 1
    experiment.finish([*header, *lines])
    return 0


def _whole_above_0(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError(f"give a whole number above 0 (got {text})")
    return value


def _above_0(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"give a number above 0 (got {text})")
    return value


def build_parser(dashboard_only: bool = False) -> argparse.ArgumentParser:
    """The command line. `dashboard_only`: that command alone, so the window opens without waiting for all the
    others and what they load."""
    parser = argparse.ArgumentParser(prog="nitro", description="NitroLearn - train Rocket League bots.")
    parser.add_argument("--version", action="version", version=f"NitroLearn {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    dashboard = commands.add_parser(
        "dashboard", help="open the dashboard: make, train, change, watch and export bots in a window"
    )
    dashboard.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    dashboard.add_argument("--debug", action="store_true", help="open the window's developer tools")
    dashboard.set_defaults(run=_dashboard)
    if dashboard_only:
        return parser

    rebuild_command = commands.add_parser(
        "rebuild", help="build NitroLearn again, with your own Rust rewards (my-settings/rust-files.txt)"
    )
    rebuild_command.add_argument(
        "--files",
        type=Path,
        nargs="*",
        help="list these reward files (full paths) first, in place of the list",
    )
    rebuild_command.set_defaults(run=_rebuild)

    special = commands.add_parser(
        "specialist",
        help="specialist packages: a bot trained for one move, to teach it in lessons",
        description="Specialist packages: how to make one and teach with it is in docs/guide/lessons.md. "
        "They live in NitroLearn's specialists folder.",
    )
    actions = special.add_subparsers(dest="action", required=True, metavar="action")
    actions.add_parser("list", help="list the packages and whether each is checked")
    package = actions.add_parser("package", help="package a NitroLearn run as a specialist")
    package.add_argument(
        "run_folder", metavar="run", help="the run's name (its folder in --runs) or its folder"
    )
    package.add_argument("name", help="the package's name: lowercase letters, digits and _")
    package.add_argument(
        "--success",
        required=True,
        help="the reward that pays when the move is done, as TOML: '{ name = \"mawkzy_flick\" }'",
    )
    package.add_argument(
        "--min-pay", type=float, default=1.0, help="a game is a success once it paid this much (default: 1)"
    )
    package.add_argument(
        "--max-seconds", type=float, default=6.0, help="a lesson game's time limit (default: 6)"
    )
    package.add_argument("--title", default="", help='what people call the move, e.g. "Mawkzy flick"')
    package.add_argument("--about", default="", help="a sentence on what it does and from where")
    package.add_argument("--made-by", default="", help="who trained it")
    package.add_argument(
        "--at", type=int, default=0, help="the run's save at these agent steps (default: newest)"
    )
    package.add_argument(
        "--replace",
        action="store_true",
        help="replace a package of that name (the old one is kept in the specialists folder's .replaced)",
    )
    package.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    imported = actions.add_parser("import", help="copy a package folder into the specialists folder")
    imported.add_argument("folder", type=Path, help="the package's folder")
    checked = actions.add_parser(
        "check", help="measure the specialist from every stage and make the automatic stages"
    )
    checked.add_argument("name", help="the package's name (or its folder)")
    checked.add_argument(
        "--games", type=_whole_above_0, default=200, help="games from each stage (default: 200)"
    )
    checked.add_argument("--arenas", type=int, default=64, help="games played at once (default: 64)")
    checked.add_argument(
        "--meshes",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "collision_meshes",
        help="the collision meshes folder (default: NitroLearn's collision_meshes)",
    )
    special.set_defaults(run=_specialist)

    update_command = commands.add_parser(
        "update",
        help="update NitroLearn to its newest release (your bots, settings, replays and saves are kept)",
    )
    update_command.add_argument(
        "--check", action="store_true", help="only say whether a newer version is out; change nothing"
    )
    update_command.add_argument("--yes", action="store_true", help="update without asking first")
    update_command.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    # For the dashboard: when the installer runs ("now", "window" or "later") and where the result goes.
    update_command.add_argument(
        "--installer", choices=("now", "window", "later"), default="", help=argparse.SUPPRESS
    )
    update_command.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    update_command.set_defaults(run=_update)

    doctor = commands.add_parser("doctor", help="check that this PC is ready to train")
    doctor.add_argument("settings", nargs="?", type=Path, help="settings file to check paths from (optional)")
    doctor.add_argument("--json", action="store_true", help="print the checks as JSON, for a program to read")
    doctor.set_defaults(run=_doctor)

    pc_test = commands.add_parser(
        "pc-test", help="time throwaway bots of each brain size: how many steps a day this PC trains"
    )
    pc_test.add_argument("--runs", type=Path, default=Path("runs"), help="folder the answer is kept beside")
    pc_test.set_defaults(run=_pc_test)

    fetch = commands.add_parser(
        "fetch-meshes", help="download the arena's collision meshes from RLGym's package (checked by hash)"
    )
    fetch.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "collision_meshes",
        help="folder to put them in, as a 'soccar' subfolder (default: NitroLearn's collision_meshes)",
    )
    fetch.add_argument(
        "--archive",
        type=Path,
        help="a downloaded copy of rlgym-rocket-league-2.0.1.tar.gz to take them from (no internet needed)",
    )
    fetch.set_defaults(run=_fetch_meshes)

    recordings = commands.add_parser(
        "fetch-recordings",
        help="download the five real-game recordings RocketSim ships (119 MB, checked by hash; runs that "
        "use them download them by themselves)",
    )
    recordings.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "rocketsim_recordings",
        help="folder to put them in (default: NitroLearn's rocketsim_recordings, where runs look for them)",
    )
    recordings.set_defaults(run=_fetch_recordings)

    rlbot = commands.add_parser(
        "install-rlbot",
        help="Windows: download RLBot v5's official installer and open it (RLBot is a separate program)",
    )
    rlbot.add_argument(
        "--runs", type=Path, default=Path("runs"), help="the dashboard's bots folder (default: runs)"
    )
    rlbot.add_argument("--status", action="store_true", help="only say whether RLBot is installed, and where")
    rlbot.set_defaults(run=_install_rlbot)

    check = commands.add_parser("check-settings", help="check a settings file for mistakes")
    check.add_argument("settings", type=Path, help="the settings file (.toml)")
    check.set_defaults(run=_check_settings)

    runs = argparse.ArgumentParser(add_help=False)
    runs.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    runs.add_argument(
        "--steps",
        type=_whole_above_0,
        help="stop and save once the run has this many agent steps in total"
        " (one car's one decision is one step)",
    )

    train = commands.add_parser("train", parents=[runs], help="start a new training run")
    train.add_argument("settings", type=Path, help="the settings file (.toml)")
    train.add_argument("--name", help="name of the run's folder (default: run-<date>-<time>)")
    train.add_argument(
        "--from",
        dest="start_from",
        metavar="RUN",
        help="start from another run's trained networks instead of from scratch (transfer learning; see "
        "[start_from] in the settings for which parts)",
    )
    train.add_argument(
        "--from-at", dest="start_at", type=int, default=0, metavar="STEPS", help="that run's save at STEPS"
    )
    train.set_defaults(run=_train)

    new_command = commands.add_parser(
        "new", parents=[runs], help="make a bot from a settings file without starting it (to pack it)"
    )
    new_command.add_argument("settings", type=Path, help="the settings file (.toml)")
    new_command.add_argument("--name", help="name of the bot's folder (default: run-<date>-<time>)")
    new_command.set_defaults(run=_new)

    resume = commands.add_parser("resume", parents=[runs], help="continue a run from its last save")
    resume.add_argument("name", help="the run's name (its folder in --runs)")
    resume.set_defaults(run=_resume)
    for command in (train, resume):
        command.add_argument(
            "--then-train",
            action="store_true",
            help="with [pretrain]: train straight after the copy of the replays instead of stopping once it "
            "is saved",
        )

    carry_on = commands.add_parser(
        "carry-on",
        parents=[runs],
        help="start again every bot that was training with run.auto_restart when the computer went off (its "
        "start-up entry runs this)",
    )
    carry_on.set_defaults(run=_carry_on)

    copy_save = commands.add_parser(
        "copy-save",
        parents=[runs],
        help="save a bot's unfinished copy of replays as its save (the copy does this itself)",
    )
    copy_save.add_argument("name", help="the run's name (its folder in --runs)")
    copy_save.set_defaults(run=_copy_save)

    trial = commands.add_parser(
        "reward-check",
        help="play a run's newest save, learning nothing, and say what each reward would pay it",
    )
    trial.add_argument("name", help="the run's name (its folder in --runs)")
    trial.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    trial.add_argument(
        "--rewards",
        type=Path,
        metavar="FILE",
        help="try the [[rewards]] of this reward set or settings file (default: the run's own rewards)",
    )
    trial.add_argument(
        "--steps", type=int, default=1_000_000, help="agent steps to play (default: 1,000,000)"
    )
    trial.add_argument(
        "--out", type=Path, help="where to write the result (default: in the run's reward_checks folder)"
    )
    trial.set_defaults(run=_reward_check)

    scoring = commands.add_parser(
        "score-replay",
        help="score a real game with a bot's rewards and watch it with the reward chart",
        description="What would your rewards pay a pro? Plays back a recorded game (a replay converted with "
        "nitro convert-replays, the .replay file itself once converted, or an .rlpr recording) and pays its "
        "players with the bot's rewards, step by step, as training would pay the bot. Writes "
        "replay_score.html in the bot's folder: the game in the match viewer with the reward chart, the "
        "biggest moments a click away. A gap in the recording that ends at a kickoff with the ball near a "
        "net counts as a goal there.",
    )
    scoring.add_argument("name", help="the run whose rewards pay (its folder in --runs)")
    scoring.add_argument(
        "game", type=Path, help="the game: a .replay, a converted replay or an .rlpr recording"
    )
    scoring.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    scoring.add_argument(
        "--seconds", type=_above_0, default=300.0, help="at most this much of the game (default: 300)"
    )
    scoring.add_argument("--fps", type=int, default=30, help="pictures per second of game time (default: 30)")
    scoring.add_argument("--no-open", action="store_true", help="don't open the page in the browser")
    scoring.add_argument(
        "--rewards",
        type=Path,
        metavar="FILE",
        help="score with the [[rewards]] of this reward set or settings file instead of the run's own (the "
        "dashboard's Test this reward on a recorded game)",
    )
    scoring.set_defaults(run=_score_replay)

    showing = commands.add_parser(
        "reward-play",
        help="find plays that show what a reward pays for",
        description="Looks through real recorded games for the moments a reward pays most, or has the bot "
        "play a game against itself and says what it does while the reward pays it. The dashboard's Show me "
        "a play. Nothing of the bot changes.",
    )
    showing.add_argument("name", help="the bot (its folder in --runs)")
    showing.add_argument(
        "--rewards",
        type=Path,
        required=True,
        metavar="FILE",
        help="a file with the reward's [[rewards]] block",
    )
    showing.add_argument("--own", action="store_true", help="in a game the bot plays, not in real games")
    showing.add_argument(
        "--label", default="", help="with --own: the reward asked about, as metrics.csv names it"
    )
    showing.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    showing.set_defaults(run=_reward_play)

    practice = commands.add_parser(
        "practice",
        help="add moments of a watched game to a bot's training starts (practice starts)",
        description="Adds moments (one car and the ball, exactly as they were) to the run's practice starts "
        "(practice_starts.csv in its folder) and gives its settings one snapshots start for them. From a "
        "moments file the match viewer saved (Practice this moment, or the start editor), or from a "
        "recording made with nitro watch --moments. Used from the run's next start.",
    )
    practice.add_argument("name", help="the run's name (its folder in --runs)")
    practice.add_argument("file", type=Path, nargs="?", help="a moments file the match viewer saved (.csv)")
    practice.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    practice.add_argument(
        "--at", type=float, metavar="SECONDS", help="the moment this many seconds into the recording"
    )
    practice.add_argument(
        "--car", type=int, default=0, help="with --at: which car's moment (0 = the first, default 0)"
    )
    practice.add_argument(
        "--recording",
        type=Path,
        help="with --at: the recording (default: the run's last one, watch.nlrec, made with --moments)",
    )
    practice.add_argument("--group", default="practice", help="a label for the moment (default: practice)")
    practice.add_argument(
        "--weight",
        type=float,
        help="how often games start from the practice starts, compared with the other starts' weights "
        f"(default {DEFAULT_PRACTICE_WEIGHT:g} when the start is added; given alone, changes it)",
    )
    practice.set_defaults(run=_practice)

    convert_command = commands.add_parser(
        "convert-replays",
        help="convert replays for later replay copies, learning nothing (every thread, low priority)",
    )
    convert_command.add_argument(
        "folders", nargs="*", type=Path, help="folders of .replay files (default: the game's own)"
    )
    convert_command.add_argument(
        "--limit", type=int, default=0, help="at most this many, newest first (0 = all)"
    )
    convert_command.add_argument(
        "--workers", type=int, default=0, help="replays converted at once (default: every thread of this PC)"
    )
    convert_command.add_argument(
        "--meshes", type=Path, default=Path("collision_meshes"), help="the arena meshes folder"
    )
    convert_command.add_argument(
        "--no-fit-timing",
        dest="fit_timing",
        action="store_false",
        help="convert without the timing fit, into the store of replays converted without it (as versions "
        "before 1.0.4 did; for bots made before it, which keep reading that store). By default each "
        "conversion also fits when each jump, server update and control change took effect, which takes "
        "2.5 to 3 times as long and is kept in a store of its own, never mixed with the other",
    )
    convert_command.add_argument(
        "--reconvert",
        action="store_true",
        help="also convert again, with the timing fit, the replays kept before without it (they stay kept "
        "too, for the bots that use them). This takes hours for a big store: roughly 10 seconds a replay "
        "on a fast PC converting 10 at once, so about 12 hours for 40,000 replays",
    )
    convert_command.set_defaults(run=_convert_replays)

    fetch_replays = commands.add_parser(
        "get-replays",
        help="download SSL replays for replay copying (no ballchasing key needed) and convert them",
        description="Downloads ranked games from 2024 or newer in which every player was Supersonic Legend, "
        "from Rolv Arild's High-Level Rocket League Replay Dataset and Auro's SSL sets (best games first; "
        "only what is asked for; a stopped download carries on where it stopped) into "
        "replays/dataset/<size>, then converts them into the store like convert-replays.",
    )
    fetch_replays.add_argument(
        "--size", choices=["1v1", "2v2", "3v3"], default="1v1", help="game size (default 1v1)"
    )
    fetch_replays.add_argument(
        "--count",
        type=int,
        default=1000,
        help="new replays wanted, best first (default 1000; 0 = all published)",
    )
    fetch_replays.add_argument(
        "--convert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="convert them into the store after downloading (default on; --no-convert only downloads)",
    )
    fetch_replays.add_argument(
        "--fit-timing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="convert with the more accurate timing, as convert-replays does (on by default)",
    )
    fetch_replays.add_argument(
        "--workers", type=int, default=0, help="replays converted at once (default: every thread of this PC)"
    )
    fetch_replays.add_argument(
        "--meshes", type=Path, default=Path("collision_meshes"), help="the arena meshes folder"
    )
    fetch_replays.add_argument(
        "--converted",
        action="store_true",
        help="download the same games already converted, straight into the store: a bigger download, and "
        "nothing left to convert (off by default; --list --converted shows how big; no player names in them)",
    )
    fetch_replays.add_argument(
        "--carry-on",
        action="store_true",
        help="only what the last download of the same kind still lacked of what it was asked for",
    )
    fetch_replays.add_argument("--list", action="store_true", help="only show what can be downloaded")
    fetch_replays.add_argument(
        "--from",
        dest="source",
        help="another replay list (a manifest.json address or file) instead of the usual",
    )
    fetch_replays.set_defaults(run=_get_replays)

    pre = commands.add_parser(
        "pretrain", parents=[runs], help="teach a bot to copy recorded games (behaviour cloning)"
    )
    pre.add_argument("settings", type=Path, help="the settings file (.toml) of the runs that will train on")
    pre.add_argument(
        "recordings",
        nargs="*",
        type=Path,
        help=".rlpr / .rlpr.zst recordings, or folders of them",
    )
    pre.add_argument(
        "--rocketsim",
        action="store_true",
        help="also the five real-game recordings RocketSim ships (MIT; downloaded once, 119 MB)",
    )
    pre.add_argument("--name", help="name of the new run folder (default: run-<date>-<time>)")
    pre.add_argument("--epochs", type=int, default=10, help="passes over the samples (default: 10)")
    pre.add_argument("--batch", type=int, default=4096, help="samples per learning step (default: 4096)")
    pre.add_argument("--lr", type=float, default=3e-4, help="learning rate (default: 3e-4)")
    pre.add_argument(
        "--softness",
        type=float,
        default=0.1,
        help="how evenly a mix of controls is shared between the actions near it (default: 0.1)",
    )
    pre.add_argument(
        "--rows",
        choices=("auto", "replicar", "recorded"),
        default="auto",
        help="what a recording's ticks hold: recordings made from replays with replicar hold the "
        "controls applied next (replicar); the bot's own and RocketSim's recordings hold the controls that "
        "produced each tick (recorded); auto decides by where the file is: replicar inside the project's "
        "replays folder, where the converters write unless told otherwise, recorded elsewhere; it says how "
        "many it read each way (default: auto)",
    )
    pre.add_argument(
        "--held-out",
        type=float,
        default=0.1,
        help="share of recordings kept back for measuring (default: 0.1)",
    )
    pre.set_defaults(run=_pretrain)

    charts = commands.add_parser(
        "wandb",
        help="send a run's charts to Weights & Biases: its copy of replays and its training",
        description="For a run made before [wandb] was on, or trained offline: sends its copy of replays "
        "(round by round, or pass by pass) and its training (metrics.csv) to W&B, skipping what was sent "
        "before. Log in once with `wandb login` first.",
    )
    charts.add_argument("name", help="the run's name (its folder in --runs)")
    charts.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    charts.set_defaults(run=_wandb)

    watch = commands.add_parser(
        "watch", help="watch a game played by a run's newest saved bot, in the 3D match viewer"
    )
    watch.add_argument("name", help="the run's name (its folder in --runs)")
    watch.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    watch.add_argument(
        "--at",
        type=int,
        help="play the save made at this many agent steps instead of the newest (the step counts are the "
        "folder names in runs/<name>/checkpoints)",
    )
    watch.add_argument("--seconds", type=_above_0, default=60.0, help="length of the game (default: 60)")
    watch.add_argument("--seed", type=int, default=0, help="a different seed plays a different game")
    watch.add_argument(
        "--fps",
        type=_whole_above_0,
        default=60,
        help="pictures per second of game time, up to 120 (default: 60); rounded so every decision falls on "
        "a picture",
    )
    watch.add_argument(
        "--against",
        metavar="NAME[@STEPS]",
        help="another of your bots (its newest save, or the one at STEPS) drives the Orange cars; the bot's "
        "own name with STEPS plays it against an earlier save",
    )
    watch.add_argument(
        "--kickoffs",
        action="store_true",
        help="a match: every point starts from a kick-off and lasts until a goal, instead of the bot's own "
        "training starts",
    )
    watch.add_argument("--no-open", action="store_true", help="don't open the page in the browser")
    watch.add_argument(
        "--follow",
        action="store_true",
        help="keep going: after every new save, record a new game; the open page shows it from its next "
        "game on",
    )
    watch.add_argument(
        "--team-size",
        type=int,
        choices=(1, 2, 3, 4),
        help="play this game size instead of the run's own (bots with a padded observation can play smaller "
        "games than their room; bots with an attention network every size, beyond what they trained at "
        "unmeasured)",
    )
    watch.add_argument(
        "--live",
        action="store_true",
        help="play on in real time and show it as it is played, in a window of its own (nothing is served on "
        "any port); closing the window or Ctrl+C stops it; --seconds does not apply; with --follow each new "
        "save takes over",
    )
    watch.add_argument(
        "--vs-bot",
        type=Path,
        help="the Orange cars are driven by an outside RLBot v5 bot (its bot.toml or folder, e.g. Nexto), "
        "started as RLBot would, talking to NitroLearn through a port on this PC only; records one game",
    )
    watch.add_argument(
        "--rewards",
        action="store_true",
        help="keep what each reward paid each car in every step: the page shows it as a chart under the "
        "game, in step with it (a recorded game only)",
    )
    watch.add_argument(
        "--moments",
        action="store_true",
        help="keep each car's exact state at every decision, so a moment can be added to the bot's training "
        "starts from the page (Practice this moment) or with nitro practice (a recorded game only)",
    )
    # For programs that show the live game themselves: the feed's lines on standard output, no window.
    watch.add_argument("--feed", action="store_true", help=argparse.SUPPRESS)
    watch.set_defaults(run=_watch)

    best = commands.add_parser(
        "best-plays", help="play many minutes with a bot's newest save and keep the best plays to watch"
    )
    best.add_argument("name", help="the run's name (its folder in --runs)")
    best.add_argument(
        "--runs", type=Path, default=Path("runs"), help="the folder with your runs (default: runs)"
    )
    best.add_argument(
        "--minutes", type=_above_0, default=20.0, help="minutes of play to look through (default: 20)"
    )
    best.add_argument("--seed", type=int, default=0, help="a different seed plays different games")
    best.set_defaults(run=_best_plays)

    evaluate = commands.add_parser(
        "eval",
        help="play a run's newest save against an older save or another run",
        description="Plays a run's save (Blue) against another save (Orange) under the run's own settings, "
        "many games at once, and reports Blue's share of the goals with a 95% interval. Without --vs or "
        "--vs-at the opponent is the run's oldest save: how far has it come?",
    )
    evaluate.add_argument("name", help="the run's name (its folder in --runs)")
    evaluate.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    evaluate.add_argument(
        "--at", type=int, help="play this run's save at this many agent steps (default: newest)"
    )
    evaluate.add_argument("--vs", help="the opponent run's name (default: this run)")
    evaluate.add_argument(
        "--vs-at",
        type=int,
        help="the opponent's save at this many agent steps (default: the other run's newest, or this "
        "run's oldest)",
    )
    evaluate.add_argument("--games", type=_whole_above_0, default=512, help="points to play (default: 512)")
    evaluate.add_argument(
        "--team-size",
        type=int,
        choices=(1, 2, 3, 4),
        help="play this game size instead of the run's own, when both bots can (a padded observation lets a "
        "bot play smaller games than its room, an attention network every size)",
    )
    evaluate.add_argument("--seed", type=int, default=0, help="a different seed plays different games")
    evaluate.add_argument(
        "--max-seconds",
        type=float,
        help="end a point with no goal after this many seconds of game time, for this match only (needed "
        "for a run whose games have no time limit, terminals.max_episode_seconds = 0)",
    )
    evaluate.add_argument(
        "--blue-temperature",
        type=float,
        metavar="T",
        help="how Blue picks its actions: 1 = sampled as in training (default), 0 = its likeliest action as "
        "the exported RLBot bot plays, between = less random than training",
    )
    evaluate.add_argument(
        "--orange-temperature", type=float, metavar="T", help="the same for Orange (default: 1)"
    )
    evaluate.add_argument(
        "--as-bot",
        action="store_true",
        help="both sides pick their likeliest action, as the exported RLBot bots play (both temperatures 0)",
    )
    evaluate.add_argument(
        "--both-ways",
        action="store_true",
        help="play --games points with this run's save as Blue and as many as Orange, from the same starts, "
        "and report its share of the goals over both (the starts can favour one colour)",
    )
    evaluate.add_argument(
        "--log",
        action="store_true",
        help="with --both-ways: add the result as a row to runs/<name>/evals.csv",
    )
    evaluate.set_defaults(run=_eval)

    skills = commands.add_parser(
        "skills",
        help="score a run's save on the practice skills (ball touch, recovery, boost, shot, save, aerial, "
        "kickoff, 50/50, wall read)",
        description="Plays a run's save through each practice task's held-out situations with an idle "
        "opponent (a scripted one in the kickoff and 50/50 drills) and scores it by the task's own measure "
        "against the task's bar. Appends the rows to runs/<name>/skills.csv and the weakness map to "
        "runs/<name>/weakness.json.",
    )
    skills.add_argument("name", help="the run's name (its folder in --runs)")
    skills.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    skills.add_argument("--at", type=int, help="score the save at this many agent steps (default: newest)")
    skill_tasks = sorted(
        file.stem for file in (Path(__file__).parent / "tasks").glob("*.toml") if file.stem != "kickoff"
    )
    skills.add_argument("--tasks", nargs="+", choices=skill_tasks, help="which skills (default: all)")
    skills.add_argument(
        "--games", type=_whole_above_0, default=512, help="situations per skill (default: 512)"
    )
    skills.add_argument(
        "--weak",
        action="store_true",
        help="also print where the bot does worst: the kinds of start (ball area, height, car speed, "
        "heading, distance) where it scores below its overall result",
    )
    skills.add_argument(
        "--seed", type=int, default=1_000_001, help="which held-out situations (default: 1000001)"
    )
    skills.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        metavar="T",
        help="how the bot picks its actions: 1 = sampled as in training (default), 0 = its likeliest "
        "action as the exported RLBot bot plays; other than 1, the rows go to a file of their own "
        "(skills_likeliest.csv for 0)",
    )
    skills.set_defaults(run=_skills)

    measuring = commands.add_parser(
        "measure",
        help="is the bot getting better? matches against its earlier saves, scripted players, drills",
    )
    measuring.add_argument("name", help="the run's name (its folder in --runs)")
    measuring.add_argument(
        "--runs", type=Path, default=Path("runs"), help="the folder with your runs (default: runs)"
    )
    measuring.add_argument("--points", type=int, default=200, help="points a match (default: 200)")
    measuring.add_argument("--situations", type=int, default=256, help="situations a drill (default: 256)")
    measuring.set_defaults(run=_measure)

    gauntlet = commands.add_parser(
        "gauntlet",
        help="a report card: a run's save against fixed scripted opponents (chaser, goalie, kickoff, aerial)",
        description="Plays a run's save (Blue) from kickoffs against scripted players that never learn "
        "(a ball-chaser, a goalie that shadows its goal, a kickoff rusher, an aerial-minded chaser), each "
        "driving every Orange car, and reports its share of the goals against each with a 95% interval. "
        "Appends the card to runs/<name>/gauntlet.json, which the dashboard shows. The same seed plays the "
        "same games.",
    )
    gauntlet.add_argument("name", help="the run's name (its folder in --runs)")
    gauntlet.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    gauntlet.add_argument("--at", type=int, help="play the save at this many agent steps (default: newest)")
    gauntlet.add_argument(
        "--opponents",
        nargs="+",
        choices=("idle", "chaser", "goalie", "kickoff", "aerial"),
        help="which scripted opponents (default: chaser goalie kickoff aerial)",
    )
    gauntlet.add_argument(
        "--games", type=_whole_above_0, default=200, help="points against each (default: 200)"
    )
    gauntlet.add_argument("--seed", type=int, default=1_000_001, help="which games (default: 1000001)")
    gauntlet.set_defaults(run=_gauntlet)

    strength = commands.add_parser(
        "strength",
        help="a run's strength ratings against its pinned anchor saves (strength.anchors)",
        description="Prints the anchors and the rating of every save rated against them, as the "
        "Overview charts them.",
    )
    strength.add_argument("name", help="the run's name (its folder in --runs)")
    strength.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    strength.set_defaults(run=_strength)

    ladder = commands.add_parser(
        "ladder",
        help="a table of your bots rated by matches in the simulator, with 95%% ranges (on this computer)",
        description="Keeps a ladder of your bots' saves and scripted players in runs/ladder.json "
        "(on this computer only), one table for each game size. `play --everyone` puts every bot's newest "
        "save on it and plays each pair that can meet once more; `add` puts one player on it, `play` plays "
        "the pairs that narrow the ratings most, `show` prints the tables, `remove` takes one off. A match "
        "is points from kickoff, as the gauntlet's. Ratings: the scripted chaser (or the first entry) = 0, "
        "400 more = ten times the goals. For your own reading, not proof that a setting is better.",
    )
    ladder.add_argument("action", choices=("show", "add", "play", "remove"))
    ladder.add_argument(
        "target", nargs="?", help="add: a bot's name, or name@steps for one save; remove: the entry"
    )
    ladder.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    ladder.add_argument("--name", help="add: the name on the ladder (default: bot@steps, or the script's)")
    ladder.add_argument(
        "--scripted", choices=("idle", "chaser", "goalie", "kickoff", "aerial"), help="add: a scripted player"
    )
    ladder.add_argument(
        "--everyone",
        action="store_true",
        help="play: every bot's newest save, each pair that can meet once more (those that met least)",
    )
    ladder.add_argument(
        "--without",
        action="append",
        default=[],
        metavar="NAME",
        help="play --everyone: leave this bot out; repeatable",
    )
    ladder.add_argument(
        "--team-size", type=int, default=0, help="play --everyone: this game size only (default: every one)"
    )
    ladder.add_argument("--matches", type=int, default=10, help="play: how many matches (default: 10)")
    ladder.add_argument(
        "--games", type=_whole_above_0, default=100, help="play: points per match (default: 100)"
    )
    ladder.add_argument("--seed", type=int, default=1_000_001, help="play: which games (default: 1000001)")
    ladder.add_argument(
        "--add",
        action="append",
        help="play: first put this bot's newest save on the ladder (and the chaser, if missing); repeatable",
    )
    ladder.set_defaults(run=_ladder)

    paused = commands.add_parser(
        "paused",
        help="run a command on a bot that trains: it saves and stops for it, then carries on",
        description="Runs one command of NitroLearn on a bot that trains, for example `nitro paused my-bot "
        "skills my-bot`: the bot saves and stops, the command runs, and the bot carries on by itself.",
    )
    paused.add_argument("--hold", type=int, help="a save the command needs: not pushed out meanwhile")
    paused.add_argument(
        "--also", action="append", default=[], metavar="NAME", help="another bot that trains and waits too"
    )
    paused.add_argument("name", help="the bot (its folder in --runs)")
    paused.add_argument("rest", nargs=argparse.REMAINDER, help="the command, without `nitro`")
    paused.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    paused.set_defaults(run=_paused)

    surgery = commands.add_parser(
        "surgery",
        help="make a run's networks wider mid-run, keeping how it plays",
        description="Makes a new run from a run's save with every hidden layer K times as wide, computing "
        "what the old networks did to within the computer's rounding (checked on random observations "
        "before anything is written), so training can go on with bigger networks instead of starting over. "
        "The old run is left as it is; continue with `nitro resume <new run>`. Adam's running averages "
        "start afresh.",
    )
    surgery.add_argument("name", help="the run to widen (its folder in --runs)")
    surgery.add_argument(
        "--widen", type=int, required=True, help="how many times wider every hidden layer gets (2 = double)"
    )
    surgery.add_argument("--as", dest="as_name", help="name of the new run (default: <name>-x<K>)")
    surgery.add_argument(
        "--at", type=int, help="widen the save made at this many agent steps instead of the newest"
    )
    surgery.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    surgery.set_defaults(run=_surgery)

    importer = commands.add_parser(
        "import-gigalearn",
        help="bring a GigaLearn bot over to keep training the same network here",
        description="Makes a NitroLearn bot from a GigaLearn bot's save: the same networks, observation, "
        "actions, rewards and learning settings, so it carries on training where it was. Its own C++ "
        "(rewards, observations or action parsers you wrote) is listed to port by hand; what cannot be "
        "brought over stops the import before anything is written. The imported bot is first checked "
        "against the GigaLearn networks on real game states. Continue with `nitro resume <name>`.",
    )
    importer.add_argument(
        "checkpoint", type=Path, help="the GigaLearn save: its checkpoints folder or one save in it"
    )
    importer.add_argument(
        "--source", type=Path, help="your GigaLearn project folder (or its main .cpp): rewards and settings"
    )
    importer.add_argument("--into", required=True, help="name of the new NitroLearn bot")
    importer.add_argument(
        "--activation",
        choices=("relu", "leaky_relu", "tanh"),
        help="the networks' activation, only when there is no --source to read it from",
    )
    importer.add_argument("--meshes", type=Path, help="the collision meshes folder (default: NitroLearn's)")
    importer.add_argument(
        "--keep-action-delay",
        action="store_true",
        help="keep GigaLearn's actionDelay instead of the lowest delay (1), which reacts fastest",
    )
    importer.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    importer.set_defaults(run=_import_gigalearn)

    rlgym = commands.add_parser(
        "import-rlgym",
        help="bring an RLGym-PPO bot over to keep training the same network here "
        "(RLGym 2 / rlgym-learn: a new bot with its rewards, --fresh)",
        description="Makes a NitroLearn bot from an RLGym-PPO save and its project's Python: the same "
        "networks, observation (DefaultObs, AdvancedObs, AdvancedObsPadder), LookupAction actions, "
        "rewards and learning settings, so it trains on where it was. Your own rewards "
        "become formula rewards, compared with your code on real games. What cannot be brought over "
        "stops the import before anything is written; when only the networks cannot (RLGym 2, your own "
        "observation or action parser), --fresh makes a new bot with the same rewards and games. "
        "The imported policy is checked against RLGym's own observation code and the original networks on "
        "real game states first. Continue with `nitro resume <name>`.",
    )
    rlgym.add_argument(
        "checkpoint", type=Path, help="the save: the bot's checkpoints folder or one save in it"
    )
    rlgym.add_argument(
        "--source",
        type=Path,
        required=True,
        help="your bot's project folder (or the .py that makes the Learner)",
    )
    rlgym.add_argument("--into", required=True, help="name of the new NitroLearn bot")
    rlgym.add_argument(
        "--fresh",
        action="store_true",
        help="when only its networks cannot come over: a new bot from zero with its rewards and games",
    )
    rlgym.add_argument(
        "--keep-action-delay",
        action="store_true",
        help="keep RLGym's timing (the game read one tick into each step) instead of the lowest delay",
    )
    rlgym.add_argument("--meshes", type=Path, help="the collision meshes folder (default: NitroLearn's)")
    rlgym.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    rlgym.set_defaults(run=_import_rlgym)

    export = commands.add_parser("export", help="turn a run's newest save into an RLBot v5 bot folder")
    export.add_argument("name", help="the run's name (its folder in --runs)")
    export.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    export.add_argument("--out", type=Path, help="the bot folder to write (default: bots/<name>)")
    export.add_argument("--bot-name", help="the name RLBot shows for the bot (default: the run's name)")
    export.add_argument(
        "--no-build", action="store_true", help="write the files but don't build the bot program"
    )
    export.add_argument(
        "--loadout",
        type=Path,
        help="a loadout.toml with the car's design for blue and orange (as RLBot reads it; the dashboard's "
        "Car design writes one). Without it the bot folder's own loadout.toml is kept",
    )
    export.set_defaults(run=_export)

    play = commands.add_parser(
        "play-match", help="play a match in Rocket League with a run's bot, through RLBot v5 (offline)"
    )
    play.add_argument("name", help="the run's name (its folder in --runs)")
    play.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the runs (default: runs)"
    )
    play.add_argument(
        "--versus",
        default="you",
        help="who plays it: you (the default), itself, psyonix:Beginner|Rookie|Pro|AllStar (Rocket League's "
        "own bot), bot:<name> (another run's bot), or an RLBot bot's folder",
    )
    play.add_argument("--size", type=int, choices=(1, 2, 3), default=1, help="cars a side (default 1)")
    play.add_argument(
        "--team", choices=("blue", "orange"), default="blue", help="your side; without you, the bot's"
    )
    play.add_argument(
        "--minutes", type=int, choices=(5, 10, 20, 0), default=5, help="how long; 0: without an end"
    )
    play.add_argument("--map", default="Stadium_P", help="the arena's file name (default Stadium_P)")
    play.add_argument(
        "--launcher", choices=("auto", "Epic", "Steam"), default="auto", help="where Rocket League is from"
    )
    play.add_argument("--bot-folder", type=Path, help="its RLBot bot's folder (default: bots/<name>)")
    play.add_argument("--server", type=Path, help="RLBot's server program (default: beside RLBot's launcher)")
    play.add_argument("--port", type=int, default=23234, help="RLBot's server's port (default 23234)")
    play.set_defaults(run=_play_match)

    pack_command = commands.add_parser(
        "pack", help="put a bot into one file, to carry on training it on another computer"
    )
    pack_command.add_argument("name", help="the bot's name (its folder in --runs)")
    pack_command.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    pack_command.add_argument(
        "--to",
        type=Path,
        help="the file to write (default: <name>-<date>-<time>.nitropack.zip in this folder; an existing "
        "file is never replaced)",
    )
    pack_command.add_argument(
        "--all-saves", action="store_true", help="every save, not only the newest (a bigger file)"
    )
    pack_command.add_argument(
        "--include-meshes",
        action="store_true",
        help="also pack the arena meshes (Rocket League's own files: for your own computers only, never "
        "to share)",
    )
    pack_command.add_argument(
        "--no-meshes",
        action="store_true",
        help="leave the arena meshes out (the default; kept for older scripts)",
    )
    pack_command.add_argument(
        "--for-others",
        action="store_true",
        help="a pack to give away: without your notes, and never with the arena files",
    )
    pack_command.set_defaults(run=_pack)

    unpack_command = commands.add_parser("unpack", help="add a bot packed with `nitro pack`")
    unpack_command.add_argument("file", type=Path, help="the .nitropack.zip file")
    unpack_command.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder that holds the bots (default: runs)"
    )
    unpack_command.add_argument("--name", default="", help="the bot's name here (default: its own)")
    unpack_command.add_argument(
        "--replace",
        action="store_true",
        help="replace a bot of that name here (it is kept in the runs folder's .replaced)",
    )
    unpack_command.set_defaults(run=_unpack)

    ab = commands.add_parser(
        "ab",
        help="compare two settings files on the same seeds",
        description="Compare two settings files on the same seeds, with a plain-English verdict that "
        "allows for the noise between seeds. On a practice task, a fresh bot is trained per seed and setting "
        "and judged by how well it does the task; with --speed, by training speed.",
    )
    ab.add_argument("a", type=Path, help="settings file A (.toml)")
    ab.add_argument("b", type=Path, help="settings file B (.toml)")
    kind = ab.add_mutually_exclusive_group(required=True)
    tasks = sorted(file.stem for file in (Path(__file__).parent / "tasks").glob("*.toml"))
    kind.add_argument("--task", choices=tasks, help="the practice task to compare on")
    kind.add_argument("--speed", action="store_true", help="compare training speed instead")
    ab.add_argument("--seeds", type=int, default=10, help="seeds per setting on a task (default: 10)")
    ab.add_argument(
        "--with-rewards",
        action="store_true",
        help="on a task: the two files' [[rewards]] replace the task's, to compare two reward designs "
        "(still judged by the task's measure)",
    )
    ab.add_argument(
        "--also-likeliest",
        action="store_true",
        help="on a task: also score each trained bot picking its likeliest action, as the RLBot bot plays; "
        "the sampled score still decides",
    )
    ab.add_argument(
        "--likeliest-decides",
        action="store_true",
        help="on a task: as --also-likeliest, but the likeliest-action score decides; written into the "
        "comparison's plan before the first run (not with --decide auc)",
    )
    ab.add_argument("--steps", type=int, help="agent steps of training per run (default: the task's)")
    ab.add_argument(
        "--checkpoints",
        type=int,
        default=0,
        metavar="K",
        help="on a task: evaluate at K evenly spaced points incl. the end (2 to 10; default 0, off); shown, "
        "decides only with --decide auc",
    )
    ab.add_argument(
        "--decide",
        choices=("final", "auc"),
        default="final",
        help="on a task: what gives the verdict, the final point (default) or the area under the curve of "
        "the --checkpoints points; auc only under a plan written before the runs",
    )
    ab.add_argument(
        "--auc-smallest",
        type=float,
        help="with --decide auc (needed there, refused otherwise): the smallest difference in the area under "
        "the curve that matters, fixed in that plan",
    )
    ab.add_argument("--repeats", type=int, default=6, help="runs per setting with --speed (default: 6)")
    ab.add_argument("--folder", type=Path, default=Path("ab"), help="folder for the results (default: ab)")
    ab.add_argument("--name", help="the comparison's name (default: <A>-vs-<B>-<task>)")
    ab.set_defaults(run=_ab)
    return parser


# What `nitro` alone says: the few commands a new user needs.
_START = """NitroLearn - train Rocket League bots. The commands to start with
(ready-made SETTINGS.toml files are in configs/presets):

  nitro dashboard                         open the app (everything below, in a window)
  nitro doctor                            check that this PC is ready
  nitro new SETTINGS.toml --name my-bot   make a bot without starting it
  nitro train SETTINGS.toml --name my-bot make a bot and train it
  nitro resume my-bot                     carry on training a bot
  nitro watch my-bot                      watch a bot play
  nitro export my-bot                     turn a bot into one RLBot can play

nitro --help lists everything."""


def _unknown_command(parser: argparse.ArgumentParser, word: str) -> str | None:
    """What to say when `word` is no command of `parser`'s; None when it is one (or an option)."""
    import difflib

    names = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    if word.startswith("-") or word in names:
        return None
    close = difflib.get_close_matches(word, names, n=1, cutoff=0.6)
    meant = f" Did you mean {close[0]}?" if close else ""
    return f"There is no command '{word}'.{meant} nitro --help lists them all."


class _Worded(_Unbroken):
    """What a command started from the window prints, without the commands to type in it (nobody types
    there)."""

    def write(self, text: str) -> int:
        from nitro.problems import without_commands

        said = without_commands(text)
        if not said and text.lstrip().startswith("WARNING"):  # a warning is never dropped without a word
            said = "WARNING: a note about a command was left out here."
        super().write(said)
        return len(text)

    def raw(self) -> Any:
        """The stream itself, for the technical text helpers need whole."""
        return self._stream


def main(argv: Sequence[str] | None = None) -> int:
    words = sys.argv[1:] if argv is None else list(argv)
    idle_threads.sleep_soon()  # before PyTorch is loaded
    if not _from_dashboard():
        return _main(words)
    out = sys.stdout if "--feed" in words else _Worded(sys.stdout)  # the feed's lines are data
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(_Worded(sys.stderr)):
        return _main(words)


def _main(words: list[str]) -> int:
    from nitro import problems
    from nitro.build_info import CoreOutOfDate, check_core
    from nitro.recordings import RecordingFetchError

    if not words:
        print(_START)
        return 0
    parser = build_parser(dashboard_only=words[0] == "dashboard")
    if (unknown := _unknown_command(parser, words[0])) is not None:
        print(unknown, file=sys.stderr)
        raise SystemExit(2)
    args = parser.parse_args(words)
    try:
        # These never use the core (rebuild makes it; the dashboard only lists and starts commands).
        # An update must also work on an old core.
        never_core = (
            _doctor,
            _fetch_meshes,
            _fetch_recordings,
            _install_rlbot,
            _check_settings,
            _surgery,
            _export,
            _rebuild,
            _dashboard,
            _update,
        )
        if args.run not in never_core:
            check_core()  # after a `git pull`, before anything runs on an old core
        code: int = args.run(args)
    except KeyboardInterrupt:  # Ctrl+C in a command (or a moment) with no ending of its own for it
        print("\nStopped.", file=sys.stderr)
        return 130
    except ConfigError as err:
        print(err, file=sys.stderr)
        return 1
    except CoreOutOfDate as err:
        print(problems.UNFINISHED if _from_dashboard() else err, file=sys.stderr)
        return 1
    except ValueError as err:
        from nitro.specialist import PackageError

        if not isinstance(err, PackageError):  # a lesson's package cannot teach: say why, plainly
            if _from_dashboard():
                return _told(err)
            raise
        print(err, file=sys.stderr)
        return 1
    except RecordingFetchError as err:
        print(
            "The recorded games this bot starts from could not be downloaded. Nothing is lost. Check the "
            "internet, then press Start again: it tries by itself."
            if _from_dashboard()
            else f"RocketSim's recordings (bundled = true) are not on this computer: {err}.",
            file=sys.stderr,
        )
        return 1
    except Exception as err:
        runs = sys.modules.get("nitro.runs")  # loaded by every command that reads a save
        if runs is not None and isinstance(err, runs.UnreadableSave):
            if _from_dashboard() and err.reader:
                print(f"{err.reader}\n", file=sys.stderr)
            print(err.in_window if _from_dashboard() else err, file=sys.stderr)
            return 1
        if _from_dashboard():
            return _told(err)
        if type(err).__name__ == "EnvError" and ("collision mesh" in str(err) or ".cmf" in str(err)):
            print(
                f"The arena files are missing or damaged: {err}\nGet them with: {COMMAND} fetch-meshes",
                file=sys.stderr,
            )
            return 1
        raise
    return code


def _told(err: Exception) -> int:
    """An error nothing else explained, in a command the window started: the technical text for the Console
    tab, then the sentence for a person."""
    import traceback

    from nitro import problems

    err_out = sys.stderr
    traceback.print_exception(err, file=err_out.raw() if isinstance(err_out, _Worded) else err_out)
    print(f"\n{problems.from_error(err).text}", file=sys.stderr)
    return 1
