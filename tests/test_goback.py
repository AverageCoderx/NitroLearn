"""Going back to an earlier save and putting the training after it back: every file kind goes
and comes back, and no crash, open file or second press at any point loses anything."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from goback_runs import (
    SAVES,
    STEPS,
    TEXT,
    TO,
    crash_at,
    exploiter,
    make,
    parts,
    refuse,
    train_on,
    tree,
    write_save,
)
from nitro import cli, goback, keeper, ladder
from nitro import exploiter_folders as ef
from nitro.dashboard import bots
from nitro.runs import RunFolder


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(goback, "_PAUSE", 0.0)
    monkeypatch.setattr(os, "fsync", lambda handle: None)  # still one of the moments a crash is tried at


def saves(root: Path) -> list[int]:
    return [int(p.name) for p in RunFolder(root).complete_checkpoints()]


def pool(root: Path) -> list[int]:
    return sorted(int(p.stem) for p in (root / "pool").glob("*.pt"))


def rows(file: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(file.open(newline="", encoding="utf-8")))


def but(files: dict[str, str], *parts: str) -> dict[str, str]:
    """The files whose names hold none of `parts`."""
    return {name: content for name, content in files.items() if not any(part in name for part in parts)}


def ids(root: Path) -> list[str]:
    return [s["id"] for s in goback.stretches(root)]


# ---------- the cut ----------
def line_by_line(data: bytes, steps: int) -> int:
    lines = data.splitlines(keepends=True)
    at = len(lines[0])
    for line in lines[1:]:
        cells = line.rstrip(b"\r\n").split(b",")
        if not line.endswith(b"\n") or (len(cells) > 1 and cells[1] and float(cells[1]) > steps):
            return at
        at += len(line)
    return at


def test_the_cut_is_where_reading_every_line_finds_it(tmp_path: Path) -> None:
    file, r = tmp_path / "metrics.csv", random.Random(3)
    for case in range(3000):
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(["iteration", "agent_steps", "x"])
        steps = 0
        for i in range(r.choice([0, 1, 2, 3, 5, 40])):
            steps += r.randint(1, 50)
            writer.writerow([i, steps, "" if r.random() < 0.3 else r.random() * 10 ** r.randint(-3, 12)])
            if r.random() < 0.05:
                out.write("\r\n")  # an empty line says nothing
        data = out.getvalue().encode()
        if steps and r.random() < 0.3:
            data = data[: -r.randint(1, 6)]
        file.write_bytes(data)
        at = r.choice([-1, 0, steps, steps + 5, r.randint(0, max(steps, 1))])
        assert goback.find_cut(file, at) == line_by_line(data, at), (case, at, data[-60:])


def test_a_log_without_step_counts_is_left_alone_and_a_broken_one_is_named(tmp_path: Path) -> None:
    file = tmp_path / "games.csv"
    file.write_text("snapshot_steps,learner_scored\r\n320,1\r\n", encoding="utf-8")
    assert goback.find_cut(file, 5) is None
    file.write_text("", encoding="utf-8")
    assert goback.find_cut(file, 5) is None
    file.write_text("agent_steps,x\r\nmany,1\r\n", encoding="utf-8")
    with pytest.raises(goback.GoBackError, match=r"games\.csv has a row whose agent_steps is not a number"):
        goback.find_cut(file, 5)
    file.write_text('name,agent_steps\r\n"a, b",3\r\n"a, b",7\r\n', encoding="utf-8")
    assert goback.find_cut(file, 5) == len('name,agent_steps\r\n"a, b",3\r\n')


def test_rows_of_other_columns_are_joined_as_a_csv_reader_reads_them(tmp_path: Path) -> None:
    r = random.Random(4)
    for case in range(300):
        names = ["reward", "a, b", "touch", "entropy", 'the "x"']
        first, second = (
            ["iteration", "agent_steps", *r.sample(names, r.randint(0, len(names)))] for _ in range(2)
        )
        logs = {}
        for name, columns, begin, end in (("now", second, 1, 9), ("tail", first, 5, 12)):
            found = [
                {c: r.choice(["", "0.5", "-1e-07", "a, b", 'say "x"', "é"]) for c in columns}
                | {"iteration": str(k), "agent_steps": str(k * 10)}
                for k in range(begin, end)
            ]
            with (tmp_path / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, columns)
                writer.writeheader()
                writer.writerows(found)
            logs[name] = found
        goback._join_log(tmp_path / "now.csv", tmp_path / "tail.csv", 40)
        expected = [row for row in logs["now"] if int(row["agent_steps"]) <= 40] + logs["tail"]
        every = {c: "" for c in [*first, *second]}
        assert rows(tmp_path / "now.csv") == [every | row for row in expected], case


# ---------- there and back ----------
def test_everything_after_the_save_goes_and_comes_back_byte_for_byte(tmp_path: Path) -> None:
    folder = make(tmp_path / "runs")
    root = folder.root
    before, every = tree(root), parts(root)
    ident = goback.go_back(root, TO)
    home = root / "set-aside" / ident
    assert parts(root) == every, "no save, past version or exploiter is gone"
    latest = folder.load_latest()
    assert latest is not None and latest["agent_steps"] == TO, "the trainer carries on from it"
    assert saves(root) == [640, 1280] and saves(home) == [1920, 2560, 3200]
    assert pool(root) == [s for s in STEPS if s <= TO] and pool(home) == [s for s in STEPS if s > TO]
    assert [e.number for e in ef.exploiters(root)] == [1, 2] and (home / "exploiters" / "3").is_dir()
    for name in ("metrics.csv", "pool/games.csv", "skills.csv"):
        assert max(int(r["agent_steps"]) for r in rows(root / name)) <= TO, name
    assert min(int(r["agent_steps"]) for r in rows(home / "metrics.csv")) > TO
    rated = json.loads((root / "strength.json").read_text())
    assert [r["agent_steps"] for r in rated["ratings"]] == [1280]
    assert [a["agent_steps"] for a in rated["anchors"]] == [640]
    assert json.loads((root / "weakness.json").read_text()) == [{"agent_steps": 640}]
    assert len(json.loads((root / "gauntlet.json").read_text())) == 1
    for name in ("wandb_run.json", "report.html", "exploiters/next.json"):
        assert not (root / name).exists() and (home / name).is_file(), name
    assert (root / "checkpoints" / f"{TO:012d}" / "kept").is_file(), "or it would be pruned later"
    assert not (root / goback.JOURNAL).exists() and not (root / "running.json").exists()
    assert "Went back to the save at 1,280" in folder.log.read_text(encoding="utf-8")
    (one,) = goback.stretches(root)
    assert (one["to"], one["from"], one["saves"], one["can"]) == (1280, 3200, 3, True)

    assert goback.put_back(root, ident) == "", "nothing was trained since: nothing else is set aside"
    assert tree(root) == before and parts(root) == every
    assert goback.stretches(root) == [] and not (root / "set-aside").exists()


def test_set_aside_training_reads_as_a_bot_of_its_own(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    ident = goback.go_back(root, TO)
    aside = RunFolder(tmp_path / "runs" / f"Buzz/set-aside/{ident}")
    state = aside.load_latest()
    assert (
        state is not None and state["agent_steps"] == 3200 and aside.load_settings(state).ppo.entropy == 0.01
    )


def test_the_histories_lose_the_changes_made_at_the_save_or_later(tmp_path: Path) -> None:
    from nitro import settings_history

    root = make(tmp_path / "runs").root
    ident = goback.go_back(root, TO)
    assert [e["steps"] for e in settings_history.read(root)] == [640], "1280: a change for what came after"
    goback.put_back(root, ident)
    assert [e["steps"] for e in settings_history.read(root)] == [640, 1280, 2560]


# ---------- the PC goes off ----------
def every_crash(tmp_path: Path, ready: Path, act: Any, check: Any) -> int:
    """Runs `act(root)` on a copy of the bot `ready` with the PC going off before each thing it does to the
    disk in turn, then starts again as the next press does, and has `check(root)` look at what is there."""
    count = 0
    while True:
        count += 1
        shutil.rmtree(tmp_path / "work", ignore_errors=True)
        root = Path(shutil.copytree(ready, tmp_path / "work" / ready.name))
        finished = False
        with crash_at(count, root):
            act(root)
            finished = True
        if finished:
            return count - 1
        goback.finish(root)
        assert not (root / goback.JOURNAL).exists()
        check(root)


def test_a_crash_at_any_moment_of_going_back_leaves_it_undone_or_finishes_it(tmp_path: Path) -> None:
    ready = make(tmp_path / "runs").root
    before, every = tree(ready), parts(ready)
    done = Path(shutil.copytree(ready, tmp_path / "done" / "Buzz"))
    goback.go_back(done, TO)
    after = tree(done)
    seen = set()

    def check(root: Path) -> None:
        got = tree(root)
        assert got in (before, after) and parts(root) == every
        assert len(ids(root)) == (got == after), "listed exactly when it went"
        seen.add(got == after)
        if got == before:  # and it goes the next time
            goback.go_back(root, TO)
        assert tree(root) == after and parts(root) == every
        goback.put_back(root, ids(root)[0])
        assert tree(root) == before and parts(root) == every

    assert every_crash(tmp_path, ready, lambda root: goback.go_back(root, TO), check) > 60
    assert seen == {True, False}


def test_a_crash_at_any_moment_of_putting_back_loses_nothing(tmp_path: Path) -> None:
    ready = make(tmp_path / "runs").root
    before, every = tree(ready), parts(ready)
    ident = goback.go_back(ready, TO)

    def check(root: Path) -> None:
        assert parts(root) == every
        if ident in ids(root):
            goback.put_back(root, ident)
        assert tree(root) == before and parts(root) == every and ids(root) == []

    assert every_crash(tmp_path, ready, lambda root: goback.put_back(root, ident), check) > 40


def test_a_crash_at_any_moment_of_a_swap_loses_neither_training(tmp_path: Path) -> None:
    ready = make(tmp_path / "runs").root
    old = tree(ready)
    first = goback.go_back(ready, TO)
    folder = RunFolder(ready)
    write_save(folder, 1600)
    train_on(folder, TO, 1600, ("bonus", "reward"))  # a reward was added: other columns
    (ready / "settings.toml").write_text(TEXT.replace("10.0", "20.0"), encoding="utf-8")
    (ready / "pool" / f"{1600:012d}.pt").write_bytes(b"new")
    new, every = tree(ready), parts(ready)

    def check(root: Path) -> None:
        assert parts(root) == every
        if first in ids(root):
            goback.put_back(root, first)
        assert parts(root) == every and (ids(root) != [])
        assert but(tree(root), "metrics.csv", "/kept") == but(old, "metrics.csv")
        assert [r["reward"] for r in rows(root / "metrics.csv")] == [str(s * 0.5) for s in STEPS]
        (second,) = ids(root)
        goback.put_back(root, second)
        assert but(tree(root), "metrics.csv", "/kept") == but(new, "metrics.csv", "/kept")
        assert [r["reward"] for r in rows(root / "metrics.csv")] == [str(s * 0.5) for s in STEPS[:5]]
        assert [r["bonus"] for r in rows(root / "metrics.csv")] == [""] * 4 + ["400.0"]

    assert every_crash(tmp_path, ready, lambda root: goback.put_back(root, first), check) > 100


# ---------- a file is open in another program ----------
@pytest.mark.parametrize("part", [f"checkpoints/{3200:012d}", f"pool/{2240:012d}.pt", "exploiters/3"])
def test_a_folder_that_will_not_move_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    root = make(tmp_path / "runs").root
    before, every = tree(root), parts(root)
    with monkeypatch.context() as patch:
        refuse(patch, part)
        with pytest.raises(goback.GoBackError, match="could not be moved") as said:
            goback.go_back(root, TO)
    assert part.split("/")[1] in str(said.value) and "Nothing was changed" in str(said.value)
    assert tree(root) == before and parts(root) == every and ids(root) == []
    assert not (root / goback.JOURNAL).exists() and not (root / "set-aside").exists()

    ident = goback.go_back(root, TO)
    after = tree(root)
    write_save(RunFolder(root), 1600)
    train_on(RunFolder(root), TO, 1600)
    later, every = tree(root), parts(root)
    with monkeypatch.context() as patch:
        refuse(patch, f"set-aside/{ident}/{part}")
        with pytest.raises(goback.GoBackError, match="Nothing was changed"):
            goback.put_back(root, ident)
    assert tree(root) == later and parts(root) == every and ids(root) == [ident], (
        "what came since is back too"
    )
    goback.put_back(root, ident)
    assert but(tree(root), "/kept") == before and len(ids(root)) == 1 and after != before


def test_a_file_that_another_program_holds_is_refused_before_anything_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make(tmp_path / "runs").root
    before = tree(root)
    real = Path.open

    def held(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name == "metrics.csv" and "+" in mode:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", held)
    with pytest.raises(goback.GoBackError, match=r"metrics\.csv cannot be written.*close the program"):
        goback.go_back(root, TO)
    assert tree(root) == before and not (root / "set-aside").exists()


def test_a_file_opened_half_way_leaves_the_rest_to_be_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make(tmp_path / "runs").root
    every = parts(root)
    with monkeypatch.context() as patch:

        def held(path: Any, size: int) -> None:
            raise PermissionError(13, "in use", str(path))

        patch.setattr(os, "truncate", held)
        with pytest.raises(goback.GoBackError, match=r"metrics\.csv could not be written.*press Finish"):
            goback.go_back(root, TO)
    assert goback.unfinished(root).startswith("Going back to its save at 1.3K steps was cut short")
    assert parts(root) == every and not (root / "running.json").exists()
    assert goback.finish(root).endswith("finished now") and goback.finish(root) == ""
    goback.put_back(root, ids(root)[0])
    assert saves(root) == list(SAVES)


def test_a_full_disk_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path / "runs").root
    before = tree(root)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(10, 9, 1))  # type: ignore[attr-defined]
    with pytest.raises(goback.GoBackError, match="needs about 64 MB free"):
        goback.go_back(root, TO)
    assert tree(root) == before


# ---------- two at once ----------
def test_a_second_press_or_a_start_meanwhile_is_refused_and_never_joins_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make(tmp_path / "runs").root
    before = tree(root)
    said: list[str] = []
    real = goback._move

    def busy(*args: Any, **kwargs: Any) -> None:
        if len(said) < 5 and (root / goback.JOURNAL).exists():
            said.append("")
            for act in (lambda: goback.go_back(root, 640), lambda: goback.finish(root)):
                with pytest.raises(goback.GoBackError) as err:
                    act()
                said.append(str(err.value))
            assert bots.summary(RunFolder(root))["status"] == "stopped", "it does not train"
            assert cli.main(["resume", "Buzz", "--runs", str(root.parent)]) == 1
            said.append(capsys.readouterr().err)
        real(*args, **kwargs)

    monkeypatch.setattr(goback, "_move", busy)
    ident = goback.go_back(root, TO)
    assert len(said) >= 4 and all("just now: wait a moment" in line for line in said if line)
    assert saves(root) == [640, 1280] and ids(root) == [ident]
    monkeypatch.undo()
    goback.put_back(root, ident)
    assert tree(root) == before


def test_of_many_presses_at_once_over_a_leftover_lock_one_goes_on(tmp_path: Path) -> None:
    for turn in range(12):
        root = make(tmp_path / str(turn) / "runs").root
        every = parts(root)
        (root / "running.json").write_text(json.dumps({"pid": 0, "command": ["resume"]}), encoding="utf-8")
        gate, went, said = threading.Barrier(6), [], []

        def press(root: Path = root, gate: threading.Barrier = gate) -> None:
            gate.wait()
            try:
                went.append(goback.go_back(root, TO))  # noqa: B023
            except goback.GoBackError as err:
                said.append(str(err))  # noqa: B023

        threads = [threading.Thread(target=press) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(went) == 1 and len(said) == 5, (went, said)
        assert parts(root) == every and ids(root) == went and not (root / "running.json").exists()


def test_a_lock_left_behind_is_taken_by_one_of_two_that_saw_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second had read the leftover file before the first replaced it by its own."""
    folder = make(tmp_path / "runs")
    marker = folder.root / "running.json"
    marker.write_text(json.dumps({"pid": 0}), encoding="utf-8")
    real, inner = bots.running, []

    def running(asked: RunFolder) -> dict[str, Any] | None:
        found = real(asked)
        if not inner:
            inner.append(True)
            assert bots.claim(folder, {"pid": os.getpid(), "command": ["resume"]})
        return found

    monkeypatch.setattr(bots, "running", running)
    assert not bots.claim(folder, {"pid": os.getpid(), "command": ["saves"]})
    assert json.loads(marker.read_text())["command"] == ["resume"], "the first one's lock stays"
    assert [p.name for p in folder.root.glob("running*")] == ["running.json"]


def test_a_lock_taken_away_as_the_pc_went_off_does_not_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make(tmp_path / "runs")
    gone, busy = (folder.root / f"running.json.{pid}-1" for pid in (2**22 + 1, os.getpid()))
    gone.write_text("{}")
    busy.write_text("{}")  # another one is at it this moment, and will look at its file
    goback.go_back(folder.root, TO)
    assert not gone.exists() and busy.exists()


def test_a_lock_that_cannot_be_written_is_said_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make(tmp_path / "runs").root
    before, tries = tree(root), []

    def busy(folder: RunFolder, info: dict[str, Any]) -> bool:
        tries.append(1)
        if len(tries) < wait:
            raise PermissionError(13, "Access is denied", "running.json")
        return real(folder, info)

    real, wait = bots.claim, 999
    monkeypatch.setattr(bots, "claim", busy)
    with pytest.raises(goback.GoBackError, match=r"running\.json cannot be written \(Access is denied\)"):
        goback.go_back(root, TO)
    assert tree(root) == before
    wait = len(tries) + 4  # free again after a moment
    assert goback.go_back(root, TO)


def test_a_start_that_loaded_a_save_gone_since_does_not_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make(tmp_path / "runs")
    real = RunFolder.load_latest

    def slow(self: RunFolder, *args: Any, **kwargs: Any) -> Any:
        state = real(self, *args, **kwargs)
        goback.go_back(folder.root, TO)  # the dashboard, while the trainer was loading
        return state

    monkeypatch.setattr(RunFolder, "load_latest", slow)
    monkeypatch.setattr(cli, "_run_until_stopped", lambda *a, **k: pytest.fail("it trained"))
    assert cli.main(["resume", "Buzz", "--runs", str(folder.root.parent)]) == 1
    assert "went to another save while it was starting. Start it again" in capsys.readouterr().err
    assert not (folder.root / "running.json").exists() and saves(folder.root) == [640, 1280]


def test_starting_it_finishes_what_was_cut_short_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make(tmp_path / "runs")
    root = folder.root
    with crash_at(75, root) as done:
        goback.go_back(root, TO)
    assert (root / goback.JOURNAL).exists() and len(done) == 75, "past the point of no return"
    trained = []
    monkeypatch.setattr(
        cli,
        "_run_until_stopped",
        lambda config, folder, state, *a, **k: trained.append(state["agent_steps"]) or 0,
    )
    assert cli.main(["resume", "Buzz", "--runs", str(root.parent)]) == 0
    assert trained == [TO] and "was cut short: finished now." in capsys.readouterr().out
    assert saves(root) == [640, 1280] and len(ids(root)) == 1


# ---------- training on, and swapping back and forth ----------
def test_both_trainings_can_be_swapped_with_the_save_kept_until_the_last_is_back(tmp_path: Path) -> None:
    """Review finding 2: putting one back used to let the save go that the other one follows on from."""
    folder = make(tmp_path / "runs")
    root = folder.root
    before = tree(root)
    kept = root / "checkpoints" / f"{TO:012d}" / "kept"
    first = goback.go_back(root, TO)
    write_save(folder, 1600)
    train_on(folder, TO, 1600)
    newer = tree(root)
    second = goback.put_back(root, first)
    assert second and ids(root) == [second] and kept.is_file(), "the other one still follows on from it"
    folder.save_checkpoint({"agent_steps": 3520}, 3520, keep=1, milestone_steps=0)  # prunes all it may
    assert saves(root) == [1280, 3520]
    goback.go_back(root, 1280, "today")
    goback.put_back(root, second)
    assert saves(root) == [1280, 1600] and tree(root)["settings.toml"] == newer["settings.toml"]
    third = ids(root)[0]
    goback.put_back(root, third)
    assert saves(root) == [1280, 3520]
    assert tree(root)["metrics.csv"] == before["metrics.csv"]

    again = make(tmp_path / "again" / "runs").root
    goback.put_back(again, goback.go_back(again, TO))
    assert not (again / "checkpoints" / f"{TO:012d}" / "kept").exists(), "nothing else holds it: let go"


def test_a_save_kept_for_another_reason_stays_kept(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    kept = root / "checkpoints" / f"{TO:012d}" / "kept"
    kept.write_text("a strength anchor\n", encoding="utf-8")
    goback.put_back(root, goback.go_back(root, TO))
    assert kept.read_text(encoding="utf-8") == "a strength anchor\n"


def test_exploiters_come_back_as_they_were_in_each_training(tmp_path: Path) -> None:
    """Review finding 3: one beaten only in the new training read as beaten in the old one too."""
    folder = make(tmp_path / "runs")
    root = folder.root
    infos = {e.number: e for e in ef.exploiters(root)}
    first = goback.go_back(root, TO)
    assert [e.number for e in ef.unretire_after(root, TO)] == [1], "as the trainer does when it starts"
    ef.write_info(replace(infos[2], retired=ef.Retired(1600, 10, 9, 0.5, 1.0)))
    exploiter(root, 3, TO)  # begun at that very save, on the way to the new training
    ef.write_next(root, 2560)
    write_save(folder, 1600)
    train_on(folder, TO, 1600)
    second = goback.put_back(root, first)
    now = {e.number: e for e in ef.exploiters(root)}
    assert {n: (e.paused_at, e.retired and e.retired.at) for n, e in now.items()} == {
        1: (640, 2560), 2: (1280, None), 3: (2560, None)
    }  # fmt: skip
    assert ef.read_next(root) == 3840
    goback.put_back(root, second)
    now = {e.number: e for e in ef.exploiters(root)}
    assert {n: (e.paused_at, e.retired and e.retired.at) for n, e in now.items()} == {
        1: (640, None), 2: (1280, 1600), 3: (1280, None)
    }  # fmt: skip
    assert ef.read_next(root) == 2560


def test_going_back_further_must_be_put_back_first_however_often_it_was_swapped(tmp_path: Path) -> None:
    folder = make(tmp_path / "runs")
    root = folder.root
    before = tree(root)
    late = goback.go_back(root, 1920)
    deep = goback.go_back(root, 640)
    assert {s["id"]: s["can"] for s in goback.stretches(root)} == {late: False, deep: True}
    write_save(folder, 1920)  # new training with a save at the same steps: not the one `late` follows on from
    train_on(folder, 640, 1920)
    with pytest.raises(goback.GoBackError, match=r"First put back the training from 640 to .* \(set aside "):
        goback.put_back(root, late)
    new = goback.put_back(root, deep)
    assert {s["id"]: s["can"] for s in goback.stretches(root)} == {late: True, new: True}
    shutil.copytree(root, tmp_path / "copy" / "Buzz")
    goback.put_back(root, late)
    assert but(tree(root), "/kept") == before
    copy = tmp_path / "copy" / "Buzz"
    goback.put_back(copy, new)
    (deep_again,) = [s["id"] for s in goback.stretches(copy) if s["to"] == 640]
    shutil.rmtree(copy / "set-aside" / deep_again)  # deleted by hand
    (left,) = goback.stretches(copy)
    assert left["id"] == late and not left["can"] and "is not there any more" in left["why"]


def test_the_history_deleted_by_hand_is_told_again_by_the_set_aside_folders(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    before = tree(root)
    late = goback.go_back(root, 1920)
    time.sleep(0.01)
    deep = goback.go_back(root, 640)
    (root / goback.HISTORY).unlink()
    assert {s["id"]: s["can"] for s in goback.stretches(root)} == {late: False, deep: True}
    goback.put_back(root, deep)
    goback.put_back(root, late)
    assert but(tree(root), "/kept") == before


def test_files_changed_while_nothing_was_trained_are_kept_beside(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    before = tree(root)
    ident = goback.go_back(root, TO)
    changed = TEXT.replace("entropy = 0.01", "entropy = 0.5")
    (root / "settings.toml").write_text(changed, encoding="utf-8")
    (root / "wandb_run.json").write_text("new", encoding="utf-8")
    plan = goback.put_back_plan(root, ident)
    assert plan["settings_change"] and plan["since"] == 0 and plan["saves"] == 3
    assert goback.put_back(root, ident) == ""
    assert tree(root) == before
    (kept,) = (root / "set-aside").iterdir()
    assert (
        kept.name.startswith("replaced-") and (kept / "settings.toml").read_text(encoding="utf-8") == changed
    )
    assert sorted(p.name for p in kept.iterdir()) == ["settings.toml", "wandb_run.json"]


def test_a_folder_that_holds_a_moved_file_is_never_deleted(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    ident = goback.go_back(root, TO)
    home = root / "set-aside" / ident
    partial = home.with_name(f"{ident}.partial")
    home.rename(partial)
    goback._tidy(root)
    assert saves(partial) == [1920, 2560, 3200]
    partial.rename(home)
    for path in home.rglob("*.pt"):  # any moved file counts, not saves only
        path.unlink()
    for name in ("exploiters/3", "report.html"):
        goback._delete(home)
        assert (home / name).exists()
    record = json.loads((home / goback.RECORD).read_text())
    for name in [*record["moves"], *record["files"]]:
        if (home / name).is_dir():
            shutil.rmtree(home / name)
        else:
            (home / name).unlink(missing_ok=True)
    goback._delete(home)
    assert not home.exists(), "copies only: nothing to keep"


def test_what_a_person_put_in_a_set_aside_folder_is_never_deleted(tmp_path: Path) -> None:
    """The list opens the folder, and it works as a bot of its own: games recorded with it, notes, a copy of a
    save, even beside the files going back wrote and named like them."""
    root = make(tmp_path / "runs").root
    before, every = tree(root), parts(root)
    home = root / "set-aside" / goback.go_back(root, TO)
    mine = ["my notes.txt", "recordings/best game.rlpr", "lessons/3200/a.npz", "copy of save/state.pt",
            "copy of save/policy.onnx", "pool/why.txt", "checkpoints/read me.txt", "skills_mine.csv",
            "exploiter-records/mine.json", f"checkpoints/{3200:012d}/note.txt"]  # fmt: skip
    for name in mine:
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(f"mine: {name}", encoding="utf-8")
    goback.put_back(root, home.name)
    assert ids(root) == [], "its training is back"
    *left, inside = mine
    assert (root / inside).read_text(encoding="utf-8") == f"mine: {inside}", "it went back with its save"
    files = {p.relative_to(home).as_posix(): p.read_text() for p in home.rglob("*") if p.is_file()}
    assert files == {name: f"mine: {name}" for name in left}, "and nothing going back wrote is left"
    (root / inside).unlink()
    assert tree(root) == before
    goback.go_back(root, TO)  # each going back tidies up what a crash left
    assert all((home / name).is_file() for name in left)
    assert [p for p in parts(root) if p not in every] == [
        hashlib.sha256((home / "copy of save" / "state.pt").read_bytes()).hexdigest()
    ]


def test_a_copy_open_in_another_program_is_taken_away_the_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its training is back already: that copy is neither offered again nor in the way."""
    root = make(tmp_path / "runs").root
    before = tree(root)
    home = root / "set-aside" / goback.go_back(root, TO)
    real = Path.unlink

    def held(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == home / "metrics.csv":
            raise PermissionError(13, "The process cannot access the file", str(self))
        real(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", held)
        assert goback.put_back(root, home.name) == ""
    assert tree(root) == before and ids(root) == []
    assert sorted(p.name for p in home.rglob("*") if p.is_file()) == ["metrics.csv", goback.RECORD]
    ident = goback.go_back(root, TO)
    assert not home.exists() and ids(root) == [ident]
    goback.put_back(root, ident)
    assert tree(root) == before


def test_what_was_deleted_from_a_set_aside_folder_does_not_hold_back_the_rest(tmp_path: Path) -> None:
    """Deleting one save there for its space used to have Put it back refused for good; a deleted copy would
    have left the job half done for good."""
    ready = make(tmp_path / "runs").root
    before, every = tree(ready), parts(ready)
    ident = goback.go_back(ready, TO)
    home = ready / "set-aside" / ident
    record = json.loads((home / goback.RECORD).read_text())
    said = {}
    single = [*record["moves"], *record["cuts"], *record["copied"], *record["files"]]
    newest = [f"checkpoints/{s:012d}" for s in (3200, 2560)]
    for turn, names in enumerate([*([name] for name in single), newest]):
        root = Path(shutil.copytree(ready, tmp_path / str(turn) / "Buzz"))
        for name in names:
            path = root / "set-aside" / ident / name
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        (row,), plan = goback.stretches(root), goback.put_back_plan(root, ident)
        assert row["can"] and (row["from"], row["saves"]) == (plan["from"], plan["saves"])
        said[names[0]] = plan["deleted"]
        left = parts(root)
        assert goback.put_back(root, ident) == ""
        assert parts(root) == left and ids(root) == [] and not (root / "set-aside").exists()
        gone = {name for name in before if any(name == n or name.startswith(f"{n}/") for n in names)}
        now = tree(root)
        assert {name for name in before if now.get(name) != before[name]} <= gone, names
        assert saves(root)[-1] == plan["from"]
    assert said["pool/000000002240.pt"] == ["1 past version"] and said["exploiters/3"] == ["1 exploiter"]
    assert said[newest[1]] == ["1 save"] and said[newest[0]] == ["2 saves"], "told before, in the dialog"
    assert said["metrics.csv"] == ["metrics.csv"] and said["run.json"] == []
    assert plan["from"] == 1920 and "up to 1,920" in RunFolder(root).log.read_text(encoding="utf-8")

    shutil.rmtree(home / "checkpoints")
    (row,) = goback.stretches(ready)
    assert not row["can"] and row["why"] == "Its saves are not in its set-aside folder any more"
    with pytest.raises(goback.GoBackError, match="not in its set-aside folder"):
        goback.put_back(ready, ident)
    assert saves(ready) == [640, 1280] and len(every) > len(parts(ready))


def test_a_persons_file_in_a_folder_a_crash_left_stays(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    before, count = tree(root), 0
    while not (root / goback.JOURNAL).exists():  # every moment before the point of no return: copies only
        count += 1
        assert tree(root) == before
        with crash_at(count, root):
            goback.go_back(root, TO)
        for left in (root / "set-aside").glob("*.partial"):
            (left / "mine.txt").write_text("mine")
            goback._tidy(root)
            assert [p.name for p in left.rglob("*")] == ["mine.txt"]
            shutil.rmtree(root / "set-aside")
    assert count > 30


# ---------- refusals ----------
def test_it_is_refused_in_plain_words_while_the_bot_is_used_elsewhere(tmp_path: Path) -> None:
    folder = make(tmp_path / "runs")
    root = folder.root
    before = tree(root)

    def refused(match: str, to: int = TO) -> None:
        with pytest.raises(goback.GoBackError, match=match):
            goback.go_back(root, to)
        with pytest.raises(goback.GoBackError):
            goback.plan(root, to)

    refused("is at that save already", 3200)
    refused("no save at 999 steps", 999)
    (root / "running.json").write_text(json.dumps({"pid": os.getpid(), "command": ["resume"]}))
    refused("is training: stop it first")
    (root / "running.json").unlink()
    (root / keeper.KEEPER).write_text(json.dumps({"pid": os.getpid()}))
    refused("auto restart")
    (root / keeper.KEEPER).unlink()
    note = root / "checkpoints" / f"{3200:012d}" / "copy_so_far.json"
    note.write_text(json.dumps({"learned": 1, "limit": 2}))
    refused("still learning from replays")
    note.unlink()
    (root / "exploiters" / "2" / "exploiter.json").write_text("{", encoding="utf-8")
    refused("cannot be read")
    shutil.rmtree(root / "exploiters")
    (root / "checkpoints" / f"{TO:012d}" / "state.pt").write_bytes(b"cut short")
    refused("is damaged or cut short. Pick another one")
    assert set(tree(root)) == {k for k in before if not k.startswith("exploiters/")}


def test_saves_on_another_drive_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path / "runs").root
    real = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        found = real(self, *args, **kwargs)
        if self.name != "checkpoints":
            return found
        return os.stat_result([found.st_mode, found.st_ino, found.st_dev + 1, *found[3:10]])

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(goback.GoBackError, match="is on another drive"):
        goback.go_back(root, TO)


def test_an_old_bots_log_without_step_counts_stays_as_it_is(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    (root / "pool" / "games.csv").write_text("snapshot_steps,learner_scored\r\n320,1\r\n", encoding="utf-8")
    before = tree(root)
    ident = goback.go_back(root, TO)
    assert tree(root)["pool/games.csv"] == before["pool/games.csv"]
    goback.put_back(root, ident)
    assert tree(root) == before


# ---------- the ladder ----------
def test_the_ladders_entries_go_with_their_saves(tmp_path: Path) -> None:
    root = make(tmp_path / "runs").root
    file = root.parent / ladder.FILE
    entries = [
        ladder.Entry("chaser", "scripted", script="chaser"),
        ladder.Entry("Buzz@640", "save", run="Buzz", steps=640),
        ladder.Entry("Buzz@3.2k", "save", run="Buzz", steps=3200),
        ladder.Entry("Other@3.2k", "save", run="Other", steps=3200),
    ]
    match = ladder.Match("Buzz@3.2k", "chaser", 5, 1, 0, 7)
    ladder.write(file, ladder.Ladder(list(entries), [match]))
    before = file.read_bytes()
    ident = goback.go_back(root, TO)
    table = ladder.read(file)
    assert [e.run for e in table.entries] == ["", "Buzz", f"Buzz/set-aside/{ident}", "Other"]
    assert table.matches == [match]
    assert (root.parent / table.entries[2].run / "checkpoints" / f"{3200:012d}" / "state.pt").is_file()
    goback.put_back(root, ident)
    assert file.read_bytes() == before


def test_a_ladder_being_played_meanwhile_does_not_undo_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`nitro ladder play` in a window of its own, which writes the whole ladder after every match."""
    root = make(tmp_path / "runs").root
    file = root.parent / ladder.FILE
    entries = [
        ladder.Entry("chaser", "scripted", script="chaser"),
        ladder.Entry("Buzz@3.2k", "save", run="Buzz", steps=3200, team_size=1),
    ]
    ladder.write(file, ladder.Ladder(entries, []))
    went: list[str] = []

    def play(a: ladder.Entry, b: ladder.Entry, games: int, seed: int) -> tuple[int, int, int]:
        went.append(goback.go_back(root, TO) if not went else "")
        return 5, 1, 0

    monkeypatch.setattr(ladder, "simulator", lambda *args: (play, lambda a, b: None))
    command = ["ladder", "play", "--runs", str(root.parent), "--matches", "2", "--games", "16"]
    assert cli.main(command) == 0
    table = ladder.read(file)
    assert [e.run for e in table.entries] == ["", f"Buzz/set-aside/{went[0]}"] and len(table.matches) == 2
