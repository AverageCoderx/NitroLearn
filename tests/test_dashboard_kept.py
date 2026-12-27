"""What the dashboard keeps of its bots, in memory and between two starts (`kept`, `row_index`): the same
answers as reading every file anew, whatever happened to the files or to what was kept meanwhile."""

from __future__ import annotations

import math
import os
import random
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from browser import open_bot, open_chromium, playwright_or_skip
from nitro import _core, decline, specialist, strength
from nitro.dashboard import (
    bots,
    changes,
    charts,
    lesson_tab,
    row_index,
    tools,
    watchouts,
)
from nitro.dashboard.api import Api
from nitro.runs import RunFolder
from test_dashboard import ROOT, make_bot
from test_dashboard_bot import opened
from test_lessons import checked, make_package

KINDS = ("paid_abs", "paid", "fired", "weight")
COLUMNS = ["agent_steps", "iteration", "steps_per_second", "reward_per_step", "touches_per_minute"]
COLUMNS += [f"{kind}_{name}" for name in ("goal", "touch") for kind in KINDS]
COLUMNS += ["policy_loss", "kickoff_touch_s_back"]


@pytest.fixture(autouse=True)
def a_new_start(monkeypatch: pytest.MonkeyPatch) -> None:
    new_start(monkeypatch)
    monkeypatch.setattr(row_index, "FROM", 20_000)


def new_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """As after a start of the dashboard: nothing in memory."""
    for module, names in {
        bots: ("_CACHE", "_FACTS", "_SAVES", "_SETTINGS"),
        changes: ("_CACHE",),
        charts: ("_SERIES",),
    }.items():
        for name in names:
            monkeypatch.setattr(module, name, {})
    monkeypatch.setattr(bots, "_PARSED", None)


def rows(count: int, first: int = 0, seed: int = 0, end: str = "\n") -> str:
    pick = random.Random(seed)
    out = []
    for i in range(first + 1, first + count + 1):
        cells = [str(i * 1000), str(i), str(41000 + i % 7), repr(i / 100), repr(i % 9 / 7)]
        cells += ["" if pick.random() < 0.1 else repr(round(pick.random(), 6)) for _ in COLUMNS[5:]]
        if pick.random() < 0.01:
            cells = cells[:4]  # a damaged row
        elif pick.random() < 0.01:
            cells[6] = '"0.5"'
        out.append(",".join(cells) + end)
    return "".join(out)


HEADER = ",".join(COLUMNS) + "\n"


@pytest.fixture
def bot(tmp_path: Path) -> RunFolder:
    folder = make_bot(tmp_path / "runs", "long")
    (tmp_path / "runs" / ".dashboard").mkdir()
    folder.metrics.write_text(HEADER + rows(2500), encoding="utf-8")
    return folder


def read(folder: RunFolder) -> dict[str, Any]:
    m = bots.metrics(folder)
    held = m.rows_from(0)
    every = m.values(m.header, list(range(m.count)), every=True)
    return {
        "header": m.header,
        "count": m.count,
        "last": m.last,
        "places": (m.starts.tolist(), m.ends.tolist(), m.offset),
        "rows": (m.stride, m.tail_first, m.thin_rows, held),
        "thinned": m.values(m.header, m.thin_rows),
        "every": every,
    }


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The byte each pass over a metrics file began at."""
    begun: list[int] = []
    real = _core.csv_rows

    def counted(file: Path, start: int, width: int) -> Any:
        begun.append(start)
        return real(file, start, width)

    monkeypatch.setattr(_core, "csv_rows", counted)
    return begun


def cut(file: Path, share: float) -> None:
    """Cuts the file after a whole row about `share` of the way."""
    data = file.read_bytes()
    os.truncate(file, data.rfind(b"\n", 0, int(len(data) * share)) + 1)


def add(file: Path, text: str) -> None:
    with file.open("a", encoding="utf-8", newline="") as out:
        out.write(text)


def cut_and_other_rows(file: Path) -> None:
    size = file.stat().st_size
    cut(file, 0.5)
    add(file, rows(2000, first=1300, seed=5))
    assert file.stat().st_size > size


def another_of_the_same_size(file: Path) -> None:
    data = file.read_bytes()
    file.with_name("new").write_bytes(data.translate(bytes.maketrans(b"123456789", b"234567891")))
    file.with_name("new").replace(file)


def columns_changed(file: Path) -> None:
    text = file.read_text(encoding="utf-8")
    file.write_text(text.replace("policy_loss", "value_loss_", 1), encoding="utf-8")


def every_other_row(file: Path) -> None:
    lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
    file.write_text("".join([lines[0], *lines[1::2]]), encoding="utf-8")


CHANGES: dict[str, tuple[Callable[[Path], object], str]] = {
    # what happens to the file, and where reading goes on: from where it was left, within, or from the start
    "nothing": (lambda file: None, "end"),
    "grown": (lambda file: add(file, rows(300, first=2500, seed=1)), "end"),
    "a row half written": (lambda file: add(file, "2501000,2501,41"), "end"),
    "written over with the same": (lambda file: file.write_bytes(file.read_bytes()), "end"),
    "copied anew": (lambda file: shutil.copy(file, file.with_name("n")).replace(file), "end"),
    "cut back": (lambda file: cut(file, 0.8), "within"),
    "cut inside a row": (lambda file: os.truncate(file, file.stat().st_size - 7), "within"),
    "cut back and trained on past its old end": (cut_and_other_rows, "within"),
    "another file of the same size": (another_of_the_same_size, "start"),
    "other columns": (columns_changed, "start"),
    "every other row dropped": (every_other_row, "start"),
    "only its header left": (lambda file: file.write_text(HEADER, encoding="utf-8"), "start"),
    "emptied": (lambda file: file.write_bytes(b""), ""),
}


@pytest.mark.parametrize("restarted", [True, False], ids=["after a new start", "in the open window"])
@pytest.mark.parametrize("change", CHANGES)
def test_a_long_file_is_read_as_if_anew_whatever_happened_to_it(
    bot: RunFolder, monkeypatch: pytest.MonkeyPatch, scans: list[int], change: str, restarted: bool
) -> None:
    before = read(bot)
    happens, goes_on = CHANGES[change]
    happens(bot.metrics)
    if restarted:
        new_start(monkeypatch)
    scans.clear()
    found = read(bot)
    begun = scans[0] if scans else None
    new_start(monkeypatch)
    shutil.rmtree(bot.root.parent / ".dashboard")
    fresh = read(bot)
    if not restarted and goes_on == "end":  # the newest rows kept follow the file as it grows, as before
        for one in (found, fresh):
            one.pop("rows")
    assert found == fresh
    end = before["places"][2]
    if goes_on == "end":
        assert begun in (None, end)  # None: the open window saw the file unchanged
    elif goes_on == "within":
        assert begun is not None and 0.4 * end < begun < end
    elif goes_on:
        assert begun == bots.metrics(bot).starts[0] if bots.metrics(bot).count else begun is not None


DAMAGE: dict[str, Callable[[Path], object]] = {
    "half written": lambda kept: os.truncate(kept, kept.stat().st_size // 2),
    "cut in its first line": lambda kept: os.truncate(kept, 30),
    "emptied": lambda kept: os.truncate(kept, 0),
    "a changed byte": lambda kept: kept.write_bytes(
        (data := kept.read_bytes())[:-900] + b"\x07" + data[-899:]
    ),
    "something else": lambda kept: kept.write_bytes(b"\x00\xff" * 5000),
    "deleted": lambda kept: kept.unlink(),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_what_was_kept_may_be_damaged_or_deleted(
    bot: RunFolder, monkeypatch: pytest.MonkeyPatch, scans: list[int], damage: str
) -> None:
    before = read(bot)
    kept = bot.root.parent / ".dashboard" / "rows" / "long.kept"
    DAMAGE[damage](kept)
    new_start(monkeypatch)
    scans.clear()
    assert read(bot) == before
    assert scans == [len(HEADER)]
    new_start(monkeypatch)
    assert read(bot) == before and scans[-1] == before["places"][2]  # kept again


def test_another_bots_rows_are_never_taken(
    bot: RunFolder, monkeypatch: pytest.MonkeyPatch, scans: list[int]
) -> None:
    other = make_bot(bot.root.parent, "other")
    other.metrics.write_text(HEADER + rows(2500, seed=9), encoding="utf-8")
    read(bot)
    alone = read(other)
    kept = bot.root.parent / ".dashboard" / "rows"
    shutil.copy(kept / "long.kept", kept / "other.kept")
    new_start(monkeypatch)
    scans.clear()
    assert read(other) == alone and scans == [len(HEADER)]


def test_nothing_is_kept_in_a_bots_folder_nor_of_a_bot_that_is_gone(bot: RunFolder) -> None:
    def listed(root: Path) -> set[str]:
        return {str(p.relative_to(root)) for p in root.rglob("*")}

    runs = bot.root.parent
    gone = make_bot(runs, "gone")
    gone.metrics.write_text(HEADER + rows(2500), encoding="utf-8")
    before = listed(bot.root), listed(gone.root)
    read(gone)
    assert (runs / ".dashboard" / "rows" / "gone.kept").is_file()
    shutil.copytree(gone.root, runs.parent / "aside")
    assert before[1] == listed(gone.root)
    shutil.rmtree(gone.root)
    (runs / ".dashboard" / "rows" / "long.kept.77.partial").write_bytes(b"left by a closed window")
    read(bot)
    assert before[0] == listed(bot.root)
    assert [p.name for p in (runs / ".dashboard" / "rows").iterdir()] == ["long.kept"]


def test_no_dashboard_folder_is_made(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "long")
    folder.metrics.write_text(HEADER + rows(2500), encoding="utf-8")
    assert read(folder)["count"] > 2000
    assert [p.name for p in (tmp_path / "runs").iterdir()] == ["long"]


def test_the_rows_kept_for_the_charts_are_those_of_going_one_by_one() -> None:
    pick = random.Random(1)
    edges = [2048, 2050, 6000, 12_000, 12_001, 14_048, 14_049, 14_050, 14_051, 16_096, 18_000, 18_001]
    for count in [*range(5), *edges, *(pick.randrange(12_000, 150_000) for _ in range(25))]:
        m = bots.Metrics(count=count)
        for row in range(count):
            (m._skip if row < count - 12_000 and row % m.stride else m._keep)(row)
        fresh = bots.Metrics(count=count)
        fresh.keep_new(0)
        assert (fresh.stride, fresh.tail_first) == (m.stride, m.tail_first), count
        assert fresh.thin_rows == m.thin_rows, count


# ---------- the charts ----------
def by_hand(m: bots.Metrics, column: str, points: int = 240) -> list[tuple[int, float]]:
    """A chart's points summed row by row."""
    held = [r for r in m.rows_from(0) if m.value("agent_steps", r) is not None]
    steps = [m.value("agent_steps", r) or 0.0 for r in held]
    width = (steps[-1] - steps[0]) / (points - 1)
    values = [m.value(column, r) for r in held]
    last = max(k for k, v in enumerate(values) if v is not None)
    sums: dict[int, list[float]] = {}
    for k, (x, value) in enumerate(zip(steps, values, strict=True)):
        if value is not None:
            place = points - 1 if k in (last, len(held) - 1) else min(points - 2, int((x - steps[0]) / width))
            one = sums.setdefault(place, [0.0, 0.0, 0.0])
            one[0], one[1], one[2] = one[0] + x, one[1] + value, one[2] + 1
    newest = [v for v in values[-bots.latest_rounds(len(held)) :] if v is not None]
    if newest:
        sums[points - 1][1:] = [sum(newest) / len(newest) * sums[points - 1][2], sums[points - 1][2]]
    return [(round(x / n), y / n) for _, (x, y, n) in sorted(sums.items())]


def test_a_charts_points_are_the_rows_means(bot: RunFolder) -> None:
    drawn = charts.view(bot, 0, None)["series"]
    m = bots.metrics(bot)
    for column in ("reward_per_step", "policy_loss", "kickoff_touch_s_back"):
        want = by_hand(m, column)
        assert [x for x, _ in drawn[column]] == [x for x, _ in want], column
        assert [y for _, y in drawn[column]] == [charts._round(y) for _, y in want], column


def test_charts_are_sent_again_only_when_something_they_show_changed(
    bot: RunFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = Api(ROOT, bot.root.parent)
    ids = ["reward_per_step"]
    first = api.bot_charts("long", "all", ids)
    assert first["series"]["reward_per_step"] and "same" not in first
    assert api.bot_charts("long", "all", ids, first["mark"]) == {"same": True, "mark": first["mark"]}
    assert api.bot_charts("long", "all", ids) == first
    assert "series" in api.bot_charts("long", "all", [*ids, "policy_loss"], first["mark"])
    assert "series" in api.bot_charts("long", "hour", ids, first["mark"])

    def changed() -> dict[str, Any]:
        out = api.bot_charts("long", "all", ids, first["mark"])
        assert "series" in out and out["mark"] != first["mark"]
        return out

    text = bot.settings.read_text(encoding="utf-8")
    bot.settings.write_text(text.replace("[env]", "[env]\ntick_skip = 6\n# other\n", 1), encoding="utf-8")
    assert "tick_skip" in bot.settings.read_text(encoding="utf-8")
    changed()
    first = api.bot_charts("long", "all", ids)
    add(bot.metrics, rows(3, first=2500, seed=1))
    assert changed()["rows"] > first["rows"]
    first = api.bot_charts("long", "all", ids)
    (bot.root / "strength.json").write_text(
        '{"anchors": [], "ratings": [{"agent_steps": 9, "rating": 1, "low": 0, "high": 2}]}', encoding="utf-8"
    )
    assert any(chart["id"] == "strength" for chart in changed()["charts"])
    first = api.bot_charts("long", "all", ids)
    marks = [{"steps": 5000, "at": 1, "until": None, "lines": ["Goal 1 -> 2"]}]
    monkeypatch.setattr(changes, "marks", lambda folder: marks)
    assert changed()["changes"] == marks


def test_the_trend_follows_the_rows_and_is_not_worked_out_again_without_new_ones(
    bot: RunFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(count: int, first: int = 0) -> str:  # 4 s of training a row
        line = "{},{},1000,1,{}" + "," * (len(COLUMNS) - 5) + "\n"
        return "".join(line.format(i * 4000, i, 1 + i / 1000) for i in range(first + 1, first + count + 1))

    bot.metrics.write_text(HEADER + slow(1500), encoding="utf-8")
    api = Api(ROOT, bot.root.parent)
    asked = []
    real = tools._trend
    monkeypatch.setattr(tools, "_trend", lambda m: asked.append(m.count) or real(m))
    first = api.bot_tools("long")["trend"]
    newest = [1 + i / 1000 for i in range(1350, 1501)]  # ten minutes
    earlier = [1 + i / 1000 for i in range(450, 600)]  # and those an hour before
    assert first["now"] == pytest.approx(sum(newest) / len(newest))
    assert first["before"] == pytest.approx(sum(earlier) / len(earlier))
    assert first["minutes"] == pytest.approx(60)
    assert api.bot_tools("long")["trend"] == first and asked == [1500]
    add(bot.metrics, slow(20, first=1500))
    assert api.bot_tools("long")["trend"]["now"] == pytest.approx(first["now"] + 0.02)
    assert asked == [1500, 1520]


def test_the_open_page_draws_its_charts_again_only_with_new_numbers(bot: RunFolder) -> None:
    sync_api = playwright_or_skip()
    api = Api(ROOT, bot.root.parent)
    answers: list[dict[str, Any]] = []
    real: Any = api.bot_charts

    def bot_charts(*args: Any) -> dict[str, Any]:
        answers.append(real(*args))
        return answers[-1]

    api.bot_charts = bot_charts  # type: ignore[method-assign]
    errors: list[str] = []
    now = "document.querySelector('[data-chart-id=reward_per_step] [data-last]').textContent"
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = opened(browser, api, errors)
            open_bot(tab, "long")
            tab.wait_for_function("chPoints('reward_per_step') && chPoints('reward_per_step').length")
            tab.evaluate("""() => { window.drawn = 0; const draw = drawSeries;
                drawSeries = (...a) => { window.drawn++; draw(...a); }; }""")
            before, shown = tab.evaluate(now), tab.evaluate("JSON.stringify(chData())")
            answers.clear()
            tab.evaluate("(async () => { await refreshBot(); await loadCharts(); })()")
            assert answers and all(out.get("same") for out in answers)
            assert tab.evaluate("drawn") == 0 and tab.evaluate("JSON.stringify(chData())") == shown
            tab.click(".tabs [data-tab=settings]")  # and back: new canvases, drawn from what the page holds
            tab.click(".tabs [data-tab=overview]")
            tab.wait_for_function("drawn > 0")
            assert tab.evaluate(now) == before
            tab.evaluate("window.drawn = 0")
            add(bot.metrics, rows(400, first=2500, seed=1))
            tab.evaluate("loadCharts()")
            tab.wait_for_function(f"drawn > 0 && {now} !== {before!r}")
            tab.click("[data-seg=span] [data-v=hour]")
            tab.wait_for_function("chData().span === 'hour'")
            tab.click("[data-seg=span] [data-v=all]")
            tab.wait_for_function("chData().span === 'all'")
        finally:
            browser.close()
    assert errors == []


# ---------- the saves ----------
def names(folder: RunFolder) -> list[int]:
    return [int(path.name) for path in bots.saves_of(folder)]


def test_saves_come_and_go_at_once_and_an_emptied_older_one_within_a_minute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bot(tmp_path / "runs", "b", saves=4)
    now = [100.0]
    monkeypatch.setattr(bots.time, "monotonic", lambda: now[0])
    assert names(folder) == [1000, 2000, 3000, 4000]
    assert bots.saves_of(folder) == folder.complete_checkpoints()
    shutil.rmtree(folder.checkpoints / f"{2000:012d}")
    new = folder.checkpoints / f"{5000:012d}.partial"
    new.mkdir()
    assert names(folder) == [1000, 3000, 4000]
    (new / "state.pt").write_bytes(b"")
    new.rename(folder.checkpoints / f"{5000:012d}")
    assert names(folder) == [1000, 3000, 4000, 5000]
    (folder.checkpoints / f"{5000:012d}" / "state.pt").unlink()  # the newest: looked into each time
    assert names(folder) == [1000, 3000, 4000]
    (folder.checkpoints / f"{1000:012d}" / "state.pt").unlink()
    now[0] += 59
    assert names(folder) == [1000, 3000, 4000]
    now[0] += 2
    assert names(folder) == [3000, 4000] == [int(p.name) for p in folder.complete_checkpoints()]
    shutil.rmtree(folder.checkpoints)
    assert names(folder) == []


def test_a_saves_facts_are_kept_for_the_next_start_until_the_save_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bot(tmp_path / "runs", "b", saves=2)
    (tmp_path / "runs" / ".dashboard").mkdir()
    file = folder.complete_checkpoints()[-1] / "state.pt"
    read_from: list[Path] = []
    facts = {"parameters": {"total": 5}, "agent_steps": 2000, "started_from": "", "from_replays": False}
    facts |= {"anchor": False, "settings": {"model.policy": (8, 8)}}

    def reads(path: Path) -> dict[str, Any]:
        read_from.append(path)
        return dict(facts) if path.stat().st_size else {}

    monkeypatch.setattr(bots, "_state", lambda path, held=False: path)
    monkeypatch.setattr(bots, "_facts", reads)
    assert bots.save_facts(file) == {} and not (tmp_path / "runs/.dashboard/saves").exists()  # unreadable
    file.write_bytes(b"a save")
    short = {k: v for k, v in facts.items() if k != "settings"}
    assert bots.save_facts(file) == facts and len(read_from) == 2
    new_start(monkeypatch)
    assert bots.save_facts(file) == short and len(read_from) == 2  # not opened
    assert bots.save_facts(file, True) == facts and len(read_from) == 3  # its settings are only in the save
    file.write_bytes(b"another")
    facts["agent_steps"] = 9
    assert bots.save_facts(file)["agent_steps"] == 9
    new_start(monkeypatch)
    assert bots.save_facts(file)["agent_steps"] == 9 and len(read_from) == 4
    kept = tmp_path / "runs/.dashboard/saves/b.kept"
    kept.write_bytes(kept.read_bytes().replace(b'"agent_steps": 9', b'"agent_steps": 7'))
    new_start(monkeypatch)
    assert bots.save_facts(file)["agent_steps"] == 9 and len(read_from) == 5


def test_changes_worked_out_from_the_saves_are_kept_until_the_saves_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bot(tmp_path / "runs", "b", saves=3)
    (tmp_path / "runs" / ".dashboard").mkdir()
    asked = []

    def from_saves(root: Path) -> list[dict[str, Any]]:
        asked.append(root)
        what = [{"key": "ppo.entropy", "from": "0.01", "to": f"0.0{len(asked) + 1}"}]
        return [{"steps": 1000, "by": 2000, "at": 5, "until": 9, "from": "save", "changes": what}]

    monkeypatch.setattr(changes.settings_history, "from_saves", from_saves)
    first = changes.marks(folder)
    assert first[0]["steps"] == 1000
    new_start(monkeypatch)
    assert changes.marks(folder) == first and len(asked) == 1
    (folder.checkpoints / f"{2000:012d}" / "state.pt").write_bytes(b"written anew")
    new_start(monkeypatch)
    assert changes.marks(folder) != first and len(asked) == 2
    shutil.rmtree(folder.checkpoints / f"{1000:012d}")
    changes.marks(folder)
    assert len(asked) == 3


def test_numbers_that_are_none_stay_none_in_any_company(bot: RunFolder) -> None:
    line = ["9999000", "9999", "41000", "nan", "inf", *(["1e308"] * (len(COLUMNS) - 5))]
    add(bot.metrics, ",".join(line) + "\n" + ",".join(line) + "\n")
    m = bots.metrics(bot)
    for columns in (["touches_per_minute", "policy_loss"], m.header * 2):  # read one by one, and side by side
        found = m.values(columns, m.rows_from(0))
        for column in columns:
            if column != "iteration":
                assert found[column] == [m.value(column, row) for row in m.rows_from(0)], column
    assert m.values(["paid_goal"], [m.count - 1])["paid_goal"] == [1e308]
    assert math.isinf(float(m.last[4])) and m.values(["touches_per_minute"], [m.count - 1]) == {
        "touches_per_minute": [None]
    }


def test_looking_further_back_than_the_rows_kept_in_memory_fails_nothing(tmp_path: Path) -> None:
    """Short rounds: the last hour reaches past the newest rows the charts read, so the store of read rows is
    emptied in the middle of a question. It then holds every row asked for, also those it held before."""
    folder = make_bot(tmp_path / "runs", "quick", saves=1)
    lines = [f"{i},{i * 50_000},200000,0.1,{i % 9}.5,0.01" for i in range(1, 17_201)]
    header = "iteration,agent_steps,steps_per_second,reward_per_step,touches_per_minute,policy_loss"
    folder.metrics.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    api = Api(ROOT, tmp_path / "runs")
    for _ in range(2):  # it failed again and again, not once
        assert "error" not in api.bot_charts("quick", "all")
        about = api.bot_tools("quick")
        assert "error" not in about and about["trend"] is not None and len(about["saves"]) == 1
        hour = api.bot_charts("quick", "hour")
        assert hour["seconds"] >= 3600.0 and hour["series"]["policy_loss"][-1][1] == pytest.approx(0.01)


# ---------- the specialists' packages ----------
def test_a_package_is_read_again_only_when_one_of_its_files_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "specialists"
    roots = [make_package(folder, name) for name in ("one", "two")]
    package = specialist.load("one", folder)
    loaded: list[str] = []
    real = specialist.load

    def load(name: str, at: Path) -> specialist.Package:
        loaded.append(Path(name).name)
        return real(name, at)

    monkeypatch.setattr(specialist, "load", load)

    def listed(*names: str) -> dict[str, Any]:
        loaded.clear()
        out = {entry["name"]: entry for entry in lesson_tab.packages(None, folder)}
        assert loaded == list(names)
        return out

    first = listed("one", "two")
    assert listed() == first
    checked(package, [0.5] * len(package.stages))  # its check.json came
    assert listed("one")["one"]["checked"] and listed()["one"]["rates"]
    about = roots[1] / "specialist.toml"
    text = about.read_text(encoding="utf-8")
    about.write_text(text.replace('"Touch"', '"Tooch"'), encoding="utf-8")  # as long as before
    assert listed("two")["two"]["title"] == "Tooch"
    about.write_text(text[:40], encoding="utf-8")  # half written
    assert "problem" in listed("two")["two"] and "problem" in listed("two")["two"]
    about.write_text(text, encoding="utf-8")
    assert listed("two") == first | {"one": listed()["one"]}
    shutil.rmtree(roots[0])
    assert list(listed()) == ["two"]


# ---------- the checks a page warns from ----------
def test_a_bots_checks_are_read_again_only_when_there_is_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bot(tmp_path / "runs", "b", saves=1)
    monkeypatch.setattr(watchouts, "_READ", {})
    asked: list[int] = []
    drop = decline.Drop(best=decline.Check(1000, 70, 1), now=decline.Check(9000, 40, 1))
    log = folder.root / strength.FILE

    def rating_drop(root: Path) -> decline.Drop | None:
        asked.append(len(log.read_text(encoding="utf-8")))
        return drop if asked[-1] > 6 else None

    monkeypatch.setattr(decline, "rating_drop", rating_drop)
    log.write_text("header", encoding="utf-8")
    assert watchouts.view(folder) == [] == watchouts.view(folder) and asked == [6]
    with log.open("a", encoding="utf-8") as out:
        out.write("\na check")
    assert [w["id"] for w in watchouts.view(folder)] == [w["id"] for w in watchouts.view(folder)]
    assert "strength rating" in watchouts.view(folder)[0]["text"] and asked == [6, 14]
    log.write_text("other!", encoding="utf-8")
    assert watchouts.view(folder) == [] and asked == [6, 14, 6]
