"""Downloading the replays converted already: `nitro get-replays --converted` puts them straight into the
store, and a copy takes them beside .replay files. Made-up conversions, the fake server of
tests/test_replay_dataset.py; nothing listens on a port."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import IO, Any

import pytest

from browser import open_chromium, playwright_or_skip
from nitro import pretrain, replays
from nitro import replay_dataset as ds
from nitro.cli import main
from nitro.dashboard.api import Api
from nitro.dashboard.bots import pid_alive
from nitro.runs import RunFolder
from test_pretrain_large import SETTINGS, SHELL, large, lean_file, settings_of, tools_and_replays
from test_replay_dataset import Server, dataset, pack, quiet
from test_replays import random_arrays

ROOT = Path(__file__).parents[1]
URL = "https://example.invalid/releases/download/converted-v1/manifest.json"


def game(seed: int, per_side: int, tmp: Path) -> bytes:
    """A conversion with the timing fit, as nitro-replicar writes it, its players without names."""
    arrays = random_arrays(seed, rows=300, per_side=per_side, gaps=0.1)
    arrays["car_status"][arrays["car_status"] == "present"] = "active"  # as nitro-replicar names it
    players = [{"index": k, "team": (k + 1) % 2} for k in range(2 * per_side)]
    lean_file(tmp / "one.lean", arrays, players)
    data = (tmp / "one.lean").read_bytes()
    size = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12 : 12 + size]) | {"timing_fit": {"version": 1}}
    text = json.dumps(header).encode()
    return data[:8] + len(text).to_bytes(4, "little") + text + data[12 + size :]


class Converted:
    """Both releases as published (`work` the replays, `out` the same games converted, in zips of up to 1 MB),
    and in `store` the conversions they were made of."""

    def __init__(self, root: Path, ones: int = 6, twos: int = 3) -> None:
        dataset(root / "data", "1v1", ones, 2_000)
        dataset(root / "data", "2v2", twos, 2_000)
        self.work = root / "work"
        self.out = root / "out"
        pack(root / "data", self.work)
        self.out.mkdir()
        self.store = root / "made" / replays.store_folder(True).name
        listed = json.loads((self.work / "manifest.json").read_text())
        self.best = {
            s: [i for c in listed["chunks"] if c["size"] == s for i, _ in c["replays"]]
            for s in ("1v1", "2v2")
        }
        self.ones, self.twos = self.best["1v1"], self.best["2v2"]
        chunks = []
        for size, games in self.best.items():
            files = []
            for n, ident in enumerate(games):
                assert replays.keep(game(n, int(size[0]), root), ident, int(size[0]), self.store)
                files.append(replays.stored(ident, int(size[0]), self.store))
            groups: list[list[Path]] = [[]]
            for file in files:
                if groups[-1] and sum(f.stat().st_size for f in [*groups[-1], file]) > 2**20:
                    groups.append([])
                groups[-1].append(file)
            for number, group in enumerate(groups, 1):
                name = f"{size}-converted-{number:04d}.zip"
                with zipfile.ZipFile(self.out / name, "w", zipfile.ZIP_STORED) as archive:
                    for file in group:
                        archive.write(file, file.name)
                data = (self.out / name).read_bytes()
                chunks.append(
                    {
                        "name": name,
                        "size": size,
                        "bytes": len(data),
                        "unpacked": sum(f.stat().st_size for f in group),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "replays": [[f.name.removesuffix(replays.STORED), 0.5] for f in group],
                    }
                )
        manifest = {"format": ds.CONVERTED_FORMAT, "store": self.store.name, "chunks": chunks}
        (self.out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def order(self, size: str) -> list[str]:
        return self.best[size]


@pytest.fixture
def games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Converted:
    monkeypatch.setattr(replays, "OUT", tmp_path / "replays")
    monkeypatch.setattr(replays, "STORE_MIN_FREE", 0)
    return Converted(tmp_path)


def served(games: Converted) -> Server:
    """The conversions on a server."""
    return Server({p.name: p.read_bytes() for p in games.out.iterdir()})


def test_they_land_in_the_store_and_are_copied_from_as_they_are(
    games: Converted, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command, with no meshes and nothing to convert; then one of them made into samples with the timing
    fit asked for, the same samples the named conversion gives."""
    source = ["get-replays", "--converted", "--from", str(games.out / "manifest.json")]
    assert main([*source, "--list"]) == 0
    listed = capsys.readouterr().out
    assert "1v1: 6 replays in 1 chunks" in listed and "GB for 1,000)" in listed
    assert "Made with replicar 2.2.1 and timing fit 1." in listed and "no player names" in listed
    assert main([*source, "--count", "2", "--meshes", "nowhere"]) == 0
    said = capsys.readouterr().out
    store = replays.store_folder(True)
    assert f"The 1v1 games are in {store / '1v1'}. To teach a bot with them, open NitroLearn" in said
    assert sorted(p.name for p in (store / "1v1").glob("*.zst")) == sorted(
        f"{i}.nrpl.zst" for i in games.ones
    )
    assert not (ds.folder() / "1v1").exists() and not list((ds.folder() / "downloads").iterdir())
    assert (ds.folder() / "converted-manifest.json").is_file(), "beside the first release's list"
    assert not (ds.folder() / "manifest.json").exists()

    ident = games.ones[0]
    there = store / "1v1" / f"{ident}.nrpl.zst"
    assert replays.find_stored(ident, store=store) == (there, 1)
    assert ident in ds.already_here("1v1"), "its replay is not downloaded either"
    work = store.parent

    def samples(kept: Path) -> Any:
        return replays.prepare(
            replays.Job(0, kept, (1,), work, work, work, kept, 1, settings_of(1), 0.1, True, store, True)
        )

    mine, named = samples(there), samples(replays.stored(ident, 1, games.store))
    assert mine.problem is None and mine.count == named.count > 20
    assert all(
        a.tobytes() == b.tobytes()
        for a, b in ((mine.obs, named.obs), (mine.mask, named.mask), (mine.label_index, named.label_index))
    )


def test_a_conversion_that_is_there_is_never_written_over(games: Converted) -> None:
    server = served(games)
    mine = replays.stored(games.ones[0], 1, replays.store_folder(True))
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"this PC's own")
    before = mine.stat().st_mtime_ns
    got = ds.get_replays("1v1", 0, URL, server, quiet, converted=True)
    assert got.replays_new == 5 and mine.read_bytes() == b"this PC's own"
    assert mine.stat().st_mtime_ns == before
    server.asked.clear()
    assert ds.get_replays("1v1", 0, URL, server, quiet, converted=True).chunks == 0
    assert [n for n, _ in server.asked] == ["manifest.json"], "all there: nothing fetched"


def test_a_stopped_download_never_mixes_with_the_first_releases(games: Converted) -> None:
    server = served(games)
    server.cut = 5_000
    ds.get_replays("2v2", 1, URL, server, quiet, converted=True, wait=lambda _: None)
    assert ("2v2-converted-0001.zip", "bytes=5000-") in server.asked
    names = {p.name for p in games.work.glob("*.zip")}
    assert names and not names & set(server.files), "no zip of one is called as one of the other"


def test_another_converter_is_told_plainly_and_downloads_nothing(
    games: Converted, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = served(games)
    source = ["get-replays", "--converted", "--from", str(games.out / "manifest.json")]
    for name, value, mine in (
        ("REPLICAR_VERSION", "2.3.0", "replicar 2.3.0 and timing fit 1"),
        ("TIMING_FIT_VERSION", 2, "replicar 2.2.1 and timing fit 2"),
    ):
        with monkeypatch.context() as other:
            other.setattr(replays, name, value)
            with pytest.raises(
                ds.DatasetError, match=rf"These: replicar 2\.2\.1 and timing fit 1\. Yours: {mine}"
            ):
                ds.get_replays("1v1", 1, URL, server, quiet, converted=True)
            for more in (["--list"], ["--count", "1"]):
                assert main([*source, *more]) == 1
                assert "Choose the replays themselves" in capsys.readouterr().err
    assert not [n for n, _ in server.asked if n.endswith(".zip")]
    assert not replays.store_folder(True).exists()


def test_the_two_lists_are_not_taken_for_each_other(games: Converted) -> None:
    converted = (games.out / "manifest.json").read_bytes()
    with pytest.raises(ds.DatasetError, match=r"format 2.*is of the converted replays"):
        ds.read_manifest(converted)
    with pytest.raises(ds.DatasetError, match=r"format 1.*is of the replays themselves"):
        ds.read_manifest((games.work / "manifest.json").read_bytes(), converted=True)
    raw = json.loads(converted) | {"store": "../../somewhere"}
    with pytest.raises(ds.DatasetError) as err:
        ds.read_manifest(json.dumps(raw).encode(), converted=True)
    assert "bad store name" in err.value.details
    with pytest.raises(ds.DatasetError, match="no converted replays to download right now"):
        ds.get_replays("1v1", 1, URL, Server({}), quiet, converted=True)


def test_too_little_disk_stops_before_downloading(games: Converted, monkeypatch: pytest.MonkeyPatch) -> None:
    server = served(games)
    monkeypatch.setattr(replays, "STORE_MIN_FREE", 20 * 2**30)
    said: list[str] = []
    got = ds.get_replays("1v1", 1, URL, server, said.append, converted=True, free_bytes=lambda _: 20 * 2**30)
    assert got.replays_new == 0 and any(
        "The disk is nearly full" in s and "press Download again to carry on" in s for s in said
    )
    assert not [n for n, _ in server.asked if n.endswith(".zip")]


COMMANDS = re.compile(r"nitro [a-z]|--\w|run it|\bErrno|Error\b|SHA-256|manifest|pretrain\.")


@pytest.mark.parametrize(
    ("trouble", "says"),
    [
        (
            urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
            "this PC could not reach GitHub",
        ),
        (urllib.error.URLError(ssl.SSLError("CERTIFICATE_VERIFY_FAILED")), "safe connection to GitHub"),
        (TimeoutError("timed out"), "GitHub did not answer in time"),
        (ConnectionResetError(10054, "forcibly closed"), "the connection was lost"),
        (OSError(errno.ENOSPC, "No space left on device"), "The disk is full"),
    ],
)
def test_what_went_wrong_is_said_in_plain_words_with_the_button_to_press(
    games: Converted, trouble: OSError, says: str
) -> None:
    """In the list's download and in a part's: what happened, that nothing is lost, the button; the technical
    text beside it, for whoever helps."""
    server = served(games)

    def broken(request: urllib.request.Request, seconds: float) -> IO[bytes]:
        if request.full_url.endswith(".zip"):
            raise trouble
        return server(request, seconds)

    def nothing(request: urllib.request.Request, seconds: float) -> IO[bytes]:
        raise trouble

    for opener in (nothing, broken) if "disk" not in says else (broken,):
        with pytest.raises(ds.DatasetError) as err:
            ds.get_replays("1v1", 1, URL, opener, quiet, converted=True, wait=lambda _: None)
        note = str(err.value)
        assert says in note and "What was downloaded stays" in note
        assert "ress Download again to carry on." in note and not COMMANDS.search(note)
        assert err.value.details, "the technical text is kept"
        view = json.loads(ds.progress_file().read_text())
        assert (view["state"], view["note"], view["converted"]) == ("failed", note, True)


def test_a_part_that_arrives_damaged_is_fetched_again_by_itself(games: Converted) -> None:
    server = served(games)
    name = "1v1-converted-0001.zip"
    whole = server.files[name]
    server.files[name] = whole[:50] + b"?" + whole[51:]

    def heals(request: urllib.request.Request, seconds: float) -> IO[bytes]:
        answer = server(request, seconds)
        if request.full_url.endswith(name):
            server.files[name] = whole
        return answer

    assert ds.get_replays("1v1", 0, URL, heals, quiet, converted=True).replays_new == 6


def test_the_dashboard_knows_both_lists_and_what_they_come_to(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    api = Api(tmp_path / "project", tmp_path / "runs")
    monkeypatch.setattr(ds, "MANIFEST_URL", (games.work / "manifest.json").as_uri())
    monkeypatch.setattr(ds, "CONVERTED_URL", (games.out / "manifest.json").as_uri())
    assert api.dataset()["converted"] is None, "not looked up yet"
    assert api.dataset_sizes("1v1", 2) == {"replays": None, "converted": None}
    found = api.dataset_published()
    store = replays.store_folder(True)
    assert found["published"]["1v1"]["replays"] == found["converted"]["published"]["1v1"]["replays"] == 6
    assert api.dataset()["converted"] == found["converted"], "kept for the next time"
    assert found["converted"]["here"]["1v1"] == 0

    chunk = ds.read_manifest((games.out / "manifest.json").read_bytes(), converted=True).of_size("1v1")[0]
    sizes = api.dataset_sizes("1v1", 2)
    assert {k: sizes["converted"][k] for k in ("replays", "parts", "bytes", "stays", "fits")} == {
        "replays": 6,
        "parts": 1,
        "bytes": chunk.bytes,
        "stays": chunk.unpacked,
        "fits": True,
    }
    margin = replays.STORE_MIN_FREE
    assert sizes["converted"]["needs"] == chunk.bytes + chunk.unpacked + margin
    listed = found["converted"]["published"]["1v1"]
    assert sizes["replays"]["stays"] == 6 * (2_000 + listed["bytes"] // 6), "converted here, their real size"
    assert api.dataset_sizes("1v1", 2, False)["replays"]["stays"] == 6 * 2_000
    with monkeypatch.context() as full:
        full.setattr(ds, "free_space", lambda _: chunk.bytes)
        assert not api.dataset_sizes("1v1", 2)["converted"]["fits"]
    ds.get_replays("1v1", 0, ds.CONVERTED_URL, say=quiet, converted=True)
    assert api.dataset_sizes("1v1", 2)["converted"]["parts"] == 0
    assert api.dataset()["converted"]["here"] == {"1v1": 6, "2v2": 0, "3v3": 0}
    folder = str(store / "1v1")
    assert api.dataset()["use"]["converted"]["1v1"] == [folder]
    assert api.count_replays([folder], True)["total"] == 6, "a bot's replay folder counts them"
    assert api.count_replays([folder])["total"] == 0, "there is nothing in it to convert"

    started: list[list[str]] = []
    monkeypatch.setattr(api._jobs, "start", lambda bot, kind, args, folder: started.append(args))
    assert api.dataset_start("1v1", 5)["actions"][0]["do"] == "get_arena", (
        "no arena files: told before it starts"
    )
    assert api.dataset_start("1v1", 5, True, True) == {"started": True}
    assert started == [["get-replays", "--size", "1v1", "--count", "5", "--converted"]]


def test_the_page_offers_them_already_converted(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The choice beside the replays themselves: off at first, looked up when it is chosen, its real size for
    the number typed, greyed out with the reason when this NitroLearn converts otherwise, and what went wrong
    as a sentence with the technical lines folded away."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    monkeypatch.setattr(ds, "MANIFEST_URL", (games.work / "manifest.json").as_uri())
    monkeypatch.setattr(ds, "CONVERTED_URL", (games.out / "manifest.json").as_uri())
    monkeypatch.setattr(ds, "free_space", lambda _: 120 * 2**30)
    api = Api(Path(__file__).parents[1], tmp_path / "runs")
    started: list[tuple[Any, ...]] = []

    def start(*args: Any) -> dict[str, Any]:
        started.append(args)
        return {"started": True}

    api.dataset_start = start  # type: ignore[method-assign]  # not the real download here
    errors: list[str] = []

    def open_page(browser: Any) -> Any:
        tab = browser.new_page()
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
        tab.add_init_script("window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});")
        tab.goto("about:blank")
        tab.set_content(page(api))
        tab.click("[data-go=resources]")
        tab.wait_for_selector("#ds-what-converted")
        return tab

    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = open_page(browser)
            assert tab.is_checked("#ds-what-replays") and not tab.is_checked("#ds-what-converted")
            tab.click("text=Already converted (bigger download, ready at once)")
            tab.wait_for_selector("#ds-size-converted >> text=GB to download: 6 games in 1 part")
            tab.wait_for_selector("#ds-room >> text=This disk has 120.0 GB free.")
            assert tab.is_checked("#ds-what-converted") and not tab.query_selector("#ds-convert")
            assert not tab.query_selector("[data-act=ds-use]"), "no folder is named before there is one"
            tab.select_option("#ds-size", "2v2")
            tab.wait_for_selector("#ds-size-converted >> text=3 games in 1 part")
            tab.fill("#ds-count", "0")
            tab.click("[data-act=ds-start]")
            tab.wait_for_selector("[data-act=ds-stop]")
            assert started == [("2v2", 0, True, True)]

            # A download that broke off: the sentence, and Download carries on with the same choice.
            (games.out / "2v2-converted-0001.zip").rename(games.out / "gone.zip")
            with pytest.raises(ds.DatasetError):
                ds.get_replays("2v2", 1, ds.CONVERTED_URL, say=quiet, converted=True, wait=lambda _: None)
            tab = open_page(browser)
            tab.wait_for_selector("#ds-size-converted >> text=GB to download")
            shown = tab.inner_text("#dataset .banner.bad")
            assert "What was downloaded stays. Press Download again to carry on." in shown
            assert not COMMANDS.search(shown)
            assert tab.is_checked("#ds-what-converted") and tab.input_value("#ds-size") == "2v2"

            # While another window's download runs: its progress and Stop, no old trouble. The arena files.
            with monkeypatch.context() as elsewhere:
                elsewhere.setattr(ds, "busy", lambda: True)
                elsewhere.setattr(api, "_has_arena", lambda: False)
                stopped: list[int] = []
                elsewhere.setattr(api, "dataset_stop", lambda: stopped.append(1) or {"stopped": True})
                tab = open_page(browser)
                tab.wait_for_selector("[data-act=ds-stop]")
                assert not tab.query_selector("[data-act=ds-start], #dataset .banner.bad")
                tab.wait_for_selector("#dataset >> text=The arena files are missing on this PC.")
                elsewhere.setattr(api, "get_arena_files", lambda: stopped.append(2) or {"started": True})
                elsewhere.setattr(api, "arena_state", lambda: {"state": "done"})
                tab.click("#dataset >> text=Get the arena files")
                tab.wait_for_selector("text=The arena files are here.")
                tab.click("[data-act=ds-stop]")
                tab.wait_for_selector("text=Stopped. What was downloaded stays.")
                assert stopped == [2, 1]

            # Another converter: greyed out, with why, and never what Download takes.
            monkeypatch.setattr(replays, "REPLICAR_VERSION", "2.3.0")
            tab = open_page(browser)
            assert tab.is_disabled("#ds-what-converted") and tab.is_checked("#ds-what-replays")
            tab.wait_for_selector(
                "#dataset >> text=Your NitroLearn converts replays in another way than these"
            )
            tab.click("[data-act=ds-start]")
            tab.wait_for_selector("[data-act=ds-stop]")
            assert started[-1] == ("2v2", 1, True, False), "the number asked for last time"
        finally:
            browser.close()
    assert errors == []


def test_the_page_gives_the_converted_games_to_a_bot(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teach a bot with them, for a bot without a save, stages the folder the chosen games are in, with
    rounds, which they need."""
    sync_api = playwright_or_skip()
    from nitro.dashboard.app import page

    monkeypatch.setattr(ds, "CONVERTED_URL", (games.out / "manifest.json").as_uri())
    ds.get_replays("1v1", 0, ds.CONVERTED_URL, say=quiet, converted=True)
    (tmp_path / "s.toml").write_text(SETTINGS, encoding="utf-8")
    RunFolder.create(tmp_path / "runs", "fresh", tmp_path / "s.toml")
    api = Api(ROOT, tmp_path / "runs")
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page()
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            tab.click("[data-go=resources]")
            tab.click("#ds-what-converted")
            tab.click("text=Teach a bot with them")
            tab.click("[data-seg=trwho] [data-v=old]")
            tab.click("text=Let it copy them first")
            tab.wait_for_selector("text=The folder is added. Press Apply to keep it.")
        finally:
            browser.close()
    pending = api.bot("fresh")["pending"]
    assert pending["pretrain.replays"] == [str(replays.store_folder(True) / "1v1")]
    assert pending["pretrain.enabled"] is True and pending["pretrain.batch_replays"] == 100
    assert errors == []


def bring(games: Converted, size: str, count: int = 0, **more: Any) -> ds.Fetching:
    """The conversions packed and downloaded into this PC's store."""
    return ds.get_replays(size, count, URL, served(games), quiet, converted=True, **more)


HOLD = """
import json, os, pathlib, sys, time
lock, live = map(pathlib.Path, sys.argv[1:])
file = lock.open("a+b")
if os.name == "nt":
    import msvcrt
    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    fcntl.flock(file.fileno(), fcntl.LOCK_EX)
view = json.loads(live.read_text())
live.write_text(json.dumps(view | {"state": "downloading", "chunk": 1, "chunks": 5, "pid": os.getpid()}))
print("held", flush=True)
time.sleep(120)
"""


def test_a_second_window_shows_the_first_ones_download_and_can_stop_it(
    games: Converted, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One download at a time on this PC, whichever window or process runs it."""
    project = tmp_path / "project"
    (project / "collision_meshes" / "soccar").mkdir(parents=True)
    api = Api(project, tmp_path / "other-runs")
    ds._write_progress(ds.Fetching("2v2", Path("x"), True, asked=500, replays_new=120).view("starting"))
    other = subprocess.Popen(
        [sys.executable, "-c", OURS, str(replays.OUT)], stdout=subprocess.PIPE, text=True, cwd=ROOT
    )
    try:
        assert other.stdout is not None and other.stdout.readline() == "held\n"
        before = ds.progress_file().read_bytes()
        seen = api.dataset()
        assert seen["state"] == "running" and seen["progress"]["chunks"] == 5
        assert seen["carry_on"] == {"size": "2v2", "converted": True, "asked": 500}, "the page shows its wish"
        assert "being downloaded already" in api.dataset_start("1v1", 5)["error"]
        assert "being downloaded already" in api.dataset_start("1v1", 5, True, True)["error"]
        capsys.readouterr()
        source = ["get-replays", "--converted", "--from", str(games.out / "manifest.json")]
        assert main([*source, "--count", "1"]) == 1
        told = capsys.readouterr().err
        assert "being downloaded already" in told and "antivirus" not in told
        assert ds.progress_file().read_bytes() == before, "the first one's progress is left alone"
        assert api.dataset_stop() == {"stopped": True}
        assert other.wait(10) != 0
    finally:
        other.kill()
        other.wait()
    after = api.dataset()
    assert after["state"] == "stopped" and after["carry_on"] == {
        "size": "2v2",
        "converted": True,
        "asked": 500,
    }
    assert "Nothing is being downloaded" in api.dataset_stop()["error"]


def test_a_download_that_the_pc_cut_off_says_it_stopped(games: Converted, tmp_path: Path) -> None:
    ds._write_progress(ds.Fetching("1v1", Path("x"), asked=5).view("downloading"))
    assert Api(tmp_path, tmp_path / "runs").dataset()["state"] == "stopped", "nothing holds it any more"


def test_download_again_brings_what_was_missing_and_not_as_many_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replays, "OUT", tmp_path / "replays")
    monkeypatch.setattr(replays, "STORE_MIN_FREE", 0)
    games = Converted(tmp_path, ones=45, twos=1)
    server = served(games)
    parts = ds.read_manifest(server.files["manifest.json"], converted=True).of_size("1v1")
    assert len(parts) >= 4
    first, second = (len(c.replays) for c in parts[:2])

    def gone(request: urllib.request.Request, seconds: float) -> IO[bytes]:
        if request.full_url.endswith(parts[1].name):
            raise urllib.error.URLError("no network")
        return server(request, seconds)

    asked = first + 1
    with pytest.raises(ds.DatasetError):
        ds.get_replays("1v1", asked, URL, gone, quiet, converted=True, wait=lambda _: None)
    api = Api(tmp_path, tmp_path / "runs")
    monkeypatch.setattr(ds, "CONVERTED_URL", (games.out / "manifest.json").as_uri())
    assert api.dataset_sizes("1v1", asked)["converted"]["replays"] == second, (
        "what is left, not that many again"
    )
    started: list[list[str]] = []
    monkeypatch.setattr(api._jobs, "start", lambda bot, kind, args, folder: started.append(args))
    assert api.dataset_start("1v1", asked, True, True) == {"started": True}
    assert "--carry-on" in started[0]
    got = ds.get_replays("1v1", asked, URL, server, quiet, converted=True, carry_on=True)
    assert got.replays_new == first + second == len(list(got.into.glob("*.zst")))
    assert ds.get_replays("1v1", 1, URL, server, quiet, converted=True, carry_on=True).replays_new > 0, (
        "that one had ended: this is a new wish"
    )


def test_the_replays_themselves_after_the_converted_ones_name_a_folder_that_is_there(
    games: Converted, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bring(games, "1v1")
    (tmp_path / "meshes" / "soccar").mkdir(parents=True)
    source = ["get-replays", "--from", str(games.work / "manifest.json"), "--count", "0"]
    capsys.readouterr()
    assert main([*source, "--meshes", str(tmp_path / "meshes")]) == 0
    said = capsys.readouterr().out
    folder = replays.store_folder(True) / "1v1"
    assert "Every 1v1 replay asked for is on this PC already" in said and "Converted 0" not in said
    assert f"The 1v1 games are in {folder}." in said and not ds.size_folder("1v1").exists()
    use = Api(tmp_path, tmp_path / "runs").dataset()["use"]["replays"]
    assert use == {"1v1": [str(folder)], "2v2": [], "3v3": []}


def test_a_folder_that_cannot_be_made_is_said_in_plain_words(games: Converted) -> None:
    server = served(games)
    replays.store_folder(True).parent.mkdir(parents=True)
    replays.store_folder(True).write_text("a file where the store should be")
    with pytest.raises(ds.DatasetError) as err:
        ds.get_replays("1v1", 1, URL, server, quiet, converted=True)
    assert str(err.value) == ds.NOT_SAVED and not COMMANDS.search(ds.NOT_SAVED) and err.value.details
    assert json.loads(ds.progress_file().read_text())["note"] == ds.NOT_SAVED


@pytest.mark.parametrize("trouble", [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()])
def test_a_stop_or_a_full_disk_while_unpacking_downloads_nothing_twice(
    games: Converted, monkeypatch: pytest.MonkeyPatch, trouble: BaseException
) -> None:
    """The part stays, half unpacked, no half file does; and on a disk too full for even a new progress file
    the page still hears why."""
    server = served(games)
    copy, write_text = shutil.copyfileobj, Path.write_text
    done = 0

    def fills(source: Any, target: Any, length: int = 0) -> None:
        nonlocal done
        done += 1
        if done > 2:
            target.write(b"half")
            raise trouble
        copy(source, target, length)

    def full(path: Path, *args: Any, **more: Any) -> int:
        if done > 2 and isinstance(trouble, OSError):
            raise trouble
        return write_text(path, *args, **more)

    with monkeypatch.context() as short:
        short.setattr(shutil, "copyfileobj", fills)
        short.setattr(Path, "write_text", full)
        with pytest.raises((ds.DatasetError, KeyboardInterrupt)):
            ds.get_replays("1v1", 0, URL, server, quiet, converted=True)
    into = replays.store_folder(True) / "1v1"
    assert sorted(p.name for p in into.iterdir())[-1] == replays.DOWNLOADED and len(list(into.iterdir())) == 3
    view = json.loads(ds.progress_file().read_text())
    if isinstance(trouble, OSError):
        assert (view["state"], view["note"], view["replays_new"]) == ("failed", ds.DISK_FULL, 2)
    assert [p.name for p in (ds.folder() / "downloads").iterdir()] == ["1v1-converted-0001.zip"]
    server.asked.clear()
    got = ds.get_replays("1v1", 0, URL, server, quiet, converted=True, carry_on=True)
    assert [n for n, _ in server.asked] == ["manifest.json"], "the part is here already"
    assert len(list(into.glob("*.zst"))) == 6 and got.replays_new in (4, 6)
    assert not list((ds.folder() / "downloads").iterdir())
    assert [p.name.split(".")[0] for p in replays.downloaded_in(into)] == games.order("1v1")


OURS = """
import sys, time
from pathlib import Path
from nitro import replay_dataset as ds, replays
replays.OUT = Path(sys.argv[1])
with ds.only_one(stoppable=True):
    ds._write_progress((ds.progress() or {}) | {"state": "downloading", "chunk": 1, "chunks": 5})
    print("held", flush=True)
    time.sleep(120)
"""


def test_a_stop_never_ends_a_program_that_is_not_the_download(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever number stands in the progress file: the download is asked to end and ends itself."""
    monkeypatch.setattr(ds, "STOP_SECONDS", 1.0, raising=False)
    ds._write_progress(ds.Fetching("2v2", Path("x"), True, asked=500).view("starting"))
    files = [str(ds.folder() / "downloading.lock"), str(ds.progress_file())]
    other = subprocess.Popen([sys.executable, "-c", HOLD, *files], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout is not None and other.stdout.readline() == "held\n"
        # Its own number: on Windows a virtual environment's python.exe only starts the real one.
        pid = json.loads(ds.progress_file().read_text())["pid"]
        assert "did not stop" in Api(tmp_path, tmp_path / "runs").dataset_stop().get("error", "")
        assert other.poll() is None and pid_alive(pid), "it is still there"
        assert not (ds.folder() / "stop.request").exists(), "no request is left for a later download"
        os.kill(pid, signal.SIGTERM)
    finally:
        other.kill()
        other.wait()


@SHELL
def test_a_bot_with_replay_files_copies_the_same_games_in_the_same_order_as_before(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a download in its folders nothing changes: conversions of this PC's own beside .replay files
    are not counted, one folder is newest first and several are taken in turn."""
    demos = tools_and_replays(tmp_path, monkeypatch, ["a", "b", "c"])
    more = tmp_path / "more"
    more.mkdir()
    for name in ("b", "x"):
        (more / f"{name}.replay").write_bytes(b"")
    ones = games.store / "1v1"
    for folders, in_turn, wanted in (
        ([demos], False, replays.newest_replays([demos])),
        ([demos, more], False, replays.newest_replays([demos, more])),
        ([demos, more], True, replays.newest_in_turn([demos, more])),
        ([demos, ones], True, replays.newest_in_turn([demos])),
        ([ones], True, []),
    ):
        assert replays.to_copy(folders, in_turn) == wanted
        assert replays.left_out(folders, set()) == 0
    counted = Api(tmp_path, tmp_path / "runs").count_replays([str(demos), str(ones)], True)
    assert [f["replays"] for f in counted["folders"]] == [3, 0] and counted["left_out"] == 0


class Copies:
    """Copies made of folders, with the games they took, in order."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
        self.tmp = tmp_path
        self.demos = tools_and_replays(tmp_path, monkeypatch, names)
        (tmp_path / "s.toml").write_text(SETTINGS, encoding="utf-8")
        self.taken: dict[int, str] = {}
        self.said: list[str] = []
        prepare = replays.prepare

        def noted(job: replays.Job) -> replays.Prepared:
            self.taken[job.index] = replays.game_of(job.replay)
            return prepare(job)

        monkeypatch.setattr(replays, "prepare", noted)

    def make(self, *folders: Path, **changes: Any) -> list[str]:
        self.taken.clear()
        self.said.clear()
        name = f"r{len(list(self.tmp.glob('runs/*')))}"
        run = RunFolder.create(self.tmp / "runs", name, self.tmp / "s.toml")
        chosen = {"replays": folders, "limit": 4, "fit_timing": True, "workers": 1} | changes
        source = pretrain.start_source(large(self.tmp, self.demos, **chosen), run, self.said.append)
        assert source is not None and source.state["pretrained"]["replays"] == chosen["limit"]
        return [self.taken[i] for i in sorted(self.taken)]


@SHELL
def test_a_copy_takes_downloaded_games_best_first_and_in_turn_with_replay_files(
    games: Converted, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = Copies(tmp_path, monkeypatch, ["a", "b", "c"])
    bring(games, "1v1")
    bring(games, "2v2")
    ones, twos = (replays.store_folder(True) / size for size in ("1v1", "2v2"))
    shutil.copy(replays.stored(games.ones[0], 1, games.store), ones / "00000000-own.nrpl.zst")
    best, second = games.order("1v1"), games.order("2v2")
    assert sorted(best) != best
    assert copies.make(ones) == best, "best first, not by file name"
    assert "Left out: 1 converted replays of your own" in "\n".join(copies.said)
    assert copies.make(copies.demos, ones, limit=6)[:6] == ["a", best[0], "b", best[1], "c", best[2]]
    names = [replays.game_of(p) for p in replays.to_copy([ones, twos], in_turn=True)]
    assert names[:6] == [best[0], second[0], best[1], second[1], best[2], second[2]]
    counted = Api(tmp_path, tmp_path / "runs").count_replays([str(copies.demos), str(ones)], True)
    assert [f["replays"] for f in counted["folders"]] == [3, 6] and counted["left_out"] == 1

    # Another timing than the copy's: said, never a copy of nothing.
    with pytest.raises(pretrain.PretrainError, match="converted with the timing fit"):
        copies.make(ones, fit_timing=False)
    # And the small mode copies .replay files only.
    with pytest.raises(pretrain.PretrainError, match="set Replays a round"):
        copies.make(ones, batch_replays=0)


@SHELL
def test_downloaded_games_need_no_converter_and_are_known_as_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy of them alone never asks for the converter (it may have to be built); new_only leaves out what
    an earlier copy took, also when it comes as a .replay file; and games of another size are passed over."""
    monkeypatch.setattr(replays, "OUT", tmp_path / "replays")
    monkeypatch.setattr(replays, "STORE_MIN_FREE", 0)
    games = Converted(tmp_path, ones=14, twos=2)
    copies = Copies(tmp_path, monkeypatch, ["a"])
    bring(games, "1v1")
    bring(games, "2v2")
    ones, twos = (replays.store_folder(True) / size for size in ("1v1", "2v2"))

    def no_rust() -> Path:
        raise replays.ReplayError("Rust's cargo is needed once to build the replay converter")

    monkeypatch.setattr(replays, "nitro_replicar_tool", no_rust)
    best = games.order("1v1")
    first = copies.make(ones, new_only=True)
    assert first[:6] == best[:6], "4 learned and 2 held back"
    learned = replays.Sizes(replays.OUT).known
    assert set(learned) == set(best[:6]) and set(learned.values()) == {"1"}
    assert copies.make(ones, twos, new_only=True)[:4] == [*games.order("2v2"), best[6], best[7]]
    known = replays.Sizes(replays.OUT).known
    assert all(known[i] == "2" for i in games.order("2v2")), "another size: known from now on"
    with pytest.raises(replays.ReplayError, match="Rust's cargo"):
        copies.make(copies.demos, ones)
