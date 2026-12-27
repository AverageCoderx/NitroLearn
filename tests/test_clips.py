"""Save clip in the match viewer: the file a window writes for the page (`nitro.viewer.clips`), the page's own
MP4 writer, which stretch is filmed, and the filming itself at a small size. What needs the browser's H.264
encoder says so and is skipped without one; the rest runs in any Chromium."""

from __future__ import annotations

import base64
import re
import struct
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from nitro import viewer
from nitro.viewer import clips
from test_viewer import played_game
from test_watch import chromium, open_tab

# ---------- the file on this side of the bridge ----------


class Closed:
    """pywebview's `closed` event, as far as it is used here."""

    def __init__(self) -> None:
        self.hooks: list[Any] = []

    def __iadd__(self, hook: Any) -> Closed:
        self.hooks.append(hook)
        return self


class FakeWindow:
    """A window whose save dialog answers with `answer`."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.asked: list[dict[str, Any]] = []
        self.events = types.SimpleNamespace(closed=Closed())

    def create_file_dialog(self, kind: Any, **options: Any) -> Any:
        self.asked.append(options)
        return self.answer


def files_for(answer: Any) -> clips.ClipFiles:
    pytest.importorskip("webview")
    files = clips.ClipFiles()
    files._window = FakeWindow(answer)
    return files


def piece(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("as_tuple", [True, False])
def test_a_clip_arrives_in_pieces_and_takes_its_name_once_it_is_whole(tmp_path: Path, as_tuple: bool) -> None:
    file = tmp_path / "goal.mp4"
    file.write_bytes(b"the clip this one replaces")
    files = files_for((str(file),) if as_tuple else str(file))
    opened = files.clip_open("goal.mp4")
    assert opened["file"] == str(file) and files._window.asked[0]["save_filename"] == "goal.mp4"
    assert [path.name for path in tmp_path.iterdir()] == ["goal.mp4"], (
        "nothing is written before a first piece"
    )
    assert files.clip_write(opened["id"], piece(b"one ")) == {"bytes": 4}
    assert files.clip_write(opened["id"], piece(b"two")) == {"bytes": 7}
    assert file.read_bytes() == b"the clip this one replaces", "the picked file is whole until the new one is"
    assert files.clip_close(opened["id"], True) == {"saved": str(file)}
    assert file.read_bytes() == b"one two" and list(tmp_path.iterdir()) == [file]
    assert "error" in files.clip_write(opened["id"], piece(b"more")), "a saved clip is closed"
    assert "error" in files.clip_close(opened["id"], False)
    assert file.read_bytes() == b"one two"


def test_the_save_dialog_can_be_closed_and_only_clips_are_offered() -> None:
    files = files_for(None)
    assert files.clip_open("goal.mp4") == {"cancelled": True}
    assert "error" in files.clip_open("goal.exe") and "error" in files.clip_open("goal")
    assert len(files._window.asked) == 1, "a file of another kind is not asked about"
    files.clip_open("../../elsewhere/goal.mp4")
    assert files._window.asked[-1]["save_filename"] == "goal.mp4", "the page proposes a name, not a folder"
    assert "error" in clips.ClipFiles().clip_open("goal.mp4"), "no window"


def test_a_name_typed_without_its_ending_never_replaces_a_file_nobody_was_asked_about(tmp_path: Path) -> None:
    (tmp_path / "goal.mp4").write_bytes(b"mine")
    files = files_for(str(tmp_path / "goal"))
    assert files.clip_open("goal.mp4")["file"] == str(tmp_path / "goal (2).mp4")
    files = files_for(str(tmp_path / "v1.2"))
    assert files.clip_open("goal.mp4")["file"] == str(tmp_path / "v1.2.mp4")


def test_a_failed_piece_gives_the_clip_up_for_good(tmp_path: Path) -> None:
    """A later piece must not begin a new file: saved, it would lack its beginning."""
    files = files_for(str(tmp_path / "goal.mp4"))
    ident = files.clip_open("goal.mp4")["id"]
    assert files.clip_write(ident, piece(b"the beginning")) == {"bytes": 13}
    assert "error" in files.clip_write(ident, "not base64!")
    assert list(tmp_path.iterdir()) == []
    assert "error" in files.clip_write(ident, piece(b"the end"))
    assert "error" in files.clip_close(ident, True) and list(tmp_path.iterdir()) == []


def test_a_clip_given_up_or_left_by_a_closed_window_leaves_nothing(tmp_path: Path) -> None:
    other = tmp_path / "goal.mp4.part"
    other.write_bytes(b"someone else's")
    files = files_for(str(tmp_path / "goal.mp4"))
    ident = files.clip_open("goal.mp4")["id"]
    files.clip_write(ident, piece(b"half"))
    assert len(list(tmp_path.iterdir())) == 2
    assert files.clip_close(ident, False) == {"dropped": True}
    assert list(tmp_path.iterdir()) == [other]
    ident = files.clip_open("goal.mp4")["id"]
    files.clip_write(ident, piece(b"half"))
    [closed] = files._window.events.closed.hooks
    closed()
    assert list(tmp_path.iterdir()) == [other] and other.read_bytes() == b"someone else's"
    assert "error" in files.clip_write(ident, piece(b"the rest"))
    assert "error" in files.clip_close(ident, True), "a clip with no piece has nothing to save"


def test_a_folder_that_cannot_be_written_and_a_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = files_for(str(tmp_path / "gone" / "goal.mp4"))
    assert "error" in files.clip_write(files.clip_open("goal.mp4")["id"], piece(b"x"))
    # On Windows a video player keeps the clip it shows from being replaced.
    taken = tmp_path / "goal.mp4"
    taken.write_bytes(b"playing")
    files = files_for(str(taken))
    ident = files.clip_open("goal.mp4")["id"]
    files.clip_write(ident, piece(b"new"))
    replace = Path.replace

    def held(self: Path, target: Any) -> Path:
        if Path(target) == taken:
            raise PermissionError("in use")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", held)
    assert files.clip_close(ident, True) == {"saved": str(tmp_path / "goal (2).mp4")}
    assert (tmp_path / "goal (2).mp4").read_bytes() == b"new" and taken.read_bytes() == b"playing"
    assert len(list(tmp_path.iterdir())) == 2


def test_only_a_saved_clip_is_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[Path] = []
    monkeypatch.setattr(clips, "reveal", shown.append)
    files = files_for(str(tmp_path / "goal.mp4"))
    ident = files.clip_open("goal.mp4")["id"]
    files.clip_write(ident, piece(b"x"))
    assert "error" in files.clip_show(ident) and "error" in files.clip_show(str(tmp_path / "goal.mp4"))
    files.clip_close(ident, True)
    assert files.clip_show(ident) == {"shown": str(tmp_path / "goal.mp4")} and shown == [
        tmp_path / "goal.mp4"
    ]
    (tmp_path / "goal.mp4").unlink()
    assert "error" in files.clip_show(ident)


# ---------- reading an MP4 file ----------

INSIDE = {"moov", "trak", "mdia", "minf", "dinf", "stbl", "edts"}


def boxes(data: bytes, start: int = 0) -> dict[str, tuple[int, bytes]]:
    """Every box by its name: where its content begins in the file, and the content."""
    found: dict[str, tuple[int, bytes]] = {}
    at = 0
    while at < len(data):
        [size] = struct.unpack_from(">I", data, at)
        name = data[at + 4 : at + 8].decode("ascii")
        assert 8 <= size <= len(data) - at, f"{name} fits where it stands"
        assert name not in found
        found[name] = (start + at + 8, data[at + 8 : at + size])
        if name in INSIDE:
            found.update(boxes(data[at + 8 : at + size], start + at + 8))
        at += size
    return found


def numbers(box: bytes, start: int = 4) -> list[int]:
    return [
        number for (number,) in struct.iter_unpack(">I", box[start : start + (len(box) - start) // 4 * 4])
    ]


def frames_in(file: bytes) -> tuple[dict[str, tuple[int, bytes]], list[bytes]]:
    """The boxes of a clip and its frames, as its own index finds them."""
    found = boxes(file)
    assert list(found)[:2] == ["ftyp", "moov"] and list(found)[-1] == "mdat", "the index comes first"
    sizes = numbers(found["stsz"][1])[2:]
    places = numbers(found["stco"][1])[1:]
    assert len(sizes) == len(places) == numbers(found["stsz"][1])[1]
    begin, content = found["mdat"]
    assert places[0] == begin and sum(sizes) == len(content), "the frames fill the file's data exactly"
    assert all(b == a + size for a, size, b in zip(places, sizes, places[1:], strict=False))
    return found, [file[place : place + size] for place, size in zip(places, sizes, strict=True)]


# ---------- the page ----------


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Any, list[str]]]:
    """One page for every test here: a made-up game of 72 s with a goal by Blue at 0:24, set back for the next
    kick-off at once, and one by Orange at 0:48. Clips are filmed small, the shipped sizes put back after."""
    sync_api = pytest.importorskip("playwright.sync_api")
    page = tmp_path_factory.mktemp("clip") / "game.html"
    page.write_text(viewer.page(played_game(72.0)), encoding="utf-8")
    problems: list[str] = []
    with sync_api.sync_playwright() as play:
        browser = chromium(sync_api, play)
        try:
            tab = open_tab(browser, problems)
            tab.goto(page.as_uri())
            tab.wait_for_function("typeof NV !== 'undefined' && NV.frames > 2", timeout=120_000)
            tab.evaluate("NV.ui.dismissHint()")
            yield tab, problems
        finally:
            browser.close()


@pytest.fixture
def tab(shared: tuple[Any, list[str]]) -> Iterator[Any]:
    """The shared page, paused at 0:26 with no panel open."""
    page, problems = shared
    page.evaluate(
        "() => { NV.clip.close(); NV.cams.set('broadcast'); NV.player.playing = false; NV.player.seek(26);"
        " document.activeElement.blur(); }"
    )
    yield page
    assert problems == []


@pytest.fixture
def filming(tab: Any) -> Iterator[Any]:
    """The shared page set to film at 320 by 180."""
    if not tab.evaluate("NV.clip.encodable(1920, 1080, 8e6)"):
        pytest.skip("this browser has no H.264 encoder")
    shapes = tab.evaluate("JSON.stringify(NV.clip.SHAPES)")
    tab.evaluate(
        "() => { Object.assign(NV.clip.SHAPES, { wide: { w: 320, h: 180 }, tall: { w: 180, h: 320 } });"
        " NV.clip.open(true); }"
    )
    yield tab
    tab.evaluate("(shapes) => Object.assign(NV.clip.SHAPES, JSON.parse(shapes))", shapes)
    tab.evaluate("() => { delete NV.options.clip; NV.clip.choice.shape = 'wide'; NV.clip.close(); }")


def taken(tab: Any) -> list[float]:
    return tab.evaluate("(({ from, to, hold }) => [from, to, hold].map((s) => +s.toFixed(2)))(NV.clip.range)")


def press(tab: Any, name: str) -> None:
    tab.click(f".nv-clip button:text-is('{name}')")


def said(tab: Any) -> str:
    return tab.text_content(".nv-clip-say")


SAVE = ".nv-clip .nv-big"
DONE = "!NV.clip.saving"


def units(*parts: bytes) -> str:
    """Pieces of an H.264 stream with the marks between them (a long one, then short ones)."""
    return base64.b64encode(b"\0\0\0\1" + b"\0\0\1".join(parts)).decode()


def written(tab: Any, frames: list[tuple[str, bool, int]]) -> bytes:
    """What the page's MP4 writer makes of `frames`: (the encoder's bytes, stands alone, microseconds)."""
    return base64.b64decode(
        tab.evaluate(
            """async (frames) => {
              const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
              const out = NV.mp4.writer({ width: 320, height: 180, fps: 60 });
              const colour = { primaries: 'bt709', transfer: 'bt709', matrix: 'bt709', fullRange: false };
              for (const [data, key, at] of frames) out.add(bytes(data), key, at, key ? colour : null);
              const file = new Uint8Array(await new Blob(out.file()).arrayBuffer());
              return btoa(String.fromCharCode(...file));
            }""",
            [list(frame) for frame in frames],
        )
    )


SPS, PPS = b"\x67\x64\x00\x2a\xac\x72", b"\x68\xee\x38"  # High profile, level 4.2


def test_the_mp4_writer_makes_a_file_whose_index_finds_every_frame(tab: Any) -> None:
    pictures = [b"\x65" + bytes([7]) * 300, b"\x41\x9a\x00\x00\x03\x01", b"\x41" + b"\xaa" * 40]
    file = written(
        tab,
        [
            (units(b"\x09\xf0", SPS, PPS, pictures[0]), True, 0),
            (units(b"\x09\xf0", pictures[1]), False, 16_667),
            # Two slices of one picture, and zeros before the next mark that belong to nobody.
            (units(pictures[2] + b"\0", b"\x41\x01"), False, 33_333),
        ],
    )
    found, frames = frames_in(file)

    def sized(*parts: bytes) -> bytes:
        return b"".join(struct.pack(">I", len(part)) + part for part in parts)

    assert frames == [sized(pictures[0]), sized(pictures[1]), sized(pictures[2], b"\x41\x01")]
    assert numbers(found["stts"][1]) == [1, 3, 1500], "3 frames of 1500/90000 s: 60 a second"
    assert numbers(found["stss"][1]) == [1, 1], "the first frame is the key frame"
    assert numbers(found["mdhd"][1])[2:4] == [90_000, 4500]
    assert "ctts" not in found and "edts" not in found
    assert numbers(found["tkhd"][1])[-2:] == [320 << 16, 180 << 16]
    look = found["stsd"][1]
    at = look.index(b"avcC") + 4
    assert look[at : at + 6] == b"\x01\x64\x00\x2a\xff\xe1"
    assert look[at + 6 :].startswith(
        struct.pack(">H", len(SPS)) + SPS + b"\x01" + struct.pack(">H", len(PPS)) + PPS
    )
    assert b"colrnclx" + struct.pack(">HHHB", 1, 1, 1, 0) in look


def test_frames_an_encoder_gives_out_of_order_keep_their_times(tab: Any) -> None:
    order = [0, 2, 1, 3]
    file = written(
        tab,
        [
            (units(*([SPS, PPS, b"\x65\x01"] if k == 0 else [b"\x41", bytes([0x41, k])])), k == 0, k * 16_667)
            for k in order
        ],
    )
    found, frames = frames_in(file)
    assert len(frames) == 4
    counts_and_shifts = numbers(found["ctts"][1])[1:]
    shifts = counts_and_shifts[1::2]
    assert counts_and_shifts[::2] == [1] * 4
    [_, _, late, _] = numbers(found["elst"][1])
    shown = [n * 1500 + shift - late for n, shift in enumerate(shifts)]
    assert shown == [k * 1500 for k in order]
    assert min(shifts) == 0


def test_the_shapes_and_the_file_sizes_offered(tab: Any) -> None:
    assert tab.evaluate("NV.clip.SHAPES") == {"wide": {"w": 1920, "h": 1080}, "tall": {"w": 1080, "h": 1920}}
    tab.keyboard.press("c")
    note = tab.text_content(".nv-clip-form .nv-camset-note")
    assert "0:16.0 to 0:26.0, 10.0 seconds. 1920 x 1080, about 9.2 MB" in note, "under Discord's 10 MB"
    press(tab, "Tall")
    press(tab, "Best picture")
    note = tab.text_content(".nv-clip-form .nv-camset-note")
    assert "1080 x 1920, about 20 MB" in note and "training" not in note
    assert tab.evaluate("NV.prefs.clip") == {"shape": "tall", "size": "best"}, "remembered"
    press(tab, "Wide")
    press(tab, "Small file")
    tab.evaluate("NV.options.clip = { training: () => true }")
    press(tab, "Last 10 s")
    assert "A bot is training on this PC" in tab.text_content(".nv-clip-form .nv-camset-note")
    tab.evaluate("delete NV.options.clip")


def test_which_stretch_is_taken(tab: Any) -> None:
    tab.keyboard.press("c")
    assert taken(tab) == [16, 26, 0]
    press(tab, "This goal")
    assert taken(tab) == [16, 24, 2], "8 s before Blue's goal, then a still: the game is set back at once"
    tab.evaluate("NV.player.seek(70)")
    press(tab, "This goal")
    assert taken(tab) == [40, 50, 0], "Orange's goal plays on for 2 s"
    goals = tab.evaluate("NV.rec.goals")
    tab.evaluate("() => { NV.rec.goals.length = 0; NV.clip.open(false); NV.clip.open(true); }")
    press(tab, "This play")
    assert taken(tab)[:1] == [24.02] and taken(tab)[1] == pytest.approx(71.98, abs=0.02), (
        "from the kick-off on"
    )
    tab.evaluate("(goals) => { NV.rec.goals.push(...goals); }", goals)

    tab.evaluate("NV.player.seek(30)")
    press(tab, "End here")
    assert taken(tab) == [24.02, 30, 0]
    tab.evaluate("NV.player.seek(29.9)")
    press(tab, "Start here")
    assert taken(tab) == [29.9, 30.4, 0], "never under half a second"
    tab.evaluate("NV.player.seek(71)")
    press(tab, "End here")
    tab.evaluate("NV.player.seek(1)")
    press(tab, "Start here")
    assert taken(tab) == [1, 61, 0], "never over a minute"
    tab.evaluate("NV.player.seek(0)")
    press(tab, "End here")
    assert taken(tab) == [0, 0.5, 0]

    # Dragging the yellow end that stands at half a second to the middle of the timeline.
    edge, line = tab.locator(".nv-clip-edge >> nth=1"), tab.locator("[data-nv=timeline]").bounding_box()
    tab.wait_for_timeout(300)
    at = edge.bounding_box()
    tab.mouse.move(at["x"] + at["width"] / 2 + 3, at["y"] + 10)
    tab.mouse.down()
    tab.mouse.move(line["x"] + line["width"] / 2, at["y"] + 10, steps=3)
    tab.mouse.up()
    assert taken(tab)[0] == 0 and taken(tab)[1] == pytest.approx(36, abs=0.5)
    assert tab.evaluate("NV.player.t") == pytest.approx(36, abs=0.5), "the picture follows the end"


def test_the_panel_closes_by_escape_and_with_the_controls(tab: Any) -> None:
    for close in ("Escape", "c", "h"):
        tab.keyboard.press("c")
        assert tab.is_visible(".nv-clip") and tab.is_visible(".nv-clip-span")
        tab.keyboard.press(close)
        assert not tab.is_visible(".nv-clip") and not tab.is_visible(".nv-clip-span")
    tab.keyboard.press("c")
    assert tab.is_visible(".nv-clip") and tab.is_visible("[data-nv=clipButton]"), "hidden controls come back"
    tab.click('[data-nv="camSettings"], .nv-gear')
    assert not tab.is_visible(".nv-clip"), "one panel at a time"
    tab.keyboard.press("Escape")
    tab.keyboard.press("c")
    tab.click(".nv-practice-open")
    assert tab.is_visible("[data-nv=practice]") and not tab.is_visible(".nv-clip"), "Practice too"
    tab.click("[data-nv=clipButton]")
    assert tab.is_visible(".nv-clip") and not tab.is_visible("[data-nv=practice]")
    # Reached with Tab: the keyboard goes back to the viewer, not to the page, so the next key works.
    for key in ("Enter", "c"):
        tab.focus(".nv-clip button:text-is('Close')")
        tab.keyboard.press(key)
        assert not tab.is_visible(".nv-clip") and tab.evaluate("document.activeElement === NV.host"), key
        tab.keyboard.press("c")
    tab.keyboard.press("Escape")


def test_a_browser_without_an_encoder_says_so_before_anything_is_chosen(tab: Any) -> None:
    tab.evaluate("() => { window.__encoder = VideoEncoder; window.VideoEncoder = undefined; }")
    try:
        tab.keyboard.press("c")
        tab.wait_for_function("document.querySelector('.nv-clip-say').textContent !== ''")
        assert said(tab) == "This browser cannot make clips. Open the game's page in Chrome or Edge."
        assert tab.is_disabled(SAVE)
    finally:
        tab.evaluate("() => { window.VideoEncoder = window.__encoder; }")


def test_a_page_that_follows_a_run_waits_for_the_clip_panel(tab: Any, tmp_path: Path) -> None:
    """At the end of its game such a page loads itself again, which would lose the clip of that game."""
    file = tmp_path / "newest.html"
    file.write_text(viewer.page({**played_game(3.0), "follow": True}), encoding="utf-8")
    page = tab.context.browser.new_page(viewport={"width": 640, "height": 400})
    try:
        page.goto(file.as_uri())
        page.wait_for_function("typeof NV !== 'undefined' && NV.frames > 2", timeout=120_000)
        page.evaluate("() => { window.__same = true; NV.ui.dismissHint(); NV.clip.open(true); }")
        page.evaluate("() => { NV.player.seek(2.8); NV.player.playing = true; }")
        page.wait_for_function("NV.player.t === NV.player.duration")
        page.wait_for_timeout(2500)
        assert page.evaluate("window.__same") is True and page.is_visible(".nv-clip")
        page.keyboard.press("Escape")
        page.wait_for_function("!window.__same && typeof NV !== 'undefined' && NV.frames > 2", timeout=60_000)
    finally:
        page.close()


@pytest.mark.parametrize("closes", [False, True], ids=["a page", "the dashboard"])
def test_the_tool_buttons_leave_the_score_alone_at_every_width(tab: Any, closes: bool) -> None:
    """In the dashboard a Close button stands beside the others."""
    tab.evaluate("(closes) => { document.querySelector('[data-nv=close]').hidden = !closes; }", closes)
    labels, logos = [], []
    try:
        for width in (1440, 1340, 1280, 1200, 1100, 1040, 960, 900, 800, 720):
            tab.set_viewport_size({"width": width, "height": 640})
            tab.wait_for_function("(w) => NV.host.clientWidth === w", arg=width)
            tab.wait_for_timeout(200)
            logo, begin, end, tools = tab.evaluate(
                "(() => { const at = (name) => document.querySelector(name).getBoundingClientRect();"
                " return [at('.nv-logo').right, at('.nv-score').left, at('.nv-score').right,"
                " at('.nv-tools').left]; })()"
            )
            assert logo <= begin and end <= tools, f"{width} px: {logo:.0f} {begin:.0f} {end:.0f} {tools:.0f}"
            labels += [width] * tab.is_visible("[data-nv=clipButton] .nv-tool-label")
            logos += [width] * tab.is_visible(".nv-logo")
    finally:
        tab.evaluate("() => { document.querySelector('[data-nv=close]').hidden = true; }")
        tab.set_viewport_size({"width": 640, "height": 400})
    assert labels == ([1440] if closes else [1440, 1340, 1280, 1200])
    assert logos == [
        width for width in (1440, 1340, 1280, 1200, 1100, 1040, 960) if not closes or width > 1040
    ]


def test_a_score_that_grows_gets_its_room_without_an_error(tab: Any) -> None:
    """The browser reports a size changed in the middle of its measuring as an error of the page's own, which
    before the first picture reads as "The 3D view could not start"."""
    tight = "document.querySelector('.nv-root').classList.contains('nv-tight')"
    try:
        tab.set_viewport_size({"width": 1190, "height": 640})
        tab.wait_for_function("NV.host.clientWidth === 1190")
        tab.wait_for_timeout(200)
        assert tab.evaluate(tight) is False
        tab.evaluate(
            "() => { window.__errors = []; addEventListener('error', (e) => window.__errors.push(e.message));"
            " document.querySelector('.nv-score').style.width = '400px'; }"
        )
        tab.wait_for_function(tight, timeout=10_000)
        tab.wait_for_timeout(200)
        assert tab.evaluate("window.__errors") == []
    finally:
        tab.evaluate("() => { document.querySelector('.nv-score').style.width = ''; }")
        tab.set_viewport_size({"width": 640, "height": 400})


STATE = """[NV.renderer.domElement.width, NV.renderer.domElement.height, NV.post.info().tier,
  NV.post.info().auto, NV.post.info().scale, +NV.player.t.toFixed(3), NV.player.playing,
  NV.camera.aspect.toFixed(3), NV.cams.mode,
  NV.host.classList.contains('nv-filming'), document.querySelector('[data-nv=ui]').inert]"""


def test_a_clip_of_a_goal_is_whole_and_the_viewer_carries_on_where_it_was(
    filming: Any, tmp_path: Path
) -> None:
    tab = filming
    press(tab, "This goal")
    # Its last 0.3 s and 0.2 s of the still after it, with every step it films noted.
    tab.evaluate(
        "() => { const { range } = NV.clip; range.from = range.to - 0.3; range.hold = 0.2;"
        " window.__steps = []; window.__goals = 0; NV.on('goal', () => { window.__goals += 1; });"
        " const step = NV.step;"
        " NV.step = (...a) => { const world = step(...a);"
        "   if (NV.clip.busy) window.__steps.push([world.frame, world.score.join('-')]); return world; }; }"
    )
    before = tab.evaluate(STATE)
    with tab.expect_download(timeout=240_000) as download:
        tab.click(SAVE)
    tab.wait_for_function(DONE)
    assert re.fullmatch(r"a-made-up-game-\d{8}-\d{6}\.mp4", download.value.suggested_filename)
    assert re.fullmatch(r"Saved as a-made-up-game-.*\.mp4 \(\d+\.\d MB\), in your downloads\.", said(tab))
    assert tab.evaluate(STATE) == before
    steps = tab.evaluate("window.__steps")
    assert len(steps) == 90 + 30, "1.5 s unseen, then the clip"
    assert steps[-1] == [1440, "1-0"] and tab.evaluate("window.__goals") == 1, "it reaches the goal"

    download.value.save_as(tmp_path / "clip.mp4")
    file = (tmp_path / "clip.mp4").read_bytes()
    found, frames = frames_in(file)
    assert len(frames) == 30 and all(frames), "every picture is in the file"
    assert numbers(found["stts"][1]) == [1, 30, 1500]
    # The browser plays it, and the score at its end is Blue's: a blue block and an orange one at the top.
    shown = tab.evaluate(
        """async (text) => {
          const video = document.createElement('video');
          video.muted = true;
          video.src = 'data:video/mp4;base64,' + text;
          await new Promise((done, fail) => {
            video.onloadeddata = done;
            video.onerror = () => fail(video.error.message);
          });
          await new Promise((done) => { video.onseeked = done; video.currentTime = 0.49; });
          const ctx = new OffscreenCanvas(320, 180).getContext('2d');
          ctx.drawImage(video, 0, 0);
          const at = (x, y) => [...ctx.getImageData(x, y, 1, 1).data.slice(0, 3)];
          return [video.videoWidth, video.videoHeight, video.duration, at(147, 7), at(173, 7)];
        }""",
        base64.b64encode(file).decode(),
    )
    assert shown[:3] == [320, 180, 0.5]
    blue, orange = shown[3:]
    assert blue[2] > 200 > 160 > blue[0] and orange[0] > 200 > 100 > orange[2], (blue, orange)


def test_cancel_works_from_the_keyboard_and_nothing_else_does(filming: Any) -> None:
    tab = filming
    downloads: list[Any] = []
    tab.on("download", lambda download: downloads.append(download))
    for key in ("Enter", " ", "Escape"):
        tab.evaluate("Object.assign(NV.clip.range, { from: 5, to: 20, hold: 0 })")
        tab.focus(SAVE)
        tab.keyboard.press("Enter")
        tab.wait_for_function("NV.clip.busy", timeout=60_000)
        assert tab.evaluate("document.activeElement.textContent") == "Cancel"
        for ignored in ("3", "h", "l", "c", "ArrowLeft"):
            tab.keyboard.press(ignored)
        assert tab.evaluate("[NV.cams.mode, NV.clip.busy, NV.host.classList.contains('nv-hidden')]") == [
            "broadcast",
            True,
            False,
        ], f"a camera key does not change the clip ({key!r} next)"
        tab.keyboard.press(key)
        tab.wait_for_function(DONE, timeout=60_000)
        assert said(tab) == "Cancelled. Nothing was saved.", key
        assert tab.evaluate("document.activeElement === document.querySelector('.nv-clip .nv-big')")
        assert tab.evaluate("NV.player.t") == 26
    # Started with the mouse, a stray Space does not give the clip up; Escape and a click on Cancel do.
    tab.evaluate("Object.assign(NV.clip.range, { from: 5, to: 20, hold: 0 })")
    tab.click(SAVE)
    tab.wait_for_function("NV.clip.busy", timeout=60_000)
    tab.keyboard.press(" ")
    tab.wait_for_timeout(300)
    assert tab.evaluate("[NV.clip.busy, NV.player.playing]") == [True, False]
    press(tab, "Cancel")
    tab.wait_for_function(DONE, timeout=60_000)
    assert said(tab) == "Cancelled. Nothing was saved." and downloads == []


def test_a_window_that_cannot_download_writes_the_clip_itself(
    filming: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tab = filming
    shown: list[Path] = []
    monkeypatch.setattr(clips, "reveal", shown.append)
    file = tmp_path / "my clip.mp4"
    files = files_for((str(file),))
    tab.expose_function("clipCall", lambda name, args: getattr(files, f"clip_{name}")(*args))
    tab.evaluate(
        "NV.options.clip = Object.fromEntries(['open', 'write', 'close', 'show'].map((name) =>"
        " [name, (...args) => window.clipCall(name, args)]))"
    )
    press(tab, "Tall")
    tab.evaluate("Object.assign(NV.clip.range, { from: 2, to: 2.5, hold: 0 })")
    tab.click(SAVE)
    tab.wait_for_function(DONE, timeout=240_000)
    assert said(tab).startswith(f"Saved: {file} (")
    found, frames = frames_in(file.read_bytes())
    assert numbers(found["tkhd"][1])[-2:] == [180 << 16, 320 << 16], "filmed tall"
    assert len(frames) == 30 and list(tmp_path.iterdir()) == [file]
    press(tab, "Show the file")
    tab.wait_for_timeout(200)
    assert shown == [file]

    # The dialog closed: nothing is filmed. A piece that cannot be written: said, and nothing is left.
    files._window.answer = None
    tab.evaluate("() => { window.__seeks = 0; NV.on('seek', () => { window.__seeks += 1; }); }")
    tab.click(SAVE)
    tab.wait_for_function(DONE, timeout=60_000)
    assert said(tab) == "" and tab.evaluate("window.__seeks") == 0
    files._window.answer = str(tmp_path / "no such folder" / "clip.mp4")
    tab.click(SAVE)
    tab.wait_for_function(DONE, timeout=240_000)
    assert said(tab).startswith("The clip was not saved: ") and list(tmp_path.iterdir()) == [file]


def test_an_encoder_that_loses_pictures_is_tried_once_more_on_the_processor(filming: Any) -> None:
    tab = filming
    tab.evaluate(
        """() => {
          window.__encoder = VideoEncoder;
          window.__asked = [];
          window.VideoEncoder = class extends VideoEncoder {
            configure(config) {
              super.configure(config);
              window.__asked.push(config.hardwareAcceleration);
              this.kept = window.__broken || config.hardwareAcceleration !== 'prefer-software' ? 5 : 1e9;
            }
            encode(...args) { if (this.kept-- > 0) super.encode(...args); }
          };
        }"""
    )
    try:
        tab.evaluate("Object.assign(NV.clip.range, { from: 2, to: 2.5, hold: 0 })")
        with tab.expect_download(timeout=240_000) as download:
            tab.click(SAVE)
        assert len(frames_in(Path(download.value.path()).read_bytes())[1]) == 30
        tab.wait_for_function(DONE)
        assert tab.evaluate("window.__asked") == ["no-preference", "prefer-software"]
        tab.evaluate("window.__broken = true")
        tab.click(SAVE)
        tab.wait_for_function(DONE, timeout=240_000)
        assert said(tab) == "The clip was not saved: the video encoder kept 5 of 30 pictures"
        assert tab.evaluate("[NV.clip.busy, NV.player.t]") == [False, 26]
    finally:
        tab.evaluate("() => { window.VideoEncoder = window.__encoder; delete window.__broken; }")
