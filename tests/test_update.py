"""`nitro update`: the installed version, the check against GitHub (answered here, never asked for real), the
update of a folder from the release's archive (the release's files are written and those it dropped removed,
nothing of the user's is touched, files the user changed are copied first), the update of a git checkout
(refused with local changes), and the refusal while a bot trains."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import zipfile
from collections.abc import Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from nitro import swap, update
from nitro.cli import build_parser, main
from nitro.dashboard import bots
from test_dashboard import make_bot

PROJECT = Path(__file__).resolve().parents[1]
CARGO = '[workspace]\nmembers = []\n\n[workspace.package]\nversion = "{version}"\nedition = "2024"\n'


def release_answer(version: str, body: str = "## Faster replays\n\n* Twice as fast\n* Fewer files") -> bytes:
    return json.dumps(
        {
            "tag_name": f"v{version}",
            "published_at": "2026-12-01T10:00:00Z",
            "body": body,
            "html_url": f"https://github.com/{update.REPO}/releases/tag/v{version}",
        }
    ).encode()


def http_error(code: int, remaining: str = "") -> urllib.error.HTTPError:
    headers = Message()
    if remaining:
        headers["X-RateLimit-Remaining"] = remaining
    return urllib.error.HTTPError(
        update.LATEST, code, "Not Found" if code == 404 else "Forbidden", headers, None
    )


class GitHub:
    """Stands in for GitHub: each URL's answer (bytes, or an exception to raise), and the URLs asked."""

    def __init__(self, answers: dict[str, bytes | Exception]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, url: str, seconds: float) -> bytes:
        self.asked.append(url)
        assert seconds <= update.DOWNLOAD_SECONDS
        answer = self.answers.get(url, http_error(404))
        if isinstance(answer, Exception):
            raise answer
        return answer


def archive(version: str, files: dict[str, str]) -> bytes:
    """A source archive as GitHub makes one: every file under one top folder."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as zipped:
        zipped.writestr(f"NitroLearn-{version}/", "")
        for name, text in files.items():
            zipped.writestr(f"NitroLearn-{version}/{name}", text)
    return data.getvalue()


def release_files(version: str, changes: dict[str, str] | None = None) -> dict[str, str]:
    """What a release ships (a few of NitroLearn's files), with `changes` on top."""
    files = {
        "Cargo.toml": CARGO.format(version=version),
        "tools/install_steps.py": (PROJECT / "tools" / "install_steps.py").read_text(encoding="utf-8"),
        ".gitignore": (PROJECT / ".gitignore").read_text(encoding="utf-8"),
        "README.md": "NitroLearn\n",
        "python/nitro/trainer.py": f"VERSION = {version!r}\n",
        "python/nitro/removed_later.py": "OLD = True\n",
        "configs/presets/starter.toml": "[run]\nseed = 1\n",
    }
    files.update(changes or {})
    return files


def installed(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(text.encode("utf-8"))  # LF, as the release archives have, on Windows too
    return root


# ---------- versions and the check ----------
def test_the_installed_version_is_cargo_tomls_as_the_installer_reads_it(tmp_path: Path) -> None:
    root = installed(tmp_path, release_files("1.0.0"))
    assert update.installed_version(root) == "1.0.0"
    assert update.installed_version(PROJECT) == update._install_steps(PROJECT).project_version(PROJECT)
    (root / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    with pytest.raises(update.UpdateError, match="own files are missing") as caught:
        update.installed_version(root)
    assert "installed version could not be read: Cargo.toml" in caught.value.details
    order = ["0.9.9", "1.0.0-rc1", "1.0.0", "1.0.1", "1.9.2", "1.10.0", "2.0"]
    assert sorted(order, key=update.version_key) == order


@pytest.mark.parametrize(
    ("latest", "state", "line"),
    [
        ("1.1.0", "newer", "You have 1.0.0. NitroLearn 1.1.0 is out (1 December 2026)."),
        ("1.0.0", "same", "You have 1.0.0, the newest version."),
        ("0.9.0", "older", "You have 1.0.0, newer than the newest release (0.9.0)."),
    ],
)
def test_the_check_compares_the_newest_release_with_this_folder(
    tmp_path: Path, latest: str, state: str, line: str
) -> None:
    root = installed(tmp_path, release_files("1.0.0"))
    github = GitHub({update.LATEST: release_answer(latest)})
    found = update.check(root, github)
    assert (found.state, found.line, found.installed) == (state, line, "1.0.0")
    assert github.asked == [update.LATEST], "one request, to GitHub's API"
    assert found.release.notes == "Faster replays\n- Twice as fast\n- Fewer files", (
        "the notes' first lines, plain"
    )
    assert found.release.page.startswith("https://github.com/") and not found.git and found.blocked == ""
    assert found.view()["line"] == line and found.view()["release"]["version"] == latest


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (http_error(404), "no release was found"),
        (http_error(403, remaining="0"), "only a few checks an hour"),
        (http_error(429), "only a few checks an hour"),
        (http_error(403), "A firewall on this network may block it"),
        (http_error(500), "GitHub has a problem of its own"),
        (urllib.error.URLError(OSError("Name or service not known")), "no answer from the internet"),
        (urllib.error.URLError(ssl.SSLError("CERTIFICATE_VERIFY_FAILED")), "blocks the secure connection"),
        (TimeoutError("timed out"), "no answer from the internet"),
        (b"<html>not json", "If this wifi asks you to log in"),
        (b'{"tag_name": "nightly"}', "something else answered in place of GitHub"),
    ],
)
def test_a_check_that_cannot_be_answered_says_so_plainly(
    tmp_path: Path, answer: bytes | Exception, said: str
) -> None:
    root = installed(tmp_path, release_files("1.0.0"))
    with pytest.raises(update.UpdateError) as caught:
        update.check(root, GitHub({update.LATEST: answer}))
    assert str(caught.value).startswith("Could not check for updates: ") and said in str(caught.value)
    assert caught.value.details and caught.value.details not in str(caught.value), "raw words: behind Details"


def test_a_request_names_no_one_and_has_a_short_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Answer(io.BytesIO):
        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def urlopen(request: Any, timeout: float) -> Answer:
        seen.update(url=request.full_url, headers=dict(request.header_items()), timeout=timeout)
        return Answer(b"{}")

    monkeypatch.setattr(update.urllib.request, "urlopen", urlopen)
    assert update.fetch(update.LATEST, update.CHECK_SECONDS) == b"{}"
    assert seen["url"] == "https://api.github.com/repos/AverageCoderx/NitroLearn/releases/latest"
    assert seen["headers"]["User-agent"] == "NitroLearn-updater" and seen["timeout"] <= 10
    assert set(seen["headers"]) == {"User-agent", "Accept"}, "nothing else about the asker"


# ---------- a folder from the release's archive ----------
def user_things(root: Path) -> dict[str, bytes]:
    """Files of the user's in a NitroLearn folder, from every kind the update must keep."""
    things = {
        "runs/my-bot/run.json": b"{}",
        "runs/my-bot/checkpoints/000000001000/state.pt": b"save",
        "bots/my-bot/bot.toml": b"[settings]",
        "saves/old.pt": b"save",
        "ab/a-vs-b/results.csv": b"1",
        "wandb/run-1/files": b"w",
        "replays/match.replay": b"r",
        "elsewhere/match.replay": b"r",
        "recordings/game.rlpr.zst": b"z",
        "my-settings/my-bot.toml": b"[run]",
        "packs/my-bot.nitropack.zip": b"pk",
        "my-bot.nitropack.zip": b"pk",
        "collision_meshes/soccar/mesh_0.cmf": b"m",
        ".venv/pyvenv.cfg": b"home = x",
        ".tools/shortcuts.json": b"{}",
        ".tools/prebuilt/nitro_bot": b"exe",
        ".cache/uv/x": b"c",
        ".scratch/notes.txt": b"n",
        "target/release/x": b"t",
        "python/nitro/_core.abi3.so": b"core",
        "python/nitro/_core.pyd": b"core",
        "notes-of-mine.txt": b"mine",
        "configs/presets/my-own-preset.toml": b"[run]\nseed = 9\n",
    }
    for name, data in things.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return things


def test_an_update_from_the_archive_writes_only_the_releases_files_and_keeps_everything_of_the_users(
    tmp_path: Path,
) -> None:
    root = installed(tmp_path / "NitroLearn", release_files("1.0.0"))
    mine = user_things(root)
    (root / "configs/presets/starter.toml").write_text("[run]\nseed = 2  # mine\n", encoding="utf-8")
    new = release_files(
        "1.1.0",
        {
            "python/nitro/trainer.py": "VERSION = '1.1.0'\n",
            "python/nitro/added.py": "NEW = True\n",
            "configs/presets/starter.toml": "[run]\nseed = 5\n",
            # A release never holds these (git ignores them); if one did, the user's copy would stay.
            "runs/my-bot/run.json": '{"from": "release"}',
            "my-settings/my-bot.toml": "[release]",
            "notes-of-mine.txt": "the release's notes",
        },
    )
    del new["python/nitro/removed_later.py"]
    github = GitHub(
        {
            update.LATEST: release_answer("1.1.0"),
            update.ARCHIVE.format(version="1.1.0"): archive("1.1.0", new),
            update.ARCHIVE.format(version="1.0.0"): archive("1.0.0", release_files("1.0.0")),
        }
    )
    said: list[str] = []
    result = tmp_path / "result.json"
    ran: list[list[str]] = []
    code = update.command(
        root,
        root / "runs",
        yes=True,
        installer="now",
        result=result,
        get=github,
        say=said.append,
        run_installer=lambda command, cwd: ran.append(command) or 0,
    )
    assert code == 0, said
    assert update.installed_version(root) == "1.1.0"
    assert (root / "python/nitro/trainer.py").read_text(encoding="utf-8") == "VERSION = '1.1.0'\n"
    assert (root / "python/nitro/added.py").read_text(encoding="utf-8") == "NEW = True\n"
    assert (root / "configs/presets/starter.toml").read_text(encoding="utf-8") == "[run]\nseed = 5\n"
    assert not (root / "python/nitro/removed_later.py").exists(), "the new version no longer has it"
    assert json.loads(result.read_text(encoding="utf-8"))["removed"] == ["python/nitro/removed_later.py"]
    for name, data in mine.items():
        if name != "notes-of-mine.txt":
            assert (root / name).read_bytes() == data, f"{name} is the user's"
    backup = root / ".tmp/update/replaced/1.0.0"
    assert (backup / "configs/presets/starter.toml").read_text(
        encoding="utf-8"
    ) == "[run]\nseed = 2  # mine\n"
    assert (backup / "notes-of-mine.txt").read_bytes() == b"mine", (
        "a file the release also ships: copied first"
    )
    assert (root / "notes-of-mine.txt").read_text(encoding="utf-8") == "the release's notes"
    assert not (backup / "python/nitro/trainer.py").exists(), "changed by the release only: no copy"
    data = json.loads(result.read_text(encoding="utf-8"))
    assert (data["old"], data["new"], data["how"], data["installer"]) == ("1.0.0", "1.1.0", "files", "done")
    assert sorted(data["replaced"]) == ["configs/presets/starter.toml", "notes-of-mine.txt"]
    assert "runs/my-bot/run.json" in data["kept"] and "my-settings/my-bot.toml" in data["kept"]
    assert data["added"] == ["python/nitro/added.py"]
    assert ran == [update.installer_command(root, dev=update.developer_install())]
    assert ran[0][:2] == ["bash", str(root / "install.sh")] or sys.platform == "win32"
    assert not (root / ".tmp/update/new").exists() and not (root / ".tmp/update/old").exists()
    assert said[-1] == "Updated from 1.0.0 to 1.1.0. Close NitroLearn and open it again to use it."


def test_files_the_new_version_dropped_go_but_never_the_users(tmp_path: Path) -> None:
    """Only files the installed release shipped and the new one does not are removed: one the user changed
    is kept in the backup first, a name that only changed case stays (one file on Windows), the user's
    folders are never touched, and empty folders left behind go."""
    old = release_files("1.0.0", {"python/nitro/gone/old.py": "X = 1\n", "docs/Guide.md": "guide\n"})
    old |= {"configs/presets/dropped.toml": "[run]\n", "my-settings/from-release.toml": "[run]\n"}
    root = installed(tmp_path / "NitroLearn", old)
    (root / "configs/presets/dropped.toml").write_text("[run]\nseed = 7\n", encoding="utf-8")
    (root / "my-settings/from-release.toml").write_text("mine\n", encoding="utf-8")
    new = release_files("1.1.0", {"docs/guide.md": "guide\n"})
    del new["python/nitro/removed_later.py"]
    folders = {}
    for name, files in (("old", old), ("new", new)):
        folders[name] = installed(tmp_path / name, files)
    said: list[str] = []
    backup = tmp_path / "backup"
    copied = update.copy_release(root, folders["new"], folders["old"], backup, said.append)
    assert sorted(copied.removed) == [
        "configs/presets/dropped.toml",
        "python/nitro/gone/old.py",
        "python/nitro/removed_later.py",
    ]
    assert not (root / "python/nitro/gone").exists(), "an emptied folder goes"
    assert (backup / "configs/presets/dropped.toml").read_text(encoding="utf-8") == "[run]\nseed = 7\n"
    assert "configs/presets/dropped.toml" in copied.replaced
    assert (root / "my-settings/from-release.toml").read_text(encoding="utf-8") == "mine\n"
    assert any((root / "docs").glob("[Gg]uide.md")), "a change of case only is not a removal"
    assert said[-1].endswith("removed 3 the new version no longer has.")
    nothing = update.copy_release(root, folders["new"], None, backup, said.append)
    assert nothing.removed == [] and said[-1].endswith("removed none.")


def test_without_the_old_release_every_differing_file_is_copied_first(tmp_path: Path) -> None:
    root = installed(tmp_path, release_files("1.0.0"))
    new = release_files("1.1.0", {"README.md": "NitroLearn 1.1\n"})
    github = GitHub(
        {
            update.LATEST: release_answer("1.1.0"),
            update.ARCHIVE.format(version="1.1.0"): archive("1.1.0", new),
        }
    )
    found = update.check(root, github)
    said: list[str] = []
    done = update.apply(root, found, github, said.append)
    assert sorted(done.copied.replaced) == ["Cargo.toml", "README.md", "python/nitro/trainer.py"]
    assert (root / ".tmp/update/replaced/1.0.0/README.md").read_text(encoding="utf-8") == "NitroLearn\n"
    assert any("could not be downloaded to compare" in line for line in said)


def crlf(text: str) -> bytes:
    return text.replace("\n", "\r\n").encode()


def test_only_real_edits_count_as_the_users_whatever_the_line_endings(tmp_path: Path) -> None:
    """A folder whose text files have CRLF (a Windows checkout, or NitroLearn-Setup 1.0.2's files) where the
    release's archives have LF: line endings alone are no change of the user's, binary files are compared
    byte for byte, and a real edit is still found and kept first."""
    picture, edited_picture = b"\x89PNG\r\n\x1a\n\0\0data\r\n", b"\x89PNG\r\n\x1a\n\0\0data\n"
    old_files = release_files("1.0.0", {"docs/gone.md": "old page\n", "configs/presets/edited.toml": "a\n"})
    new_files = release_files("1.1.0", {"configs/presets/edited.toml": "a\n"})
    del new_files["python/nitro/removed_later.py"]
    folders = {
        name: installed(tmp_path / name, files) for name, files in (("old", old_files), ("new", new_files))
    }
    for folder in folders.values():
        (folder / "docs").mkdir(exist_ok=True)
        (folder / "docs/plate.png").write_bytes(picture)
    root = tmp_path / "NitroLearn"
    for name, text in old_files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(crlf(text))
    (root / "docs/plate.png").write_bytes(edited_picture)  # a binary file: CR or not, it differs
    (root / "configs/presets/edited.toml").write_bytes(crlf("a\nmine\n"))
    (root / "Install NitroLearn.cmd").write_bytes(crlf("@echo off\n"))
    (folders["new"] / "Install NitroLearn.cmd").write_bytes(crlf("@echo off\n"))
    (folders["old"] / "Install NitroLearn.cmd").write_bytes(crlf("@echo off\n"))
    said: list[str] = []
    copied = update.copy_release(root, folders["new"], folders["old"], tmp_path / "backup", said.append)
    assert sorted(copied.replaced) == ["configs/presets/edited.toml", "docs/plate.png"]
    assert sorted(copied.changed) == [
        "Cargo.toml",
        "configs/presets/edited.toml",
        "docs/plate.png",
        "python/nitro/trainer.py",
    ], "only files whose content differs are written"
    assert (tmp_path / "backup/configs/presets/edited.toml").read_bytes() == crlf("a\nmine\n")
    assert (root / "README.md").read_bytes() == crlf("NitroLearn\n"), "the same text: left as it is"
    assert (root / "python/nitro/trainer.py").read_bytes() == b"VERSION = '1.1.0'\n"
    assert sorted(copied.removed) == ["docs/gone.md", "python/nitro/removed_later.py"]
    assert not (tmp_path / "backup/docs/gone.md").exists(), "dropped, and unchanged but for its endings"


def test_text_is_told_from_binary_and_compared_by_its_lines() -> None:
    assert update.is_text(b"a\r\nb\n") and update.is_text(b"") and not update.is_text(b"PK\x03\x04\0\0")
    assert update.same_content(b"a\r\nb\r\n", b"a\nb\n") and update.same_content(b"\0\r\n", b"\0\r\n")
    assert not update.same_content(b"\0\r\n", b"\0\n"), "binary: byte for byte"
    assert not update.same_content(b"a\r\nb\n", b"a\nc\n") and not update.same_content(b"a\n", b"a\n\n")
    assert not update.same_content(b"a\rb", b"a\nb"), "only CRLF counts as LF"


def test_a_long_list_of_the_users_files_is_counted_and_named_in_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path, release_files("1.1.0"))
    names = [f"python/nitro/part_{i:03}.py" for i in range(25)]
    monkeypatch.setattr(
        update,
        "update_files",
        lambda *args: update.Copied(replaced=names, backup="/n/.tmp/update/replaced/1.0.0"),
    )
    release = update.Release("1.1.0", "v1.1.0", "", "", "")
    said: list[str] = []
    update.apply(root, update.Check("1.0.0", release, "newer", False, ""), say=said.append)
    assert said[0] == (
        "25 files of NitroLearn's that you had changed (kept in /n/.tmp/update/replaced/1.0.0 before they "
        "were replaced):"
    )
    assert said[1:] == [f"  {name}" for name in names[: update.LISTED]] + ["  and 15 more"]


def test_release_notes_are_shown_as_plain_text() -> None:
    notes = (
        "## What's new in 1.0.3\n"
        "- **Updates list only real changes.** A file whose line endings alone differ is\n"
        "  no change of yours; see [the README](https://github.com/x/y#update) and `nitro update --check`.\n"
        "* An *italic* word, __bold__ too, and tick_skip stays as it is.\n"
        "\n"
        "Paragraph \\*one\\* with <https://example.com/page>, `a **mark** in code` and ![logo](logo.png).\n"
        "1. a numbered item\n"
    )
    assert update.first_lines(notes) == (
        "What's new in 1.0.3\n"
        "- Updates list only real changes. A file whose line endings alone differ is no change of yours; see "
        "the README and nitro update --check.\n"
        "- An italic word, bold too, and tick_skip stays as it is.\n"
        "Paragraph *one* with https://example.com/page, a **mark** in code and logo.\n"
        "1. a numbered item"
    )
    assert update.first_lines("# A\n- one\n- two\n- three", lines=2) == "A\n- one"
    assert update.first_lines("#\n\n- " + "x" * 800).endswith("…")


def _notes(folder: Path, version: str = "9.9.9") -> subprocess.CompletedProcess[str]:
    """Runs the release's notes step on `folder`'s README for Cargo.toml's `version`."""
    return subprocess.run(
        ["bash", "-e", "-c", _notes_step()],
        cwd=folder, capture_output=True, text=True, check=False, env={**os.environ, "VERSION": version},
    )  # fmt: skip


def _notes_step() -> str:
    """The release workflow's Release notes step, as the script it runs."""
    workflow = (PROJECT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    found = re.search(r"- name: Release notes .*?\n\s+run: \|\n(.*?)\n      - ", workflow, re.DOTALL)
    assert found is not None
    return "\n".join(line[10:] for line in found[1].splitlines())


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason="runs as on GitHub (Linux)"
)
def test_the_release_notes_are_the_readmes_whats_new_as_plain_text(tmp_path: Path) -> None:
    """The newest What's new section, plain (1.0.2's update notice shows the notes as they are written), then
    the Install section."""
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    unnumbered = "## What's new in the next version\n"  # between releases; refused below
    readme = readme.replace(unnumbered, "## What's new in 9.9.9\n")
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    newest = re.search(r"^## What.s new in (\S+)$", readme, re.MULTILINE)
    assert newest is not None and _notes(tmp_path, newest[1]).returncode == 0
    notes = (tmp_path / "notes.md").read_text(encoding="utf-8")
    news, install = notes.split("\n## Install\n")
    first = re.search(r"^## What.s new in [^\n]+\n.*?(?=^## )", readme, re.MULTILINE | re.DOTALL)
    assert first is not None and news.startswith(first[0].splitlines()[0])
    assert "**" not in news and "`" not in news and "](" not in news
    items = [line for line in news.splitlines() if line.startswith("- ")]
    assert items and all(not line.startswith(" ") for line in news.splitlines()), "each item on one line"
    assert len(items) == first[0].count("\n- "), "every item kept"
    assert install.startswith("Windows: download NitroLearn-Setup.exe")
    sample = (
        "## What's new in 9.9.9\n- **Bold** item with `code` and [a link](https://x.y)\n  wrapped on.\n"
        "- Second\n\n## Older\n- not this\n"
    )
    (tmp_path / "README.md").write_text(sample, encoding="utf-8")
    assert _notes(tmp_path).returncode == 0
    notes = (tmp_path / "notes.md").read_text(encoding="utf-8")
    assert notes.startswith(
        "## What's new in 9.9.9\n- Bold item with code and a link wrapped on.\n- Second\n\n\n## Install\n"
    )
    (tmp_path / "README.md").write_text(f"{unnumbered}- One\n\n{sample}", encoding="utf-8")
    refused = _notes(tmp_path)
    assert refused.returncode == 1 and "write this release's version number" in refused.stderr
    (tmp_path / "README.md").write_text(sample, encoding="utf-8")
    refused = _notes(tmp_path, "9.9.8")  # Cargo.toml was forgotten: nobody would be offered the update
    assert refused.returncode == 1 and "Cargo.toml's version (9.9.8) differ" in refused.stderr


def test_an_update_a_held_file_stops_changes_nothing_and_works_again_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that cannot be written (in use, antivirus) takes the whole update back: NitroLearn opens as
    before. The next update does all of it, and removes what the new version dropped."""
    root = installed(tmp_path / "Nitro Learn José 日本", release_files("1.0.0"))
    new = release_files("1.1.0", {"python/nitro/added.py": "NEW = True\n"})
    del new["python/nitro/removed_later.py"]
    github = GitHub(
        {
            update.LATEST: release_answer("1.1.0"),
            update.ARCHIVE.format(version="1.1.0"): archive("1.1.0", new),
            update.ARCHIVE.format(version="1.0.0"): archive("1.0.0", release_files("1.0.0")),
        }
    )
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    replace = os.replace

    def locked(source: Any, target: Any) -> None:
        if root / "python/nitro/trainer.py" in (Path(source), Path(target)):
            raise PermissionError(13, "The process cannot access the file", str(target))
        replace(source, target)

    monkeypatch.setattr(swap, "WAIT", 0.0)
    monkeypatch.setattr(os, "replace", locked)
    said: list[str] = []
    ran: list[list[str]] = []
    options: dict[str, Any] = {
        "yes": True,
        "installer": "now",
        "get": github,
        "say": said.append,
        "run_installer": lambda command, cwd: ran.append(command) or 0,
    }
    assert update.command(root, root / "runs", **options) == 1
    assert "trainer.py" in said[-1] and "again" in said[-1] and "Errno" not in said[-1], said[-1]
    assert said[-2].startswith("Details: [Errno 13]")
    assert "Nothing was changed" in said[-1]
    kept = {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and ".tmp" not in p.parts}
    assert {p: data for p, data in before.items() if ".tmp" not in p.parts} == kept, "all of it as it was"
    assert ran == []
    monkeypatch.setattr(os, "replace", replace)
    assert update.command(root, root / "runs", **options) == 0, said
    assert update.installed_version(root) == "1.1.0"
    assert (root / "python/nitro/trainer.py").read_text(encoding="utf-8") == "VERSION = '1.1.0'\n"
    assert not (root / "python/nitro/removed_later.py").exists()
    assert not (root / ".tmp/update/replaced").exists(), "the first attempt's copies are not the user's"


class PowerCut(BaseException):
    """The PC goes off: nothing after it runs, not even what tidies up."""


def _contents(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and ".tmp" not in p.relative_to(root).parts
    }


def test_a_pc_that_goes_off_in_the_middle_finishes_the_update_at_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever moment it is: a start with files of two versions would not open."""
    new = release_files("1.1.0", {"python/nitro/added.py": "NEW = True\n", "tools/deep/er.txt": "x"})
    del new["python/nitro/removed_later.py"]
    replace, moves = os.replace, 0

    def update_until(root: Path, last: int) -> None:
        done = 0

        def cut(source: Any, target: Any) -> None:
            nonlocal done
            if done == last:
                raise PowerCut
            done += 1
            replace(source, target)

        made = installed(root / ".tmp/update/new", new)
        old = installed(root / ".tmp/update/old", release_files("1.0.0"))
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", cut)
            with contextlib.suppress(PowerCut):
                update.copy_release(root, made, old, tmp_path / "backup", lambda text: None)
        nonlocal moves
        moves = done

    whole = installed(tmp_path / "whole", release_files("1.0.0"))
    (whole / "runs").mkdir()
    (whole / "runs" / "save").write_bytes(b"a bot")
    before = _contents(whole)
    update_until(whole, 10**6)
    after, points = _contents(whole), moves
    assert after["Cargo.toml"] != before["Cargo.toml"] and after["runs/save"] == b"a bot" and points > 5
    for last in range(points):
        root = tmp_path / f"cut {last}"
        for name, data in before.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        update_until(root, last)
        assert not swap.finish_cut_short(root), "its own process is still on it"
        monkeypatch.setattr(swap, "_alive", lambda pid: False)
        monkeypatch.setattr(os, "getpid", lambda: 1)
        found = swap.finish_cut_short(root)
        monkeypatch.undo()
        assert _contents(root) == (after if found else before), last
        assert found or last == 0, "only before its list was written there is nothing to finish"
        assert not swap.finish_cut_short(root) and not (root / ".tmp/update/swap.json").exists()


def test_a_file_that_cannot_even_be_put_back_leaves_the_rest_to_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path / "NitroLearn", release_files("1.0.0"))
    release = installed(root / ".tmp/update/new", release_files("1.1.0"))
    replace, held = os.replace, root / "python/nitro/trainer.py"

    def locked(source: Any, target: Any) -> None:
        if Path(target) == held:  # it could be moved away, but nothing can take its place
            raise PermissionError(13, "The process cannot access the file", str(target))
        replace(source, target)

    monkeypatch.setattr(swap, "WAIT", 0.0)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", locked)
        with pytest.raises(PermissionError):
            update.copy_release(root, release, None, tmp_path / "backup", lambda text: None)
    assert swap.cut_short(root) and update.installed_version(root) == "1.0.0"
    monkeypatch.setattr(os, "getpid", lambda: 1)
    monkeypatch.setattr(swap, "_alive", lambda pid: False)
    assert swap.finish_cut_short(root) and not swap.cut_short(root)
    assert update.installed_version(root) == "1.1.0" and "1.1.0" in held.read_text(encoding="utf-8")


def test_another_program_with_its_process_number_does_not_hold_it_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a restart of the PC the number can be any program's."""
    (tmp_path / ".tmp/update").mkdir(parents=True)
    todo = {"pid": os.getppid(), "at": time.time() - 60, "release": str(tmp_path / "new"), "files": []}
    (tmp_path / ".tmp/update/swap.json").write_text(json.dumps(todo | {"dropped": []}), encoding="utf-8")
    assert not swap.finish_cut_short(tmp_path), "the PC has been on since before it: that is the updater"
    monkeypatch.setattr(swap, "_up_since", lambda: time.time() - 30)
    assert swap.finish_cut_short(tmp_path)


LOSSES = {"empty": lambda data: b"", "zeros": lambda data: b"\0" * len(data)}


@pytest.mark.parametrize("loss", LOSSES)
def test_a_file_whose_contents_the_disk_lost_brings_the_old_version_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    """After a power cut a file can have its new name and nothing in it. Its sum tells, in the middle of
    the swap and at the first start after it, also when that start is itself cut short."""
    new = release_files("1.1.0", {"python/nitro/added.py": "NEW = True\n" * 20})
    del new["python/nitro/removed_later.py"]
    before = _contents(installed(tmp_path / "before", release_files("1.0.0")))
    replace = os.replace

    def updated(root: Path, last: int | None, victim: str) -> bool:
        """An update cut short after `last` moves (None: not at all), then the loss; whether there was one."""
        installed(root, release_files("1.0.0"))
        made = installed(root / ".tmp/update/new", new)
        old = installed(root / ".tmp/update/old", release_files("1.0.0"))
        done = 0

        def cut(source: Any, target: Any) -> None:
            nonlocal done
            if done == last:
                raise PowerCut
            done += 1
            replace(source, target)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", cut)
            with contextlib.suppress(PowerCut):
                update.copy_release(root, made, old, tmp_path / "backup", lambda text: None)
        if last is None:
            shutil.rmtree(made)  # as `update.update_files` leaves it
        file = root / victim
        if not file.is_file() or file.read_bytes() != new[victim].encode():
            return False
        file.write_bytes(LOSSES[loss](file.read_bytes()))
        return True

    def start(root: Path, last: int | None = None) -> None:
        """A start of NitroLearn after the PC's; cut short after `last` moves."""
        done = 0

        def cut(source: Any, target: Any) -> None:
            nonlocal done
            if done == last:
                raise PowerCut
            done += 1
            replace(source, target)

        with monkeypatch.context() as patch:
            patch.setattr(swap, "_alive", lambda pid: False)
            patch.setattr(os, "getpid", lambda: 1)
            patch.setattr(os, "replace", cut)
            with contextlib.suppress(PowerCut):
                swap.finish_cut_short(root)

    tried = 0
    for victim in ("python/nitro/added.py", "python/nitro/trainer.py", "Cargo.toml"):
        for last in (*range(3, 30), None):
            root = tmp_path / f"{victim.replace('/', '-')} {last}"
            if updated(root, last, victim):
                start(root)
                assert _contents(root) == before, (victim, last)
                assert not list((root / ".tmp/update").glob("swap*.json")), "nothing is left to do"
                tried += 1
            shutil.rmtree(root)
        for stop in range(8):  # the start that brings it back is cut short as well
            root = tmp_path / f"twice {victim.replace('/', '-')} {stop}"
            assert updated(root, None, victim)
            start(root, stop)
            start(root)
            assert _contents(root) == before, (victim, stop)
    assert tried > 10


def test_what_an_update_replaced_stays_until_the_first_start_and_an_edited_file_is_no_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = installed(tmp_path / "NitroLearn", release_files("1.0.0"))
    new = release_files("1.1.0")
    del new["python/nitro/removed_later.py"]
    made = installed(root / ".tmp/update/new", new)
    old = installed(root / ".tmp/update/old", release_files("1.0.0"))
    flushed: list[int] = []
    fsync, replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda number: (flushed.append(os.fstat(number).st_ino), fsync(number)))

    def swapped(source: Any, target: Any) -> None:
        if Path(source).is_relative_to(made):
            assert Path(source).stat().st_ino in flushed, "on the disk before it takes its place"
        replace(source, target)

    monkeypatch.setattr(os, "replace", swapped)
    update.copy_release(root, made, old, tmp_path / "backup", lambda text: None)
    monkeypatch.undo()
    undo = root / ".tmp/update/undo"
    assert (undo / "python/nitro/trainer.py").read_text(encoding="utf-8") == "VERSION = '1.0.0'\n"
    assert (undo / "python/nitro/removed_later.py").is_file() and not swap.cut_short(root)
    (root / "python/nitro/trainer.py").write_text("VERSION = 'my own'\n", encoding="utf-8")
    (root / "README.md").unlink(missing_ok=True)
    assert not swap.finish_cut_short(root) and not undo.exists(), "NitroLearn has started with the new files"
    assert (root / "python/nitro/trainer.py").read_text(encoding="utf-8") == "VERSION = 'my own'\n"
    assert update.installed_version(root) == "1.1.0"


def test_every_start_of_nitrolearn_finishes_it_first(tmp_path: Path) -> None:
    """`nitro/__init__.py` does it before it imports anything else: here with a file of two versions."""
    root = tmp_path / "Nitro Learn ü"
    code = root / "python" / "nitro"
    code.mkdir(parents=True)
    shutil.copy2(PROJECT / "python/nitro/swap.py", code)
    text = (PROJECT / "python/nitro/__init__.py").read_text(encoding="utf-8").replace("nitrolearn", "pytest")
    (code / "__init__.py").write_text(text, encoding="utf-8")
    (code / "folder_env.py").write_text("raise ImportError('half an update')\n", encoding="utf-8")
    release = root / ".tmp/update/new"
    (release / "python/nitro").mkdir(parents=True)
    (release / "python/nitro/folder_env.py").write_text("def native_safe(env): ...\n", encoding="utf-8")
    todo = {"pid": 2**22 + 7, "at": 5.0, "release": str(release), "dropped": []}
    todo["files"] = ["python/nitro/folder_env.py"]
    (root / ".tmp/update/swap.json").write_text(json.dumps(todo), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(root / "python")}
    done = subprocess.run([sys.executable, "-c", "import nitro"], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert not (root / ".tmp/update/swap.json").exists()


def test_an_update_cut_short_before_its_last_step_is_offered_again_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files are the new version's, what was installed with them the old one's, and nobody noted it."""
    import nitro
    from nitro.dashboard import updating
    from nitro.dashboard.api import Api

    root = installed(tmp_path / "NitroLearn", release_files("99.1.0"))
    api = Api(root, root / "runs")
    state = api.update_state()
    assert state["unfinished"] and state["result"]["new"] == "99.1.0"
    assert state["result"]["old"] == nitro.__version__
    repaired: list[str] = []
    monkeypatch.setattr(api, "repair", lambda part="": repaired.append(part) or {"closing": True})
    monkeypatch.setattr(api, "_window", object())
    monkeypatch.setattr(update, "WINDOWS", False)
    monkeypatch.setattr(update, "reopen_command", lambda argv: ["nitro"])
    assert api.update_restart() == {"closing": True} and repaired == [""], "the installer runs here too"
    installed(root, release_files(nitro.__version__))
    monkeypatch.setattr(updating, "core_stale", lambda project: False)
    assert api.update_state()["state"] == "none"


def test_a_strange_or_missing_download_changes_nothing(tmp_path: Path) -> None:
    root = installed(tmp_path / "NitroLearn", release_files("1.0.0"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as zipped:
        zipped.writestr("NitroLearn-1.1.0/README.md", "x")
        zipped.writestr("NitroLearn-1.1.0/../../outside.txt", "x")
    whole = io.BytesIO()
    with zipfile.ZipFile(whole, "w") as zipped:
        zipped.writestr("NitroLearn-1.1.0/README.md", "the readme's text")
    damaged = whole.getvalue().replace(b"the readme's", b"the reaXme's")
    for answer, said in (
        (bad.getvalue(), "did not arrive whole. Nothing was changed"),
        (damaged, "did not arrive whole"),
        (b"not a zip", "did not arrive whole"),
        (urllib.error.URLError("no route"), "could not be downloaded"),
        (http.client.IncompleteRead(b"part", 100), "could not be downloaded"),
    ):
        github = GitHub(
            {update.LATEST: release_answer("1.1.0"), update.ARCHIVE.format(version="1.1.0"): answer}
        )
        with pytest.raises(update.UpdateError, match=said):
            update.apply(root, update.check(root, github), github, lambda _: None)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and ".tmp" not in p.parts} == before
    assert not (tmp_path / "outside.txt").exists()
    cut_off = GitHub({update.LATEST: http.client.IncompleteRead(b"{", 100)})
    with pytest.raises(update.UpdateError, match="no answer from the internet"):
        update.check(root, cut_off)


def test_the_kept_paths_come_from_gitignore_and_the_fixed_minimum(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("# mine\n/private/\n*.secret\n!keep.secret\n", encoding="utf-8")
    kept = update.Kept.read(tmp_path / ".gitignore", tmp_path / "missing")
    for path in (
        "private/a.txt",
        "deep/x.secret",
        "runs/b/run.json",
        "RUNS/b/run.json",
        "a/b.replay",
        "x.rlpr.zst",
        ".tools/shortcuts.json",
        ".git/config",
        "packs/p.zip",
    ):
        assert kept.covers(path), path
    for path in ("python/nitro/runs.py", "docs/private/a.md", "configs/presets/a.toml", "README.md"):
        assert not kept.covers(path), path
    real = update.Kept.read(PROJECT / ".gitignore")
    assert real.covers("python/nitro/_core.cp311-win_amd64.pyd") and real.covers("crates/x/target/a")
    tracked = subprocess.run(["git", "ls-files"], cwd=PROJECT, capture_output=True, text=True, check=False)
    if tracked.returncode == 0 and tracked.stdout:
        assert not [p for p in tracked.stdout.splitlines() if real.covers(p)], (
            "every file NitroLearn ships is written"
        )


# ---------- a git checkout ----------
GIT = [
    "git",
    "-c",
    "user.name=NitroLearn test",
    "-c",
    "user.email=test@example.invalid",
    "-c",
    "init.defaultBranch=main",
]


def git(folder: Path, *args: str) -> str:
    done = subprocess.run([*GIT, *args], cwd=folder, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def commit(folder: Path, version: str, message: str) -> None:
    installed(folder, release_files(version))
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", message)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_a_git_checkout_moves_to_the_release_only_when_its_code_is_unchanged(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")
    commit(origin, "1.0.0", "Release 1.0.0")
    git(origin, "tag", "v1.0.0")
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    commit(origin, "1.1.0", "Release 1.1.0")
    git(origin, "tag", "v1.1.0")
    (work / "notes-of-mine.txt").write_text("mine", encoding="utf-8")
    github = GitHub({update.LATEST: release_answer("1.1.0")})

    (work / "README.md").write_text("my change\n", encoding="utf-8")
    found = update.check(work, github)
    assert found.git and found.state == "newer"
    assert "with changes of its own" in found.blocked and "Nothing was changed" in found.blocked
    with pytest.raises(update.UpdateError, match="developer's copy") as blocked:
        update.apply(work, found, github, lambda _: None)
    assert "README.md" in blocked.value.details
    assert (work / "README.md").read_text(encoding="utf-8") == "my change\n", "never overwritten"
    assert update.installed_version(work) == "1.0.0" and git(work, "stash", "list") == "", "nothing stashed"

    git(work, "checkout", "--", "README.md")
    found = update.check(work, github)
    assert found.blocked == ""
    done = update.apply(work, found, github, lambda _: None)
    assert (done.old, done.new, done.how) == ("1.0.0", "1.1.0", "git")
    assert (
        git(work, "describe", "--tags") == "v1.1.0" and git(work, "symbolic-ref", "--short", "HEAD") == "main"
    )
    assert (work / "notes-of-mine.txt").read_text(encoding="utf-8") == "mine"
    assert github.asked == [update.LATEST, update.LATEST], "git fetched the code: no archive downloaded"

    # A branch with commits of its own is never merged for the user.
    commit(origin, "1.2.0", "Release 1.2.0")
    git(origin, "tag", "v1.2.0")
    (work / "mine.py").write_text("x = 1\n", encoding="utf-8")
    git(work, "add", "mine.py")
    git(work, "commit", "-q", "-m", "Mine")
    github = GitHub({update.LATEST: release_answer("1.2.0")})
    with pytest.raises(update.UpdateError, match="developer's copy") as own:
        update.apply(work, update.check(work, github), github, lambda _: None)
    assert "commits the release does not have" in own.value.details
    assert update.installed_version(work) == "1.1.0"

    # No branch checked out (a tag): the newer tag is checked out.
    git(work, "checkout", "-q", "v1.1.0")
    update.apply(work, update.check(work, github), github, lambda _: None)
    assert update.installed_version(work) == "1.2.0"


# ---------- what may not run beside it, and the installer ----------
def test_an_update_is_refused_while_a_bot_trains(tmp_path: Path) -> None:
    root = installed(tmp_path / "NitroLearn", release_files("1.0.0"))
    runs = root / "runs"
    folder = make_bot(runs, "racer")
    (folder.root / bots.RUNNING).write_text(json.dumps({"pid": os.getpid(), "started": time.time()}))
    github = GitHub({update.LATEST: release_answer("1.1.0")})
    said: list[str] = []
    result = tmp_path / "result.json"
    assert (
        update.command(root, runs, yes=True, installer="now", result=result, get=github, say=said.append) == 1
    )
    assert said[-1] == "Stop training first: racer is training."
    assert github.asked == [update.LATEST], "nothing downloaded"
    assert json.loads(result.read_text(encoding="utf-8")) == {
        "error": "Stop training first: racer is training."
    }
    (folder.root / bots.RUNNING).unlink()
    assert update.busy(runs) == ""


def test_nothing_changes_without_a_yes_or_a_newer_release(tmp_path: Path) -> None:
    root = installed(tmp_path, release_files("1.0.0"))
    github = GitHub({update.LATEST: release_answer("1.1.0")})
    said: list[str] = []
    assert update.command(root, root / "runs", get=github, ask=lambda _: "n", say=said.append) == 0
    assert said[-1] == "Nothing was changed." and update.installed_version(root) == "1.0.0"
    assert update.command(root, root / "runs", check_only=True, get=github, say=said.append) == 0
    assert said[-2:] == [
        "You have 1.0.0. NitroLearn 1.1.0 is out (1 December 2026).",
        "Faster replays\n- Twice as fast\n- Fewer files",
    ]
    same = GitHub({update.LATEST: release_answer("1.0.0")})
    assert update.command(root, root / "runs", yes=True, get=same, say=said.append) == 0
    assert said[-1] == "You have 1.0.0, the newest version." and same.asked == [update.LATEST]
    failing = GitHub({update.LATEST: http_error(404)})
    assert update.command(root, root / "runs", check_only=True, get=failing, say=said.append) == 1
    assert said[-1].startswith("Could not check for updates: no release was found")


def test_the_installer_runs_as_the_install_scripts_run_it(tmp_path: Path) -> None:
    assert update.installer_command(tmp_path, windows=False) == [
        "bash",
        str(tmp_path / "install.sh"),
        "--no-launch",
    ]
    windows = update.installer_command(tmp_path, windows=True)
    assert windows == [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(tmp_path / "install.ps1"),
        "-NoLaunch",
    ]
    (tmp_path / ".tools/cargo/bin").mkdir(parents=True)
    (tmp_path / ".tools/cargo/bin/cargo").write_text("")
    assert update.installer_command(tmp_path, windows=False)[-2] == "--rust", "Rust in the folder stays"
    assert update.installer_command(tmp_path, windows=False, dev=True)[-2] == "--dev"
    assert update.installer_command(tmp_path, windows=True, dev=True)[-2] == "-Dev"
    install_ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    assert "[switch]$Rust" in install_ps1 and "[switch]$Dev" in install_ps1
    assert "[switch]$NoLaunch" in install_ps1 and "[AllowEmptyString()][string]$Parts" in install_ps1
    assert "--rust" in (PROJECT / "install.sh").read_text(encoding="utf-8")

    folder = Path("C:/Nitro's folder")
    command = update.finisher_command(
        4321, windows, ["C:/py/pythonw.exe", "-m", "nitro", "dashboard"], folder
    )
    script = command[-1]
    assert command[:5] == ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]
    assert script.index("Wait-Process -Id 4321") < script.index("install.ps1") < script.index("Start-Process")
    assert f"-WorkingDirectory '{str(folder).replace(chr(39), chr(39) * 2)}'" in script
    assert "'-m', 'nitro', 'dashboard'" in script and "Read-Host" in script
    assert "Repair NitroLearn" in script and "Your bots are safe" in script and "cleanly" not in script
    assert "$code -eq 2" in script, "installed, but the final check found something: said as that"
    assert "install.ps1" not in update.finisher_command(1, None, None, folder)[-1]
    # PowerShell also ends a '...' string at a typographic quote (U+2018 to U+201B): each is doubled too.
    curly = update.finisher_command(1, None, ["python", "-m"], Path("C:/Sam\u2019s \u2018bots\u201b"))[-1]
    doubled = str(Path("C:/Sam\u2019\u2019s \u2018\u2018bots\u201b\u201b"))  # C:\\... on Windows
    assert f"'{doubled}'" in curly

    assert update.reopen_command(["dashboard", "--runs", "runs"], "/v/bin/python") == [
        str(Path("/v/bin/python")),
        "-m",
        "nitro",
        "dashboard",
        "--runs",
        "runs",
    ]
    assert update.reopen_command(["-q", "tests"]) is None, "not a dashboard: nothing to start again"
    assert update.relaunch_command(99, ["a", "b"])[1:] == [
        "-m",
        "nitro.update",
        "--wait-pid",
        "99",
        "--",
        "a",
        "b",
    ]


def test_an_update_installs_the_parts_chosen_before_without_asking(tmp_path: Path) -> None:
    """With the installer's record of the parts, the update passes them, so the installer's menu never waits
    for Enter; RLBot's installer is not opened again (an installed RLBot v5 stays anyway)."""
    steps = update._install_steps(PROJECT)
    assert update.PARTS == steps.PARTS and update.CHOICES == steps.CHOICES_RECORD
    record = tmp_path / update.CHOICES
    record.parent.mkdir(parents=True)
    chosen = dict.fromkeys(update.PARTS, False) | {"gpu": True, "rlbot": True, "start_menu": True}
    record.write_text(json.dumps(chosen), encoding="utf-8")
    assert update.installer_command(tmp_path, windows=True)[-3:] == ["-Parts", "gpu,start_menu", "-NoLaunch"]
    linux = update.installer_command(tmp_path, windows=False)
    assert linux[-2:] == ["--parts=gpu,start_menu", "--no-launch"]
    parsed = steps.parse(["--uv", "uv", linux[-2], linux[-1]])
    assert steps.switched(parsed) == chosen | {"rlbot": False}
    assert update.installer_command(tmp_path, windows=True, dev=True)[-2] == "gpu,start_menu,dev"
    record.write_text(json.dumps(dict.fromkeys(update.PARTS, False)), encoding="utf-8")
    assert update.installer_command(tmp_path, windows=True)[-2] == "none"
    record.write_text("not json", encoding="utf-8")
    assert "-Parts" not in update.installer_command(tmp_path, windows=True)


def test_the_updates_installer_run_is_added_to_install_log(tmp_path: Path) -> None:
    """Run as an update runs it (-Parts, -NoLaunch, no -Progress), install.ps1 runs itself again piped and
    adds every line to the end of install-log.txt (UTF-8) while showing its steps; the setup wizard
    (-Progress) writes that log itself. Windows PowerShell only: checked here as text."""
    record = tmp_path / update.CHOICES
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"gpu": True}), encoding="utf-8")
    command = update.installer_command(tmp_path, windows=True)
    assert "-Parts" in command and "-NoLaunch" in command and "-Progress" not in command
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    condition = "$Logged = $NoLaunch -and -not $Progress -and $PSBoundParameters.ContainsKey('Parts')"
    assert condition in ps1
    logged = ps1[ps1.index(condition) : ps1.index("exit $code")]
    assert ps1.index("exit $code") < ps1.index("Set-Location -LiteralPath $PSScriptRoot"), (
        "before anything is done"
    )
    assert "-not $env:NITRO_INSTALL_LOGGED" in logged and "$env:NITRO_INSTALL_LOGGED = '1'" in logged
    assert "Join-Path $PSScriptRoot 'install-log.txt'" in logged
    assert "New-Object System.Text.UTF8Encoding $false" in logged
    assert "[IO.File]::AppendAllText($log" in logged
    assert "| Tee-Object" not in ps1 and " *> " not in ps1, "both write UTF-16 in Windows PowerShell 5.1"
    assert "-File $PSCommandPath @again 2>&1 | ForEach-Object" in logged and "Write-Host $line" in logged
    assert "$code = $LASTEXITCODE" in logged, "the installer's exit code is the run's"
    assert "@('-Parts', 'none')" in logged, "no parts survives the run again"
    assert "$env:PYTHONUNBUFFERED = '1'" in logged and "$env:PYTHONIOENCODING = 'utf-8'" in logged
    # Piped, a question would not show: the long-path warning does not wait.
    assert "-not [Console]::IsOutputRedirected) {" in ps1
    iss = (PROJECT / "installer" / "NitroLearn.iss").read_text(encoding="utf-8")
    assert "LogFile := ExpandConstant('{app}\\install-log.txt');" in iss and "-NoLaunch -Progress" in iss


def test_the_relauncher_waits_for_the_process_then_starts_the_command(tmp_path: Path) -> None:
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    marker = tmp_path / "started.txt"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('yes')"
    began = time.monotonic()
    waiter = subprocess.run(
        [*update.relaunch_command(sleeper.pid, [sys.executable, "-c", code])],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT / "python")},
        timeout=60,
        check=False,
    )
    sleeper.wait()
    assert waiter.returncode == 0 and time.monotonic() - began >= 1.0, "it waited"
    for _ in range(100):
        if marker.is_file():
            break
        time.sleep(0.05)
    assert marker.read_text() == "yes"


def test_the_installer_keeps_the_copies_an_update_made(tmp_path: Path) -> None:
    steps = update._install_steps(PROJECT)
    temporary = tmp_path / ".tmp"
    for name in (
        "release/core.whl",
        "update/new/README.md",
        "update/replaced/1.0.0/configs/a.toml",
        "loose.txt",
    ):
        (temporary / name).parent.mkdir(parents=True, exist_ok=True)
        (temporary / name).write_text("x", encoding="utf-8")
    steps.clear_temporary(temporary)
    left = sorted(p.relative_to(temporary).as_posix() for p in temporary.rglob("*") if p.is_file())
    assert left == ["update/replaced/1.0.0/configs/a.toml"]
    steps.clear_temporary(tmp_path / "missing")
    assert (tmp_path / "missing").is_dir()


# ---------- the command ----------
def test_nitro_update_has_plain_help_and_runs_without_the_core_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    helped = build_parser()._subparsers._group_actions[0].choices["update"].format_help()  # type: ignore[union-attr]
    assert (
        "--check" in helped and "--yes" in helped and "--installer" not in helped and "--result" not in helped
    )
    assert "only say whether a newer version is out" in helped
    asked: list[dict[str, Any]] = []

    def command(root: Path, runs: Path, **options: Any) -> int:
        asked.append({"root": root, "runs": runs, **options})
        return 0

    monkeypatch.setattr(update, "command", command)
    monkeypatch.setattr("nitro.build_info.check_core", lambda: pytest.fail("an update works on an old core"))
    assert main(["update", "--check", "--runs", str(tmp_path / "runs")]) == 0
    assert main(["update", "--yes", "--installer", "later", "--result", str(tmp_path / "r.json")]) == 0
    assert asked[0]["root"] == PROJECT and asked[0]["runs"] == tmp_path / "runs" and asked[0]["check_only"]
    assert asked[1]["yes"] and asked[1]["installer"] == "later" and asked[1]["result"] == tmp_path / "r.json"


class FakeRegistry:
    """winreg's few calls show_version_in_apps_list makes, over the entries of Windows' Apps list."""

    HKEY_CURRENT_USER = "HKCU"
    KEY_QUERY_VALUE = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self, entries: dict[str, dict[str, str]]) -> None:
        self.entries = entries

    @contextlib.contextmanager
    def OpenKey(self, hive: str, key: str, reserved: int = 0, access: int = 1) -> Iterator[Any]:
        assert hive == self.HKEY_CURRENT_USER
        if key == update.APPS_LIST and self.entries:
            yield self.entries
            return
        folder, _, name = key.rpartition("\\")
        if folder != update.APPS_LIST or name not in self.entries:
            raise FileNotFoundError(key)
        yield self.entries[name]

    def QueryInfoKey(self, key: dict[str, Any]) -> tuple[int, int, int]:
        return len(key), 0, 0

    def EnumKey(self, key: dict[str, Any], index: int) -> str:
        return list(key)[index]

    def QueryValueEx(self, key: dict[str, str], name: str) -> tuple[str, int]:
        if name not in key:
            raise FileNotFoundError(name)
        return key[name], self.REG_SZ

    def SetValueEx(self, key: dict[str, str], name: str, reserved: int, kind: int, value: str) -> None:
        key[name] = value


def test_the_apps_list_shows_the_updated_version(tmp_path: Path) -> None:
    """After an update of a folder NitroLearn-Setup installed, Windows' Apps list shows the new version
    in this folder's own entry; another folder's, other programs' and none (the zip) are left alone."""
    iss = (PROJECT / "installer" / "NitroLearn.iss").read_text(encoding="utf-8")
    app_id = re.search(r'^#define AppIdentity "(\{[0-9A-F-]+\})"$', iss, re.MULTILINE)
    assert app_id is not None and app_id[1] == update.APPS_LIST_ENTRY
    first, second = f"{app_id[1]}_is1", f"{app_id[1]}-0123456789ab_is1"

    def entry(folder: Path) -> dict[str, str]:
        return {"InstallLocation": str(folder) + os.sep, "DisplayVersion": "1.0.0"}

    for mine, theirs in ((first, second), (second, first)):
        listed = {"Other": entry(tmp_path), theirs: entry(tmp_path / "elsewhere"), mine: entry(tmp_path)}
        assert update.show_version_in_apps_list(tmp_path, "1.1.0", FakeRegistry(listed))
        shown = {name: one["DisplayVersion"] for name, one in listed.items()}
        assert shown == {"Other": "1.0.0", theirs: "1.0.0", mine: "1.1.0"}
    damaged = {first: {}, second: entry(tmp_path)}
    assert update.show_version_in_apps_list(tmp_path, "1.1.0", FakeRegistry(damaged))
    assert not update.show_version_in_apps_list(
        tmp_path, "1.1.0", FakeRegistry({first: entry(tmp_path / "x")})
    )
    assert not update.show_version_in_apps_list(tmp_path, "1.1.0", FakeRegistry({}))
