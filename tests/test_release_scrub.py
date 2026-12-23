"""tools/release_scrub.py: what must not ship is found, in every file or in the lines added since a commit."""

from __future__ import annotations

import importlib.util
import io
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "tools" / "release_scrub.py"
_spec = importlib.util.spec_from_file_location("release_scrub", HERE)
assert _spec is not None and _spec.loader is not None
scrub = importlib.util.module_from_spec(_spec)
sys.modules["release_scrub"] = scrub
_spec.loader.exec_module(scrub)


def _repo(tmp: Path, files: dict[str, str]) -> Path:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    for name, text in files.items():
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_text(text, encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "files")
    return tmp


def test_words_are_matched_by_hash_only() -> None:
    assert scrub.hashed("Opti") in scrub.NEW
    assert scrub.private_words("ported from Opti's rewards", scrub.NEW) == ["Opti"]
    assert scrub.private_words("an optimizer, optional, adopting", scrub.NEW) == []


def test_every_file_is_checked_for_decision_numbers_and_markers(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "a.py": "# see D123 for why\nx = 1\n",
            "b.md": "Private: keep this out\nDevices D3 and D1234 are fine\n",
            "c.bin": "\0D123",
        },
    )
    found = scrub.check(root, None)
    assert found == ["a.py:1: a decision number (D123)", "b.md:1: a private marker (Private:)"]


def test_card_models_are_found_outside_the_tests_and_the_website(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "README.md": "197,000 steps a second on an\nRTX 3070, or on\na 3070 Ti\n",
            "guide.md": "An RTX 50-series card needs CUDA 12.8; our test machine did 3070 steps\n",
            "tests/test_install.py": 'card = "NVIDIA GeForce RTX 3070"\n',
            "site/index.html": "How the speed was measured: one PC with an RTX 3070\n",
        },
    )
    assert scrub.check(root, None) == [
        "README.md:2: a graphics card's model (RTX 3070)",
        "README.md:3: a graphics card's model (3070 Ti)",
    ]


def test_credited_sources_are_checked_only_in_new_lines(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"CREDITS.md": "Based on Opti's reward.\n"})
    assert scrub.check(root, "HEAD") == []
    assert scrub.check(root, None) == [
        "CREDITS.md:1: new work from a source that must not be added to (Opti)"
    ]
    (root / "new.rs").write_text("// fine\n// adapted from opti\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    assert scrub.check(root, "HEAD") == ["new.rs:2: new work from a source that must not be added to (opti)"]


def _bot_zip(path: Path, texts: dict[str, str], saved: object = None) -> None:
    """A packed bot: text files, and a save (as torch.save lays one out) holding `saved`."""
    save = io.BytesIO()
    with zipfile.ZipFile(save, "w") as inner:
        inner.writestr("archive/data.pkl", pickle.dumps(saved, protocol=2))
        inner.writestr("archive/data/0", b"D123 badname \0\1")  # weights: numbers that happen to look so
        inner.writestr("archive/version", "3\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zipped:
        for name, text in texts.items():
            zipped.writestr(name, text)
        zipped.writestr("run/checkpoints/1/state.pt", save.getvalue())


def test_the_bots_that_ship_are_read_inside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scrub, "NEVER", scrub.NEVER | {scrub.hashed("badname")})
    root = _repo(tmp_path, {"a.txt": "clean\n"})
    name = "configs/ready-bots/ready-bot.zip"

    def found(texts: dict[str, str], saved: object = None, at: str = name) -> list[str]:
        _bot_zip(root / at, texts, saved)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        return list(scrub.check(root, "HEAD"))

    assert found({"run/run.json": '{"run": "bot"}'}, {"settings": {"env.tick_skip": 4}}) == []
    assert found({"run/run.json": '{\n"run": "BadName-1B"}'}) == [
        f"{name}, run/run.json:2: a name that must not ship (BadName)"
    ]
    assert len(found({"run/badname.txt": "", "run/notes.txt": "see D123, and opti"})) == 3
    assert found({"run/notes.txt": "trained on an RTX 3070"}) == [
        f"{name}, run/notes.txt:1: a graphics card's model (RTX 3070)"
    ]
    for saved in ({"started_from": "badname at 5 agent steps"}, {"badname": 1}, [("x", {"D123": 0})]):
        got = found({}, saved)
        assert len(got) == 1 and "state.pt" in got[0], "the texts in a save, keys too"
    (root / name).write_bytes(b"not a zip")
    assert "cannot be checked" in scrub.check(root, "HEAD")[0], "never passed over in silence"


def test_only_the_ready_trained_bots_own_name_passes(tmp_path: Path) -> None:
    whole = "Lyncoya Mini"
    word = whole.split()[0]
    fine = [f'TITLE = "{whole}"', f"Add {whole}, then press Start.", f"**{whole}** plays 1v1"]
    refused = [
        word,
        f"{word}-V1",
        f"{word} V2",
        f"{whole} V2",
        f"{whole} 2",
        f"{whole.replace(' ', '-')}",
        f"runs/{whole}/settings.toml",
        f"D:\\runs\\{whole}",
        f"{whole.lower()}",
        f"{whole} was taught by {word}",
    ]
    root = _repo(tmp_path, {"fine.md": "\n".join(fine), "refused.md": "\n".join(refused)})
    found = scrub.check(root, None)
    assert [line.split(": ")[0] for line in found] == [f"refused.md:{n}" for n in range(1, len(refused) + 1)]


def test_inside_a_bot_that_ships_even_the_public_name_is_refused(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"a.txt": "clean\n"})
    name = "configs/ready-bots/ready-bot.zip"
    _bot_zip(root / name, {"run/notes.txt": "Lyncoya Mini"}, None)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    assert len(scrub.check(root, "HEAD")) == 1, "the pack holds no name: the page gives the bot its own"


def test_the_command_says_what_it_found(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"a.txt": "clean\n"})
    done = subprocess.run([sys.executable, str(HERE), "--root", str(root)], capture_output=True, text=True)
    assert done.returncode == 0 and "Nothing found" in done.stdout
    done = subprocess.run(
        [sys.executable, str(HERE), "--root", str(root), "--base", "no-such-commit"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2 and "Cannot read" in done.stderr


def test_the_scrub_tool_and_this_test_name_nothing_that_must_not_ship() -> None:
    """The check skips these two files, so they are held to it here: no name that must not ship, and no
    decision number in the tool (this test's own made-up ones are its examples)."""
    for path in (HERE, Path(__file__)):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            left = scrub.PUBLIC_NAME.sub(" ", line)
            assert scrub.private_words(left, scrub.NEVER) == [], f"{path.name}:{number}"
            if path == HERE and "re.compile" not in line:
                assert not scrub.PATTERNS[0][1].search(line), f"{path.name}:{number}"
