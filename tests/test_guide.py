"""The handbook (docs/guide) and the Help page's Python side: every link and anchor in the README and the docs
leads somewhere, every command the docs name answers --help, the dashboard lists every page and opens no
file outside the docs, and the report for Discord holds no user name or folder."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from nitro.cli import build_parser
from nitro.dashboard import helping
from nitro.dashboard.api import Api
from nitro.dashboard.jobs import CONSOLE
from test_dashboard import ROOT, make_bot

GUIDE = ROOT / "docs" / "guide"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted(GUIDE.glob("*.md"))]
LINK = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces as hyphens."""
    words = re.sub(r"[`*]", "", heading).strip().lower()
    return re.sub(r"[^a-z0-9 _-]", "", words).replace(" ", "-")


def anchors(file: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", file.read_text(encoding="utf-8"), flags=re.DOTALL)
    return {slug(m[1]) for m in re.finditer(r"^#{1,6} (.+)$", text, re.MULTILINE)}


def links(file: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", file.read_text(encoding="utf-8"), flags=re.DOTALL)
    return [m[1] for m in LINK.finditer(re.sub(r"`[^`\n]+`", "", text))]


@pytest.mark.parametrize("file", DOCS, ids=lambda f: str(f.relative_to(ROOT)))
def test_every_link_and_anchor_leads_somewhere(file: Path) -> None:
    for link in links(file):
        if link.startswith(("https://", "mailto:")):
            continue
        assert not link.startswith("http://"), f"{file.name}: {link} (only https)"
        path, _, anchor = link.partition("#")
        target = (file.parent / path).resolve() if path else file
        assert target.exists(), f"{file.name}: {link} leads nowhere"
        assert ROOT in target.parents or target == ROOT, f"{file.name}: {link} leaves NitroLearn's folder"
        if anchor:
            assert target.suffix == ".md" and anchor in anchors(target), f"{file.name}: no heading for {link}"


def test_the_index_lists_every_page_and_the_dashboard_lists_them_in_its_order(tmp_path: Path) -> None:
    pages = {f.name for f in GUIDE.glob("*.md")} - {"README.md"}
    listed = [link for link in links(GUIDE / "README.md") if not link.startswith("https://")]
    assert pages == set(listed), "every page is in the index, and only pages"
    api = Api(ROOT, tmp_path / "runs")
    shown = api.guide_pages()["pages"]
    assert [p["page"] for p in shown] == list(dict.fromkeys(listed))
    assert all(p["title"] and not p["title"].endswith(".md") for p in shown), "each by its own title"


def test_the_readme_is_short_and_keeps_what_the_installer_and_the_release_read() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) < 200, "the details live in the handbook"
    for heading in (
        "## Fair play",
        "## Psyonix and Epic Games",
        "## License",
        "## What's new in ",
        "## Install",
    ):
        assert re.search(rf"^{re.escape(heading)}", readme, re.MULTILINE), heading
    assert "docs/guide/README.md" in readme


def _named_commands() -> set[str]:
    commands = set()
    for file in DOCS:
        text = file.read_text(encoding="utf-8")
        for m in re.finditer(r"(?:\.\\nitro|\./nitro\.sh|(?<![\w/.-])nitro) ([a-z][a-z-]+)", text):
            commands.add(m[1])
    return commands


def test_every_command_the_docs_name_is_one_and_answers_help() -> None:
    known = set(build_parser()._subparsers._group_actions[0].choices)  # type: ignore[union-attr]
    named = _named_commands()
    assert {"train", "resume", "doctor", "export", "skills"} <= named, "the reading found the commands"
    unknown = named - known
    assert not unknown, f"the docs name commands that do not exist: {sorted(unknown)}"
    for command in sorted(named & known):
        done = subprocess.run(
            [sys.executable, "-m", "nitro", command, "--help"], capture_output=True, text=True, cwd=ROOT
        )
        assert done.returncode == 0 and "usage: nitro" in done.stdout, (command, done.stderr[-400:])


def _all_commands(parser: argparse.ArgumentParser, name: str = "") -> dict[str, argparse.ArgumentParser]:
    inner = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not inner:
        return {name: parser}
    found = {}
    for word, sub in inner[0].choices.items():
        found |= _all_commands(sub, f"{name} {word}".strip())
    return found


def test_the_commands_page_has_every_command_and_every_option_worth_typing() -> None:
    """Commands stay for people who look for them, all on one page: a new one is added there."""
    page = (GUIDE / "commands.md").read_text(encoding="utf-8")
    # Said once for all commands, for programs, old scripts or developers.
    everywhere = {"--runs", "--help", "--meshes", "--no-meshes", "--debug"}
    twins = {"--fit-timing": "--no-fit-timing", "--convert": "--no-convert"}
    for name, parser in _all_commands(build_parser()).items():
        assert f"nitro {name}" in page, f"the page misses {name}"
        for action in parser._actions:
            if not action.option_strings or action.help == argparse.SUPPRESS:
                continue
            option = twins.get(action.option_strings[0], action.option_strings[0])
            assert option in everywhere or option in page, f"the page misses {name} {option}"
    ps1 = (ROOT / "install.ps1").read_text(encoding="utf-8")
    for switch in re.findall(r"^\.PARAMETER (\w+)$", ps1, re.MULTILINE):
        assert switch == "Progress" or f"`-{switch}" in page, f"the page misses the installer's -{switch}"


def test_the_window_comes_first_and_commands_are_only_on_their_page() -> None:
    """The other pages describe the window's way. A settings file's block is only in a section named for the
    people who edit one."""
    typed = re.compile(
        r"\.\\\\?nitro |nitro\.sh|`nitro |bash |powershell|sudo |python -|wandb login|(?<![\w-])--[a-z]{2}",
        re.I,
    )
    for file in sorted(GUIDE.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        if file.name != "commands.md":
            found = [line for line in text.splitlines() if typed.search(line)]
            assert not found, f"{file.name}: {found}"
            before = text.split("## For people who edit the settings file")[0]
            assert "```toml" not in before, f"{file.name}: a settings block before its own section"
    readme = (ROOT / "README.md").read_text(encoding="utf-8").split("## For developers")[0]
    assert not [line for line in readme.splitlines() if typed.search(line)]


def test_the_docs_name_no_user_folder() -> None:
    for file in DOCS:
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"(?i)[a-z]:\\users\\(?!<)", text), f"{file.name}: a user's folder"
        assert not re.search(r"/home/(?!<)\w", text), f"{file.name}: a user's folder"


def test_a_page_opens_by_its_name_and_nothing_outside_the_docs_does(tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    page = api.guide_page("coach.md")
    assert page["title"] == "The training coach" and "## The hints" in page["text"]
    assert api.guide_page("../rewards.md")["title"] == "The rewards that come with NitroLearn"
    for bad in (
        "../../LICENSE",
        "../../README.md",
        "a/../coach.md",
        "/etc/passwd",
        "coach",
        "..\\x.md",
        "nope.md",
    ):
        assert "error" in api.guide_page(bad), bad


def test_the_report_names_no_user_or_folder(tmp_path: Path) -> None:
    """The report: versions, the last Check this PC, the bot's settings and its console's end, with the user's
    name and every folder of theirs taken out, however a path is written."""
    project = tmp_path / "home" / "samplayer" / "NitroLearn"
    runs = project / "runs"
    project.mkdir(parents=True)
    folder = make_bot(runs, "my-bot")
    settings = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(
        settings + f'\n# from {project}\n[pretrain]\nreplays = "C:/Users/SamPlayer/Documents/My Games/x"\n',
        encoding="utf-8",
    )
    console = (
        "Training my-bot\n"
        f"saved {runs / 'my-bot' / 'checkpoints'}\n"
        r"Traceback: File C:\Users\samplayer\AppData\Local\Programs\NitroLearn\python\nitro\trainer.py" + "\n"
        "warning from /home/samplayer/.cache/x and /Users/samplayer/x\n"
        "user samplayer said hi; SAMPLAYER too; samplayerx is another word\n"
    )
    (folder.root / CONSOLE).write_text("old line\n" * 100 + console, encoding="utf-8")
    checks = {
        "checks": [
            {"name": "PyTorch", "state": "ok", "message": "fine", "fix": ""},
            {"name": "Disk", "state": "warning", "message": f"little room on {project}", "fix": ""},
        ],
        "verdict": "1 warning",
    }
    text = helping.report(project, runs, folder, checks)
    home = tmp_path / "home" / "samplayer"
    scrubbed = helping.scrub(text, project, runs, user="samplayer", home=home)
    assert "NitroLearn " in scrubbed and "Python " in scrubbed, "the versions"
    assert "WARNING: Disk: little room on <NitroLearn>" in scrubbed and "1 checks OK" in scrubbed
    assert "[pretrain]" in scrubbed, "the bot's settings"
    assert f"saved <runs>{os.sep}my-bot{os.sep}checkpoints" in scrubbed, "the folder as this system writes it"
    assert "C:/Users/<you>/Documents/My Games/x" in scrubbed
    assert r"C:\Users\<you>\AppData" in scrubbed and "/home/<you>/.cache" in scrubbed
    assert "/Users/<you>/x" in scrubbed and "user <you> said hi; <you> too" in scrubbed
    assert "samplayerx is another word" in scrubbed, "a longer word is left alone"
    assert "samplayer" not in scrubbed.replace("samplayerx", "").lower(), "no trace of the name"
    assert str(tmp_path) not in scrubbed
    assert scrubbed.count("old line") == helping.CONSOLE_LINES - 5, "only the console's last lines"


def test_the_window_copies_a_report_without_a_bot_and_before_any_check(tmp_path: Path) -> None:
    api = Api(ROOT, tmp_path / "runs")
    out = api.discord_report("")
    assert out["checked"] is False and "not run yet" in out["text"]
    assert str(tmp_path) not in out["text"] and str(ROOT) not in out["text"]
    assert "error" in api.discord_report("no-such-bot")
    make_bot(tmp_path / "runs", "b1")
    with_bot = api.discord_report("b1")
    assert "**Bot: b1**" in with_bot["text"] and "(no console yet)" in with_bot["text"]


def test_the_report_hides_a_user_folder_with_a_space_and_the_weights_and_biases_account() -> None:
    """A Windows user folder may hold a space ("Sam Player"), and settings files write backslashes twice; the
    W&B account shows in the settings (entity) and in W&B's own console lines."""
    text = (
        'replays = "C:\\\\Users\\\\Sam Player\\\\Documents\\\\x"\n'
        "C:/Users/Sam Player/Videos and C:\\Users\\Sam Player\n"
        "wandb: Currently logged in as: sammy99 (sammy-team). Use `wandb login --relogin` to force relogin\n"
        "wandb: View run at https://wandb.ai/sammy-team/nitrolearn/runs/abc\n"
        '[wandb]\nentity = "sammy-team"\nproject = "nitrolearn"\n'
    )
    scrubbed = helping.scrub(
        text, Path("/opt/NitroLearn"), Path("/opt/NitroLearn/runs"), user="sp", home=Path("/x")
    )
    assert "Player" not in scrubbed and "sammy" not in scrubbed, scrubbed
    assert 'C:\\\\Users\\\\<you>\\\\Documents\\\\x"' in scrubbed and "C:/Users/<you>/Videos and" in scrubbed
    assert "https://wandb.ai/<you>/nitrolearn/runs/abc" in scrubbed and 'entity = "<you>"' in scrubbed
    assert 'project = "nitrolearn"' in scrubbed, "other settings stay"


def test_the_report_hides_a_user_folder_with_an_apostrophe() -> None:
    """Windows user folders can hold an apostrophe (O'Neil); the whole folder name goes, while a quoted path
    keeps its closing quote."""
    text = "C:\\Users\\Sam O'Neil\\NitroLearn\\x\nC:\\Users\\sam.o'neil\\y\n'C:\\Users\\Kim'\n"
    scrubbed = helping.scrub(text, Path("/opt/N"), Path("/opt/N/runs"), user="sp", home=Path("/x"))
    assert "Neil" not in scrubbed and "neil" not in scrubbed, scrubbed
    assert "C:\\Users\\<you>\\NitroLearn\\x" in scrubbed and "C:\\Users\\<you>\\y" in scrubbed
    assert "'C:\\Users\\<you>'" in scrubbed


def test_the_report_hides_the_folders_of_other_drives_shared_folders_and_addresses() -> None:
    n = Path("C:/NitroLearn")

    def scrub(line: str) -> str:
        return helping.scrub(line, n, n / "runs", user="zed", home=Path("/x"))

    for line, hidden in (
        ("C:\\Users\\Sam Smith\\x", "C:\\Users\\<you>\\x"),
        ("D:\\Sam Smith\\Bots\\run", "D:\\<folder>\\run"),
        ("\\\\SAMS-PC\\share\\x", "\\\\<pc>\\<folder>\\x"),
        ('collision_meshes = "D:/Sam/meshes"', 'collision_meshes = "D:/<folder>/meshes"'),
        ('replays = "E:/Sam Smith"', 'replays = "E:/<folder>"'),
        ("write to sam@mail.com", "write to <email>"),
        ("/mnt/disk/sam/meshes", "/mnt/<folder>/meshes"),
    ):
        assert scrub(line) == hidden
    for line in (
        'File "C:\\NitroLearn\\python\\nitro\\trainer.py", line 3',
        "<NitroLearn>/python/nitro/trainer.py",
        "https://discord.gg/MNGn6vKPMC and 50/50 // 1,200 km/h",
        "scale: 3/4",
    ):
        assert "<folder>" not in scrub(line), line


def test_only_real_comments_leave_the_settings() -> None:
    for line, left in (
        ('project = "my #1 bot"', 'project = "my #1 bot"'),
        ('project = "my #1 bot"  # said here', 'project = "my #1 bot"'),
        ('x = "C# bot\'s"', 'x = "C# bot\'s"'),
        ("x = 'a # b' # c \"d\"", "x = 'a # b'"),
        ("x = 1 # it's #2", "x = 1"),
        ("  # all of it", ""),
    ):
        assert helping.without_comments(line) == left


def test_the_report_fits_a_message_and_leads_with_what_helps(tmp_path: Path) -> None:
    folder = make_bot(tmp_path / "runs", "b1")
    settings = folder.settings.read_text(encoding="utf-8")
    folder.settings.write_text(
        "# a comment line\n" * 200 + settings + '\n\n[wandb]\nproject = "my #1 bot"  # said here\n',
        encoding="utf-8",
    )
    (folder.root / CONSOLE).write_text(
        "".join(f"console line {i:03d} {'x' * 40}\n" for i in range(100)) + "the error itself\n",
        encoding="utf-8",
    )
    text = Api(ROOT, tmp_path / "runs").discord_report("b1")["text"]
    assert len(text) <= helping.REPORT_LIMIT
    order = ["NitroLearn report", "Check this PC", "**Bot: b1**", "the error itself", "Settings:"]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)
    assert "a comment line" not in text and "said here" not in text and 'project = "my #1 bot"' in text
    assert "console line 099" in text and "console line 061" not in text, "the oldest lines go first"
    folder.settings.write_text(
        settings + "\n".join(f"# x\nkey_{i} = {i}" for i in range(400)), encoding="utf-8"
    )
    long = Api(ROOT, tmp_path / "runs").discord_report("b1")["text"]
    assert f"last {helping.CONSOLE_LEAST} lines" in long, "some of the console always stays"
