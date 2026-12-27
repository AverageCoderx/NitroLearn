"""`nitro update`: NitroLearn's newest release. Nothing here runs by itself: the dashboard asks `latest` when
it opens, at most once a day (`nitro.dashboard.updating`), and the update runs only when asked.

The installed version is Cargo.toml's (the installer's `project_version`); releases are the GitHub Releases
of the project, tagged v<version>. Two ways to the new version:

- a git checkout moves to the release's tag (fetched first), only when its tracked files are unchanged;
- any other folder gets the tag's source archive: its files are copied over the folder's, never touching
  what is the user's (the bots, settings, replays, saves and tool folders, read from .gitignore with a fixed
  minimum). A file of the installed release that the new one no longer has is removed (only when the
  installed release's own archive could be read to tell). A file of NitroLearn's that the user changed is
  copied to .tmp/update/replaced/<old version>/ before it is overwritten or removed; text files are compared
  without regard to line endings.

Then the installer runs again (install.sh, or install.ps1 on Windows). The compiled core is never in the
code: the installer replaces it. On Windows a running NitroLearn keeps its core locked, so there the
installer runs in its own window once NitroLearn has closed.

    python -m nitro.update --wait-pid <pid> -- <command ...>   (waits for a process to end, then starts one)
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from nitro import swap

REPO = "AverageCoderx/NitroLearn"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
ARCHIVE = f"https://github.com/{REPO}/archive/refs/tags/v{{version}}.zip"
AGENT = "NitroLearn-updater"  # the only thing said about the asker: no names, no machine details
CHECK_SECONDS = 10.0
DOWNLOAD_SECONDS = 180.0
GIT_SECONDS = 300.0
WINDOWS = sys.platform == "win32"
WORK = Path(".tmp") / "update"
REPLACED = WORK / "replaced"
NOTE_LINES = 8
NOTE_CHARS = 700
ESCAPED = 0xE000  # where release notes' escaped marks wait while the others are taken out (private use)
LISTED = 10  # the files the user had changed, named one by one; the rest are counted (all are in the backup)
# Never written by an update, whatever .gitignore says: what the user makes and what the installer keeps.
KEPT = (
    "/runs/",
    "/bots/",
    "/saves/",
    "/ab/",
    "/wandb/",
    "/replays/",
    "*.replay",
    "*.rlpr*",
    "/my-settings/",
    "/packs/",
    "*.nitropack.zip",
    "/collision_meshes/",
    "/rocketsim_recordings/",
    "/.venv/",
    "/.tools/",
    "/.cache/",
    "/.tmp/",
    "/.scratch/",
    "/target/",
    "/.git",
)
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

Fetch = Callable[[str, float], bytes]
Say = Callable[[str], None]


class UpdateError(Exception):
    """The update cannot go on; the message says why in plain words. `details` is what git, GitHub or the
    system said, for the log and a helper."""

    def __init__(self, text: str, details: str = "") -> None:
        super().__init__(text)
        self.details = details


SAFE = "Nothing was changed."
OFFLINE = "no answer from the internet. Check your connection, then try again"
INCOMPLETE = (
    "Some of NitroLearn's own files are missing. Your bots are safe. Install the newest NitroLearn into "
    "the same folder."
)
DAMAGED = (
    "The update did not arrive whole. Nothing was changed. Check for updates again, then update once more."
)


def _no_answer(err: BaseException, what: str, after: str = "") -> UpdateError:
    """GitHub could not be reached, or not to the end."""
    reason = _reason(err)
    if isinstance(getattr(err, "reason", err), ssl.SSLError) or "CERTIFICATE" in reason.upper():
        text = f"{what}: an antivirus or this network blocks the secure connection to GitHub."
    else:
        text = f"{what}: {OFFLINE}."
    return UpdateError(f"{text} {after}".strip(), reason)


# ---------- versions ----------


def _install_steps(root: Path) -> ModuleType:
    """The installer's steps (tools/install_steps.py, standard library only) as a module."""
    path = root / "tools" / "install_steps.py"
    spec = importlib.util.spec_from_file_location("nitro_install_steps", path)
    if spec is None or spec.loader is None:
        raise UpdateError(INCOMPLETE, f"{path} is missing")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # reading leaves no file behind
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = writes
    return module


def installed_version(root: Path) -> str:
    """The version of the NitroLearn in `root`, as the installer reads it (Cargo.toml)."""
    try:
        steps = _install_steps(root)
    except OSError as err:
        raise UpdateError(INCOMPLETE, str(err)) from None
    try:
        return str(steps.project_version(root))
    except (OSError, steps.Stop) as err:
        why = getattr(err, "detail", "") or str(err)
        raise UpdateError(INCOMPLETE, f"the installed version could not be read: {why}") from None


def version_key(version: str) -> tuple[tuple[int, ...], int]:
    """Orders versions: 1.10.0 after 1.9.2, and 1.1.0-rc1 before 1.1.0."""
    core, _, extra = version.strip().lstrip("v").partition("-")
    numbers = tuple(int(n) for n in re.findall(r"\d+", core.split("+")[0]))
    return (numbers + (0,) * (3 - len(numbers)), 0 if extra else 1)


# ---------- checking ----------


@dataclass(frozen=True)
class Release:
    version: str
    tag: str
    date: str  # "1 December 2026", or "" when GitHub gives none
    notes: str  # the release notes' first lines
    page: str  # the release's page on GitHub


@dataclass(frozen=True)
class Check:
    installed: str
    release: Release
    state: str  # "newer" (an update is out), "same", or "older" (this folder is ahead of the release)
    git: bool  # a git checkout: updated with git
    blocked: str  # why the update cannot run in this folder now; "" when it can

    @property
    def line(self) -> str:
        """The check's result in one sentence."""
        out = self.release
        if self.state == "newer":
            when = f" ({out.date})" if out.date else ""
            return f"You have {self.installed}. NitroLearn {out.version} is out{when}."
        if self.state == "older":
            return f"You have {self.installed}, newer than the newest release ({out.version})."
        return f"You have {self.installed}, the newest version."

    def view(self) -> dict[str, object]:
        return {**asdict(self), "line": self.line}


def fetch(url: str, seconds: float) -> bytes:
    """One request, with a short time limit and a generic name for the asker."""
    request = urllib.request.Request(
        url, headers={"User-Agent": AGENT, "Accept": "application/vnd.github+json"}
    )
    with urllib.request.urlopen(request, timeout=seconds) as answer:
        data: bytes = answer.read()
    return data


def _reason(err: BaseException) -> str:
    reason = getattr(err, "reason", None) or err
    return str(reason).strip() or type(err).__name__


def _http_problem(err: urllib.error.HTTPError, what: str, after: str = "") -> UpdateError:
    limited = err.headers is not None and err.headers.get("X-RateLimit-Remaining") == "0"
    if err.code == 404:
        why = "no release was found on NitroLearn's page. Try again later"
    elif err.code == 429 or limited:
        why = "GitHub allows only a few checks an hour from one connection. Try again later"
    elif err.code == 403:
        why = "GitHub was not allowed to answer. A firewall on this network may block it"
    else:
        why = "GitHub has a problem of its own right now. Try again later"
    return UpdateError(f"{what}: {why}. {after}".strip(), f"GitHub answered {err.code} ({err.reason})")


def _date(text: object) -> str:
    try:
        day = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def _plain_span(text: str) -> str:
    """Markdown's inline marks taken out of `text` (no code in it): links and pictures as their words, bold
    and italic marks, and backslash escapes."""
    # An escaped mark is no mark: it is set aside first (as a private-use character), then put back plain.
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!<>])", lambda m: chr(ESCAPED + ord(m[1])), text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<(https?://[^>\s]+)>", r"\1", text)
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", r"\1", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?<!\w)_(?=\S)([^_]+?)(?<=\S)_(?!\w)", r"\1", text)  # never a snake_case name
    return re.sub(f"[{chr(ESCAPED)}-{chr(ESCAPED + 127)}]", lambda m: chr(ord(m[0]) - ESCAPED), text)


def plain_text(markdown: str) -> str:
    """One line of markdown as plain text; what is inside `backticks` is kept as it is written."""
    parts = re.split(r"(`+)(.+?)\1", markdown)
    out = []
    for i in range(0, len(parts), 3):
        out.append(_plain_span(parts[i]))
        if i + 2 < len(parts):
            out.append(parts[i + 2].strip())
    return "".join(out)


def first_lines(body: object, lines: int = NOTE_LINES, chars: int = NOTE_CHARS) -> str:
    """The first lines of release notes as plain text: headings' marks and empty lines left out, each list
    item (or paragraph) on one line, list items starting with "- ", and markdown's marks taken out."""
    kept: list[str] = []
    joins = False  # the line before was text that a wrapped line goes on
    for line in str(body or "").replace("\r\n", "\n").split("\n"):
        text = line.strip()
        if not text:
            joins = False
            continue
        heading = text.startswith("#")
        item = re.match(r"([-*+]|\d+[.)]) +", text)
        if joins and not heading and not item:
            kept[-1] += " " + plain_text(text)
            continue
        if len(kept) == lines:
            break
        if heading:
            if not text.lstrip("#").strip():
                continue
            kept.append(plain_text(text.lstrip("#").strip()))
        elif item and item[1] in "-*+":
            kept.append("- " + plain_text(text[item.end() :]))
        else:
            kept.append(plain_text(text))
        joins = not heading
    out = "\n".join(kept)
    return out if len(out) <= chars else out[: chars - 1].rstrip() + "…"


def read_release(data: object) -> Release:
    """GitHub's answer for a release, checked for what is used."""
    if not isinstance(data, dict) or not isinstance(data.get("tag_name"), str):
        raise ValueError("no tag")
    tag = data["tag_name"]
    version = tag.removeprefix("v")
    if not re.fullmatch(r"\d+(\.\d+)*(-[0-9A-Za-z.]+)?", version):
        raise ValueError(f"the tag {tag!r} names no version")
    page = str(data.get("html_url") or "")
    return Release(
        version=version,
        tag=tag,
        date=_date(data.get("published_at") or ""),
        notes=first_lines(data.get("body")),
        page=page if page.startswith("https://github.com/") else "",
    )


def latest(get: Fetch | None = None) -> Release:
    """Asks GitHub for the newest release. UpdateError, with a message for the user, when it cannot."""
    what = "Could not check for updates"
    try:
        answer = (get or fetch)(LATEST, CHECK_SECONDS)
    except urllib.error.HTTPError as err:
        raise _http_problem(err, what) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        raise _no_answer(err, what) from None
    try:
        release = read_release(json.loads(answer.decode("utf-8")))
    except (ValueError, UnicodeDecodeError) as err:
        raise UpdateError(
            f"{what}: something else answered in place of GitHub. If this wifi asks you to log in, do "
            "that in your browser first, then try again.",
            f"GitHub's answer could not be read ({err})",
        ) from None
    return release


def compare(release: str, installed: str) -> str:
    """How the version `release` stands to `installed`: "newer", "older" or "same"."""
    new, old = version_key(release), version_key(installed)
    return "newer" if new > old else "older" if new < old else "same"


def check(root: Path, get: Fetch | None = None) -> Check:
    """Asks GitHub for the newest release and compares it with the folder's version. UpdateError, with a
    message for the user, when it cannot."""
    installed = installed_version(root)
    release = latest(get)
    state = compare(release.version, installed)
    git = is_git(root)
    return Check(installed, release, state, git, blocked=git_blocked(root) if git else "")


# ---------- what may not run beside an update ----------


def trainers(runs: Path) -> list[str]:
    """The bots in `runs` that are training now."""
    from nitro.dashboard import bots

    return [folder.root.name for folder in bots.bot_folders(runs) if bots.running(folder) is not None]


def busy(runs: Path) -> str:
    """Why an update cannot run now (a bot trains, or the ladder plays), or ""."""
    from nitro import ladder

    if ladder.playing(runs) is not None:
        return "The ladder is playing matches: wait until it is done, or stop it."
    names = trainers(runs)
    if not names:
        return ""
    listed = ", ".join(names)
    return f"Stop training first: {listed} {'is' if len(names) == 1 else 'are'} training."


# ---------- a git checkout ----------


def is_git(root: Path) -> bool:
    return (root / ".git").exists()


# Said of a git checkout NitroLearn cannot move by itself; the details say what a developer does about it.
DEVELOPER = "This is a developer's copy of NitroLearn: it is not updated from here. Nothing was changed."


def _git(root: Path, *args: str, seconds: float = 60.0) -> subprocess.CompletedProcess[str]:
    flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0  # type: ignore[attr-defined, unused-ignore]
    try:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=seconds,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},  # never waits for a password
            creationflags=flags,
        )
    except FileNotFoundError:
        raise UpdateError(DEVELOPER, "this folder is a git checkout, but git is not installed") from None
    except subprocess.TimeoutExpired:
        raise UpdateError(
            "The update took too long and was stopped. Check your connection, then try again.",
            f"git {args[0]} did not finish in {seconds:.0f} seconds",
        ) from None


def _said(done: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in (done.stderr + "\n" + done.stdout).splitlines() if line.strip()]
    return lines[-1] if lines else f"git ended with code {done.returncode}"


def git_changes(root: Path) -> list[str]:
    """The tracked files changed in the checkout (files the user added do not count)."""
    done = _git(root, "status", "--porcelain", "--untracked-files=no")
    if done.returncode != 0:
        raise UpdateError(DEVELOPER, f"git could not say what changed in this folder ({_said(done)})")
    return [line[3:].strip() for line in done.stdout.splitlines() if line.strip()]


def git_blocked(root: Path) -> str:
    """Why git cannot update this checkout as it is, or ""."""
    problem = git_problem(root)
    return str(problem) if problem else ""


def git_problem(root: Path) -> UpdateError | None:
    """git_blocked's reason with its details, or None."""
    try:
        changes = git_changes(root)
    except UpdateError as err:
        return err
    if not changes:
        return None
    shown = ", ".join(changes[:3]) + (f" and {len(changes) - 3} more" if len(changes) > 3 else "")
    return UpdateError(
        "This is a developer's copy of NitroLearn with changes of its own. NitroLearn never overwrites them, "
        "so it is not updated from here. Nothing was changed.",
        f"changed: {shown}. Commit or undo the changes, then update.",
    )


def update_git(root: Path, release: Release, say: Say = print) -> None:
    """Moves the checkout to the release's tag: a fast-forward of its branch, or a checkout of the tag when
    no branch is checked out. Refuses with changed files, or a branch with commits of its own."""
    if problem := git_problem(root):
        raise problem
    say("Fetching the release from git")
    fetched = _git(root, "fetch", "--tags", seconds=GIT_SECONDS)
    if fetched.returncode != 0:
        raise UpdateError(
            f"The release could not be downloaded: {OFFLINE}. {SAFE}",
            f"git could not fetch the release ({_said(fetched)})",
        )
    tag = release.tag
    if _git(root, "rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}").returncode != 0:
        raise UpdateError(DEVELOPER, f"the release's tag {tag} is not in this checkout's remote")
    branch = _git(root, "symbolic-ref", "-q", "--short", "HEAD")
    if branch.returncode == 0:
        name = branch.stdout.strip()
        if _git(root, "merge-base", "--is-ancestor", "HEAD", tag).returncode != 0:
            raise UpdateError(
                DEVELOPER,
                f"the branch {name} has commits the release does not have: `git merge {tag}` adds them",
            )
        say(f"Moving {name} to {tag}")
        moved = _git(root, "merge", "--ff-only", tag, seconds=GIT_SECONDS)
    else:
        say(f"Checking out {tag}")
        moved = _git(root, "checkout", "--quiet", tag, seconds=GIT_SECONDS)
    if moved.returncode != 0:
        raise UpdateError(DEVELOPER, f"git could not move to {tag} ({_said(moved)})")


# ---------- a folder from the release's archive ----------


@dataclass
class Kept:
    """Which paths are the user's: .gitignore's patterns (only these forms: `name`, `/name`, `name/`,
    `dir/name`, with * and ?) and the fixed minimum. Matched without regard to case."""

    patterns: list[tuple[str, bool, bool]] = field(default_factory=list)  # (glob, anchored, folders only)

    @classmethod
    def read(cls, *ignore_files: Path) -> Kept:
        lines = list(KEPT)
        for file in ignore_files:
            with contextlib.suppress(OSError, UnicodeDecodeError):
                lines += file.read_text(encoding="utf-8").splitlines()
        kept = cls()
        for line in lines:
            text = line.strip()
            if not text or text.startswith(("#", "!")):
                continue
            folder = text.endswith("/")
            text = text.strip("/")
            kept.patterns.append((text.lower(), line.strip().startswith("/") or "/" in text, folder))
        return kept

    def covers(self, path: str) -> bool:
        """Whether `path` (relative, with /) is the user's: it, or a folder it is in, matches."""
        parts = path.lower().split("/")
        for pattern, anchored, folders_only in self.patterns:
            for end in range(1, len(parts) + 1):
                if folders_only and end == len(parts):
                    continue
                name = "/".join(parts[:end]) if anchored else parts[end - 1]
                if fnmatch.fnmatchcase(name, pattern):
                    return True
        return False


@dataclass
class Copied:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)  # the user's changed copies, kept in `backup`
    removed: list[str] = field(default_factory=list)  # the old release's files the new one no longer has
    kept: list[str] = field(default_factory=list)  # in the release, but the user's: never written
    backup: str = ""


def unpack(data: bytes, target: Path) -> Path:
    """The source archive `data` into `target`, without its one top folder. Refuses an archive with a path
    that would land outside `target`; links are left out."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise UpdateError(DAMAGED, "the download is not a zip archive") from None
    members = [info for info in archive.infolist() if not info.is_dir()]
    tops = {PurePosixPath(info.filename).parts[0] for info in members if info.filename}
    if len(tops) != 1:
        raise UpdateError(DAMAGED, "the download is not NitroLearn's source archive")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for info in members:
        parts = PurePosixPath(info.filename).parts[1:]
        if (
            not parts
            or any(p in ("", "..") or ":" in p or "\\" in p for p in parts)
            or info.filename[0] == "/"
        ):
            raise UpdateError(DAMAGED, f"the download holds a strange path ({info.filename})")
        mode = info.external_attr >> 16
        if mode & 0o170000 == 0o120000:
            continue  # a link
        file = target.joinpath(*parts)
        file.parent.mkdir(parents=True, exist_ok=True)
        try:
            content = archive.read(info)
        except (zipfile.BadZipFile, zlib.error, EOFError) as err:  # damaged on the way
            raise UpdateError(DAMAGED, f"{type(err).__name__}: {err}") from None
        file.write_bytes(content)
        if mode & 0o111 and not WINDOWS:
            file.chmod(0o755)
    return target


def is_text(data: bytes) -> bool:
    """Whether a file is text, as git tells it when it converts line endings: no NUL byte in it. Every binary
    file NitroLearn ships (pictures, fonts, recordings, compiled programs) has NUL bytes."""
    return b"\0" not in data


def same_content(one: bytes, other: bytes) -> bool:
    """Whether two copies of a file hold the same: binary files byte for byte, text files whatever their line
    endings (a checkout or archive made on Windows has CRLF where the release's archive has LF)."""
    if one == other:
        return True
    if not (is_text(one) and is_text(other)):
        return False
    return one.replace(b"\r\n", b"\n") == other.replace(b"\r\n", b"\n")


def copy_release(root: Path, new: Path, old: Path | None, backup: Path, say: Say = print) -> Copied:
    """Puts the release's files (`new`) in place in `root` and removes the old release's (`old`) files that
    the new one no longer has, all at once (`nitro.swap`: an OSError means that nothing changed). The user's
    paths (`Kept`) are left alone. A file that differs from the old release (or from the new one when the old
    one is not at hand) is the user's change: it is copied into `backup` first. Text files are compared
    without regard to line endings (`same_content`), and one that differs from the new release only in them is
    left as it is. Without `old` nothing is removed."""
    kept = Kept.read(root / ".gitignore", new / ".gitignore")
    out = Copied(backup=str(backup))

    def keep_changed(rel: str, theirs: Path | None) -> None:
        """Copies `rel` into the backup when it is not as the old release has it (`theirs`)."""
        if (
            theirs is None
            or not theirs.is_file()
            or not same_content(theirs.read_bytes(), (root / rel).read_bytes())
        ):
            saved = backup / rel
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / rel, saved)
            out.replaced.append(rel)

    files: list[str] = []
    # The file that says the folder's version (Cargo.toml) goes last.
    version = new / "Cargo.toml"
    for file in sorted((p for p in new.rglob("*") if p.is_file()), key=lambda p: (p == version, p)):
        rel = file.relative_to(new).as_posix()
        target = root / rel
        if kept.covers(rel):
            out.kept.append(rel)
        elif target.is_dir() or any(parent.is_file() for parent in target.parents if root in parent.parents):
            out.kept.append(rel)  # a file or folder of the user's stands where the release has one
        elif not target.is_file():
            out.added.append(rel)
            files.append(rel)
        elif not same_content(target.read_bytes(), file.read_bytes()):
            keep_changed(rel, None if old is None else old / rel)
            out.changed.append(rel)
            files.append(rel)
    dropped = [] if old is None else _dropped(root, new, old, kept)
    for rel in dropped:
        assert old is not None
        keep_changed(rel, old / rel)
    out.removed = swap.swap(root, new, files, dropped)
    gone = f"removed {len(out.removed)} the new version no longer has" if out.removed else "removed none"
    say(f"Copied {len(out.changed)} changed and {len(out.added)} new files; {gone}.")
    return out


def _dropped(root: Path, new: Path, old: Path, kept: Kept) -> list[str]:
    """The files in `root` that the old release shipped and the new one does not (names compared without
    regard to case, as Windows does), never the user's paths."""
    shipped = {path.relative_to(new).as_posix().lower() for path in new.rglob("*") if path.is_file()}
    found = []
    for file in sorted(path for path in old.rglob("*") if path.is_file()):
        rel = file.relative_to(old).as_posix()
        target = root / rel
        if rel.lower() in shipped or kept.covers(rel) or target.is_symlink() or not target.is_file():
            continue
        found.append(rel)
    return found


INSTALLED_BUT = 2  # tools/install_steps.py's CHECK_FAILED


def full(err: OSError) -> bool:
    """Whether the disk is full (ENOSPC, or Windows' own two numbers for it)."""
    return err.errno == errno.ENOSPC or getattr(err, "winerror", None) in (39, 112)


def update_files(
    root: Path, release: Release, installed: str, get: Fetch = fetch, say: Say = print
) -> Copied:
    """Downloads the release's source archive (and the installed version's, to tell the user's changes
    from the release's) into .tmp/update and copies the release's files over the folder."""
    work = root / WORK
    say(f"Downloading NitroLearn {release.version}")
    try:
        new = unpack(get(ARCHIVE.format(version=release.version), DOWNLOAD_SECONDS), work / "new")
    except urllib.error.HTTPError as err:
        raise _http_problem(err, "The release could not be downloaded", SAFE) from None
    except OSError as err:
        if full(err):
            raise UpdateError(
                f"The disk is full. {SAFE} Free some space, then update again.", str(err)
            ) from None
        if err.errno is not None and not isinstance(
            err, (urllib.error.URLError, ConnectionError, TimeoutError, socket.gaierror, ssl.SSLError)
        ):
            raise UpdateError(
                "The update could not be written: a program (an antivirus, a backup, OneDrive) holds "
                f"NitroLearn's folder. {SAFE} Close it, then update again.",
                str(err),
            ) from None
        raise _no_answer(err, "The release could not be downloaded", SAFE) from None
    except http.client.HTTPException as err:
        raise _no_answer(err, "The release could not be downloaded", SAFE) from None
    old: Path | None
    try:
        old = unpack(get(ARCHIVE.format(version=installed), DOWNLOAD_SECONDS), work / "old")
    except (urllib.error.URLError, OSError, http.client.HTTPException, UpdateError):
        old = None
        say(
            f"The files of {installed} could not be downloaded to compare with: every file of NitroLearn's "
            "that differs is kept in the backup folder first."
        )
    try:
        return copy_release(root, new, old, root / REPLACED / installed, say)
    except OSError as err:
        where = Path(err.filename).name if err.filename else "a file"
        if swap.cut_short(root):
            raise UpdateError(
                f"The update stopped part way: another program (an antivirus, an editor) holds {where}. "
                "Restart the PC, then open NitroLearn: it finishes the update by itself. Your bots are safe.",
                str(err),
            ) from None
        held = f"Another program (an antivirus, an editor) holds {where}. {SAFE} Close it, then update again."
        why = f"The disk is full. {SAFE} Free some space, then update again." if full(err) else held
        raise UpdateError(why, str(err)) from None
    finally:
        for folder in (work / "old",) if swap.cut_short(root) else (work / "new", work / "old"):
            shutil.rmtree(folder, ignore_errors=True)


# ---------- Windows' Apps list ----------

# NitroLearn-Setup's own entries in Windows' Apps list (installer/NitroLearn.iss, EntryId): its AppIdentity,
# for a second folder with a mark after it, then "_is1".
APPS_LIST = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
APPS_LIST_ENTRY = "{8C1E5A42-3B7D-4F2A-9E61-6D0B7C2F4A19}"


def show_version_in_apps_list(root: Path, version: str, registry: Any = None) -> bool:
    """Windows, after an update of a folder NitroLearn-Setup installed: the version Windows' Apps list shows
    follows (DisplayVersion in Setup's own per-user entry for this folder; another folder's is left alone).
    True when it was changed."""
    if registry is None:
        if not WINDOWS:
            return False
        import winreg as registry
    try:
        with registry.OpenKey(registry.HKEY_CURRENT_USER, APPS_LIST) as listed:
            names = [registry.EnumKey(listed, i) for i in range(registry.QueryInfoKey(listed)[0])]
    except OSError:
        return False
    access = registry.KEY_QUERY_VALUE | registry.KEY_SET_VALUE
    changed = False
    for name in names:
        if not (name.startswith(APPS_LIST_ENTRY) and name.endswith("_is1")):
            continue
        try:
            with registry.OpenKey(registry.HKEY_CURRENT_USER, f"{APPS_LIST}\\{name}", 0, access) as key:
                location = str(registry.QueryValueEx(key, "InstallLocation")[0])
                if _same_folder(location, str(root)):
                    registry.SetValueEx(key, "DisplayVersion", 0, registry.REG_SZ, version)
                    changed = True
        except OSError:
            continue
    return changed


def compile_code(root: Path) -> None:
    """Has Python prepare NitroLearn's files (its `__pycache__`), so the first start of the new version need
    not. Files that did not change are skipped; when it fails, that start does it as before."""
    code = root / "python" / "nitro"
    if code.is_dir():
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            words = [sys.executable, "-m", "compileall", "-q", str(code)]
            subprocess.run(words, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False)


def _same_folder(one: str, other: str) -> bool:
    def plain(path: str) -> str:
        return os.path.normcase(os.path.abspath(path.rstrip("\\/") or path))

    return plain(one) == plain(other)


# ---------- the installer ----------


def developer_install() -> bool:
    """Whether this Python has the developer tools (an install made with --dev)."""
    return importlib.util.find_spec("pytest") is not None and importlib.util.find_spec("maturin") is not None


CHOICES = Path(".tools") / "install_choices.json"  # the installer's record of the parts chosen
# The installer's optional parts (tools/install_steps.py's PARTS), as --parts names them.
PARTS = ("gpu", "rlbot", "start_menu", "desktop", "rust", "dev", "recordings")


def recorded_parts(root: Path, rust: bool = False, dev: bool = False) -> str | None:
    """The parts the last install chose, from its record, as the installer's --parts takes them ("none" for
    none); None without a record. RLBot v5 is left out: installed, it stays whatever --parts says, and an
    update never opens its installer again. Rust in the folder and a developer install stay."""
    try:
        data = json.loads((root / CHOICES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    chosen = {part for part in PARTS if data.get(part) is True and part != "rlbot"}
    chosen |= {"rust"} if rust else set()
    chosen |= {"dev"} if dev else set()
    return ",".join(part for part in PARTS if part in chosen) or "none"


def installer_command(
    root: Path, windows: bool = WINDOWS, dev: bool = False, add_rust: bool = False
) -> list[str]:
    """The installer, as `Install NitroLearn.cmd` or `bash install.sh` runs it, without questions: the parts
    the last install chose (so its menu does not wait for Enter), and the dashboard not opened by it (the
    update opens it again itself). Without a record of the parts: Rust stays when the folder has it, and a
    developer install stays one. `add_rust`: the build tools too."""
    rust = add_rust or (root / ".tools" / "cargo" / "bin" / ("cargo.exe" if windows else "cargo")).is_file()
    parts = recorded_parts(root, rust, dev)
    if windows:
        flags = ["-Parts", parts] if parts is not None else ["-Dev"] if dev else ["-Rust"] if rust else []
        return [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(root / "install.ps1"),
            *flags,
            "-NoLaunch",
        ]
    flags = [f"--parts={parts}"] if parts is not None else ["--dev"] if dev else ["--rust"] if rust else []
    return ["bash", str(root / "install.sh"), *flags, "--no-launch"]


def _quoted(text: str) -> str:
    """`text` as a PowerShell '...' string. PowerShell takes the typographic quotes U+2018 to U+201B for '
    too (a folder named with one), so each of them is doubled as well."""
    return "'" + re.sub("(['\u2018-\u201b])", r"\1\1", text) + "'"


def finisher_command(
    wait_pid: int, installer: Sequence[str] | None, reopen: Sequence[str] | None, cwd: Path
) -> list[str]:
    """Windows: a PowerShell window that waits for process `wait_pid` (the dashboard, or `nitro update`) to
    end, so nothing holds the compiled core any more, then runs the installer and opens the dashboard
    again. It stays open to be read when the installer did not finish (its code 2: finished, but the final
    check found something)."""
    lines = [
        "$Host.UI.RawUI.WindowTitle = 'NitroLearn'",
        "Write-Host 'Setting up NitroLearn. This takes a few minutes; it opens again by itself.'",
        "Write-Host 'Waiting for NitroLearn to close...'",
        f"Wait-Process -Id {int(wait_pid)} -ErrorAction SilentlyContinue",
        "Start-Sleep -Seconds 2",
        "$code = 0",
    ]
    if installer:
        lines += [f"& {' '.join(_quoted(part) for part in installer)}", "$code = $LASTEXITCODE"]
    if reopen:
        arguments = ", ".join(_quoted(part) for part in reopen[1:])
        lines.append(
            f"Start-Process -FilePath {_quoted(reopen[0])} -ArgumentList {arguments} "
            f"-WorkingDirectory {_quoted(str(cwd))}"
        )
    lines.append(
        "if ($code -eq 0) { Write-Host 'Finished.'; Start-Sleep -Seconds 4 } "
        "elseif ($code -eq 2) { Write-Host 'Finished, but the final check found something to fix: in "
        "NitroLearn, press Check this PC at the top.'; Read-Host 'Press Enter to close' } "
        "else { Write-Host 'Setup did not finish; the message above says why. Your bots are safe.'; "
        "Write-Host 'To try again: in NitroLearn, press Check this PC, then Repair NitroLearn. If NitroLearn "
        "does not open, run NitroLearn-Setup again into the same folder.'; Read-Host 'Press Enter to close' }"
    )
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "; ".join(lines)]


def start_detached(command: Sequence[str], cwd: Path, console: bool) -> None:
    """Starts `command` on its own, living on when this process ends; `console`: in a window of its own
    (Windows)."""
    if WINDOWS:
        flags = subprocess.CREATE_NEW_CONSOLE if console else subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined, unused-ignore]
        subprocess.Popen(list(command), cwd=cwd, creationflags=flags, close_fds=True)
    else:
        subprocess.Popen(
            list(command),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


def reopen_command(argv: Sequence[str], executable: str = sys.executable) -> list[str] | None:
    """How the dashboard started (`nitro dashboard ...`) as a command that starts it again, windowless on
    Windows; None when this process is not the dashboard started that way."""
    if list(argv[:1]) != ["dashboard"]:
        return None
    python = Path(executable)
    if WINDOWS and python.name.lower() == "python.exe" and python.with_name("pythonw.exe").is_file():
        python = python.with_name("pythonw.exe")
    return [str(python), "-m", "nitro", *argv]


def relaunch_command(wait_pid: int, command: Sequence[str]) -> list[str]:
    """A process that waits for `wait_pid` to end, then starts `command` (this module's `main`)."""
    return [sys.executable, "-m", "nitro.update", "--wait-pid", str(int(wait_pid)), "--", *command]


# ---------- the whole update ----------


@dataclass
class Done:
    old: str
    new: str
    how: str  # "git" or "files"
    copied: Copied = field(default_factory=Copied)


def apply(root: Path, found: Check, get: Fetch = fetch, say: Say = print) -> Done:
    """Brings the folder's code to `found`'s release (installer not included)."""
    if found.state != "newer":
        raise UpdateError(f"{found.line} There is nothing to update.")
    if found.git:
        update_git(root, found.release, say)
        done = Done(found.installed, installed_version(root), "git")
    else:
        copied = update_files(root, found.release, found.installed, get, say)
        done = Done(found.installed, installed_version(root), "files", copied)
    if replaced := done.copied.replaced:
        files = "1 file" if len(replaced) == 1 else f"{len(replaced)} files"
        say(
            f"{files} of NitroLearn's that you had changed (kept in {done.copied.backup} before they were "
            "replaced):"
        )
        for rel in replaced[:LISTED]:
            say(f"  {rel}")
        if len(replaced) > LISTED:
            say(f"  and {len(replaced) - LISTED} more")
    return done


def command(
    root: Path,
    runs: Path,
    *,
    check_only: bool = False,
    yes: bool = False,
    installer: str = "",
    result: Path | None = None,
    get: Fetch = fetch,
    ask: Callable[[str], str] = input,
    say: Say = print,
    run_installer: Callable[[list[str], Path], int] | None = None,
) -> int:
    """`nitro update` (`check_only`: `nitro update --check`). `installer`: "now" runs it here, "window" in
    its own window once this process has ended (the default on Windows), "later" leaves it to the
    dashboard. `result` gets what happened as JSON, for the dashboard."""

    def keep(data: dict[str, object]) -> None:
        if result is not None:
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def stopped(err: UpdateError) -> int:
        if err.details:
            say(f"Details: {err.details}")
        say(str(err))
        keep({"error": str(err), **({"details": err.details} if err.details else {})})
        return 1

    try:
        found = check(root, get)
    except UpdateError as err:
        return stopped(err)
    say(found.line)
    if found.state == "newer" and found.release.notes:
        say(found.release.notes)
    if check_only or found.state != "newer":
        return 0
    try:
        if found.blocked and (blocked := git_problem(root)):
            raise blocked
        if problem := busy(runs):
            raise UpdateError(problem)
        if not yes and ask(
            f"Update to {found.release.version} now? Your bots, settings and saves are kept. [y/N] "
        ).strip().lower() not in ("y", "yes"):
            say("Nothing was changed.")
            return 0
        done = apply(root, found, get, say)
    except UpdateError as err:
        return stopped(err)
    show_version_in_apps_list(root, done.new)
    compile_code(root)
    mode = installer or ("window" if WINDOWS else "now")
    data: dict[str, object] = {"old": done.old, "new": done.new, "how": done.how, **asdict(done.copied)}
    steps = installer_command(root, dev=developer_install())
    if mode == "later":
        say(f"Updated from {done.old} to {done.new}. The last step runs once NitroLearn has closed.")
        keep({**data, "installer": "later"})
        return 0
    if mode == "window":
        start_detached(finisher_command(os.getpid(), steps, None, root), root, console=True)
        say(f"Updated from {done.old} to {done.new}. A new window runs the last step once this ends.")
        keep({**data, "installer": "window"})
        return 0
    say("Finishing the update (a few minutes; longer when PyTorch changes)")
    runner = run_installer or (
        lambda cmd, cwd: subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL).returncode
    )
    code = runner(steps, root)
    to_fix = code == INSTALLED_BUT  # it is installed; its final check found something
    if code != 0 and not to_fix:
        say(
            f"NitroLearn {done.new} is here, but its last step did not finish. Your bots are safe. In "
            "NitroLearn, press Check this PC, then Repair NitroLearn."
        )
        keep({**data, "installer": "failed"})
        return 1
    say(f"Updated from {done.old} to {done.new}. Close NitroLearn and open it again to use it.")
    if to_fix:
        say("The final check found something to fix: press Check this PC.")
    keep({**data, "installer": "done"})
    return 0


# ---------- waiting for a process, then starting one ----------


def _alive(pid: int) -> bool:
    from nitro.dashboard.bots import pid_alive

    return pid_alive(pid)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 4 or args[0] != "--wait-pid" or args[2] != "--":
        print("usage: python -m nitro.update --wait-pid <pid> -- <command ...>", file=sys.stderr)
        return 2
    pid, then = int(args[1]), args[3:]
    deadline = time.monotonic() + 120
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.3)
    start_detached(then, Path.cwd(), console=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
