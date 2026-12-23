"""Checks the release's files for text that must not ship, before a release and in its CI.

    python tools/release_scrub.py [--base REF]

Every tracked text file is checked for internal decision numbers (a capital D and two or three digits, as a
word), "private:" markers, graphics card models (what our machines are; the tests' made-up PCs and
the website's own account of its speed measurement may have them) and names of people and private bots.
Sources that earlier releases credit but new work must not draw on are checked in the lines added since REF
(the previous release, or the commit a push started from), or in every file without --base. The words are
kept here as SHA-256 hashes, so this file does not name them; a match prints the file, line and word, so it
can be dropped. The ready-trained bot's own name is public, written exactly so (PUBLIC_NAME); inside the bots
that ship it is refused like any other. Exit 1 on any match.
"""

from __future__ import annotations

import argparse
import hashlib
import pickletools
import re
import subprocess
import sys
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

# The first 16 hex digits of each word's SHA-256 (the word lower-case). NEVER: names of people and of private
# bots, checked in every file. NEW: work credited in earlier releases that new work must not add to, checked
# in the lines added since --base.
NEVER = frozenset(
    {
        "04640e7dee5200e9",
        "8bd45e781a4ea998",
        "a6761ccff1191f3e",
        "53b2946160fcd21c",
        "0930417631d146a6",
        "e15d07b70392f79c",
        "76a9a71751f8918a",
    }
)
NEW = frozenset({"e0901b044970ff1b"})
PATTERNS = (
    ("a decision number", re.compile(r"\bD\d{2,3}\b")),
    ("a private marker", re.compile(r"\bprivate:", re.IGNORECASE)),
)
CARD = re.compile(r"\b[RG]TX[ -]?\d{3,4}\b|\b\d{4} (?:SUPER|Ti)\b", re.IGNORECASE)
SKIPPED = ("tools/release_scrub.py", "tests/test_release_scrub.py")
# The bots that ship are opened and checked whole: their files' names, their texts and their saves' texts.
BOTS = re.compile(r"configs/ready-bots/[^/]+\.zip")
# The name NitroLearn gives its ready-trained bot. Alone only: not in a path, a run's name or with a version.
PUBLIC_NAME = re.compile(r"(?<![\w./\\-])Lyncoya Mini(?![\w/\\-])(?!\s+V?\d)")
_WORD = re.compile(r"[A-Za-z0-9]+")


def hashed(word: str) -> str:
    return hashlib.sha256(word.lower().encode()).hexdigest()[:16]


def private_words(line: str, words: frozenset[str]) -> list[str]:
    return [word for word in _WORD.findall(line) if hashed(word) in words]


def bot_texts(archive: Path) -> Iterator[tuple[str, str]]:
    """(where, text) of everything readable in a packed bot. A save's texts are read out of its pickle, which
    is never run; its weights are numbers, not text."""
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.namelist():
            yield member, member
            if not member.endswith(".pt"):
                for number, line in enumerate(zipped.read(member).decode("utf-8", "replace").splitlines(), 1):
                    yield f"{member}:{number}", line
                continue
            with zipped.open(member) as inner, zipfile.ZipFile(inner) as save:
                for part in save.namelist():
                    if part.endswith(".pkl"):
                        for _, value, _ in pickletools.genops(save.read(part)):
                            if isinstance(value, str):
                                yield member, value
                    elif "/data/" not in part:
                        yield member, save.read(part).decode("utf-8", "replace")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def _text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None  # binary
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def tracked(root: Path) -> list[str]:
    return [name for name in _git(root, "ls-files", "-z").split("\0") if name and name not in SKIPPED]


def added_lines(root: Path, base: str) -> Iterator[tuple[str, int, str]]:
    """(file, line number, text) of every line added since `base`."""
    diff = _git(root, "diff", "--unified=0", "--no-color", "--no-ext-diff", base, "--", ".")
    file, number = "", 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            file = line[6:] if line.startswith("+++ b/") else ""
        elif line.startswith("@@"):
            match = re.search(r"\+(\d+)", line)
            number = int(match.group(1)) if match else 0
        elif line.startswith("+") and file and file not in SKIPPED:
            yield file, number, line[1:]
            number += 1


def _bot(archive: Path, name: str) -> list[str]:
    found = []
    try:
        for where, text in bot_texts(archive):
            for what, pattern in PATTERNS:
                if match := pattern.search(text):
                    found.append(f"{name}, {where}: {what} ({match.group(0)})")
            if match := CARD.search(text):
                found.append(f"{name}, {where}: a graphics card's model ({match.group(0)})")
            for word in private_words(text, NEVER | NEW):
                found.append(f"{name}, {where}: a name that must not ship ({word})")
    except (OSError, ValueError, zipfile.BadZipFile) as err:
        found.append(f"{name}: cannot be read, so it cannot be checked ({err})")
    return found


def check(root: Path, base: str | None) -> list[str]:
    found: list[str] = []
    every: list[tuple[str, int, str]] = []
    for name in tracked(root):
        if BOTS.fullmatch(name):
            found += _bot(root / name, name)
            continue
        text = _text(root / name)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            every.append((name, number, line))
            for what, pattern in PATTERNS:
                if match := pattern.search(line):
                    found.append(f"{name}:{number}: {what} ({match.group(0)})")
            if (match := CARD.search(line)) and not name.startswith(("tests/", "site/")):
                found.append(f"{name}:{number}: a graphics card's model ({match.group(0)})")
            for word in private_words(PUBLIC_NAME.sub(" ", line), NEVER):
                found.append(f"{name}:{number}: a name that must not ship ({word})")
    lines: Iterable[tuple[str, int, str]] = every if base is None else added_lines(root, base)
    for name, number, line in lines:
        for word in private_words(line, NEW):
            found.append(f"{name}:{number}: new work from a source that must not be added to ({word})")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="check names only in lines added since this commit")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        found = check(args.root, args.base)
    except subprocess.CalledProcessError as err:
        print(f"Cannot read the files or the changes with git: {err.stderr.strip() or err}", file=sys.stderr)
        return 2
    for line in found:
        print(line)
    print(f"{len(found)} problem(s) found." if found else "Nothing found that must not ship.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
