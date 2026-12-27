"""Nobody who uses the window, setup or the handbook is told to type a command or shown a program's raw error.
Commands stay in the handbook's commands page, in sections named for the terminal, and in a real terminal."""

from __future__ import annotations

import ast
import dataclasses
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from nitro import doctor, problems
from nitro.config import rewards, schema, state_setters
from nitro.dashboard import guide, reward_guide

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "python" / "nitro"
DOCS = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "docs/guide").glob("*.md")),
]
# What has to be there: (file, words on the line) - why.
ALLOWED = (
    ("api.py", "$ nitro reward-check"),  # the console's own header, looked for in it
    ("safe.py", "[Errno "),  # looked for in an error, never shown
    ("safe.py", "[WinError "),
    ("checks.py", "nitro doctor"),  # not drawn
    ("app.py", "pip install pywebview"),  # printed only in a real terminal
    ("more_buttons.py", "import sys, wandb"),  # W&B's own login, run and not shown
)
COMMAND = re.compile(
    r"\bnitro(?:\.sh|\.cmd)? "
    r"(?:train|resume|watch|export|eval|skills|ab|new|pack|unpack|surgery|doctor|update|"
    r"rebuild|practice|specialist|ladder|gauntlet|strength|wandb|pretrain|reward-check|check-settings|"
    r"score-replay|convert-replays|get-replays|fetch-\w+|install-rlbot|import-\w+|dashboard|carry-on)\b|"
    r"\.\\+nitro\b|\./nitro\.sh|\b(?:a|the|your) terminal\b|\bPowerShell\b|\bwandb login\b|\bpip install\b|"
    r"\binstall\.(?:sh|ps1)|\bcommand line\b|\bsudo\b"
)
RAW = re.compile(r"\bTraceback\b|\berrno\b|\bexit code\b|\bWinError\b|\bstrerror\b", re.IGNORECASE)
# A section of the handbook for people who use the terminal, a Linux PC or the code.
OWN_SECTION = re.compile(r"terminal|linux|developer|rented|by hand", re.IGNORECASE)


def _allowed(name: str, line: str) -> bool:
    return any(name == file and words in line for file, words in ALLOWED)


def test_the_page_and_the_viewer_name_no_command() -> None:
    found = []
    parts = [p for folder in ("dashboard/web", "viewer/web") for p in sorted((PACKAGE / folder).glob("*"))]
    for part in (p for p in parts if p.suffix in (".js", ".html")):
        text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m[0].count("\n"), part.read_text("utf-8"), flags=re.S)
        for n, line in enumerate(text.splitlines(), 1):
            line = re.sub(r"(^|\s)//.*$", "", line)
            if (hit := COMMAND.search(line) or RAW.search(line)) and not _allowed(part.name, line):
                found.append(f"{part.name}:{n}: {line[max(0, hit.start() - 50) : hit.end() + 40]}")
    assert not found, "\n".join(found)


def _texts(file: Path) -> Iterator[tuple[int, str]]:
    """The strings of a Python file that are not docstrings."""
    tree = ast.parse(file.read_text(encoding="utf-8"))
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.lineno, node.value


def test_the_windows_python_side_names_no_command() -> None:
    found = [
        f"{file.name}:{line}: {text[:120]}"
        for file in sorted((PACKAGE / "dashboard").glob("*.py"))
        for line, text in _texts(file)
        if (COMMAND.search(text) or (" " in text and RAW.search(text))) and not _allowed(file.name, text)
    ]
    assert not found, "\n".join(found)


# Calls whose caught errors are only NitroLearn's own sentences (a value, an emblem, a bot's name, or
# `bots.locked`).
OWN_WORDS = {"bot", "stage", "stage_together", "_bot_changes", "check_livery", "discord_report"}


def test_no_call_of_the_window_answers_with_an_exceptions_own_text() -> None:
    """`nitro.problems` words an error: {"error": str(err)} would show Python's."""
    found = []
    for file in sorted((PACKAGE / "dashboard").glob("*.py")):
        for call in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not isinstance(call, ast.FunctionDef) or call.name in OWN_WORDS:
                continue
            for node in ast.walk(call):
                if not isinstance(node, ast.Dict):
                    continue
                for key, value in zip(node.keys, node.values, strict=True):
                    named = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
                    said = isinstance(key, ast.Constant) and key.value in ("error", "why", "errors")
                    if said and "err" in named and "problems" not in named:
                        found.append(f"{file.name}:{node.lineno} ({call.name})")
    assert not found, "\n".join(found)


def test_the_explanations_and_short_helps_name_no_command() -> None:
    texts = {**guide.MORE, **{f"nerd {k}": v for k, v in guide.NERD.items()}}
    texts |= {f"reward {k}": str(v) for k, v in reward_guide.MORE.items()}
    for module in (schema, rewards, state_setters):
        for name, kind in vars(module).items():
            if isinstance(kind, type) and dataclasses.is_dataclass(kind):
                for field in dataclasses.fields(kind):
                    if rule := field.metadata.get("rule"):
                        texts[f"{name}.{field.name}"] = rule.help
    found = [f"{k}: {hit[0]}" for k, text in texts.items() if (hit := COMMAND.search(text))]
    assert len(texts) > 200 and not found, "\n".join(found)


def test_every_known_problem_reads_plainly() -> None:
    said = [k.text for k in problems.KNOWN if isinstance(k.text, str)]
    said += [problems.PART, problems.FAULT, problems.CLOSED, problems.UNFINISHED, problems.ARENA]
    for text in said:
        assert not problems.has_command(text) and not problems.is_raw(text), text
    for known in problems.KNOWN:
        for action in known.actions:
            assert action["do"] and action["label"][0].isupper(), action


def _raised() -> Iterator[tuple[str, str]]:
    """What NitroLearn's own errors say, in every module: the whole text of each `raise Kind("...")`."""
    skip = {"ab.py", "task_runs.py", "notices.py", "practice.py", "rlgym_import.py"}  # typed, or developers'
    for file in sorted(PACKAGE.glob("*.py")):
        if file.name in skip:
            continue
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                first = node.exc.args[0]
                pieces = [
                    n for n in ast.walk(first) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                ]
                if isinstance(first, (ast.JoinedStr, ast.Constant)) and pieces:
                    yield f"{file.name}:{node.lineno}", "x".join(str(p.value) for p in pieces)


def test_an_error_that_names_a_command_still_says_something_without_it() -> None:
    """The window leaves out what is only for a terminal: something has to be left to read."""
    found = [
        f"{where}: {text[:140]}"
        for where, text in _raised()
        if problems.has_command(text)
        and len(problems.without_commands(text)) < 25
        and problems.from_output(text, problems.SAID).text == problems.FAULT
    ]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("page", DOCS, ids=lambda p: p.name)
def test_the_handbook_shows_the_windows_way(page: Path) -> None:
    if page.name == "commands.md":
        return
    found, headings = [], [""]
    for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if heading := re.match(r"(#+) (.+)", line):
            level = len(heading[1])
            headings = [*headings[:level], *[""] * (level - len(headings)), heading[2]]
        elif COMMAND.search(line) and not any(OWN_SECTION.search(h) for h in headings[1:]):
            found.append(f"{page.name}:{n} ({headings[-1]}): {line[:120]}")
    assert not found, "\n".join(found)


def test_check_this_pc_gives_every_problem_a_plain_fix() -> None:
    facts = doctor.GpuFacts
    results = [
        doctor.python_result((3, 9, 0)),
        doctor.gpu_result(facts("2.14.1+cpu", None, False)),
        doctor.gpu_result(facts("2.14.1+cu126", "12.6", False)),
        doctor.gpu_result(facts("2.14.1+cu126", "12.6", True, "Card", (5, 0), ("sm_80",), 8.0)),
        doctor.core_result("0.0.0-other"),
        doctor.meshes_result(ROOT / "nothing here"),
        doctor.rust_toolchain_result(None),
        doctor.driver_result(None, None),
        doctor.driver_result(doctor.DriverFacts("1", (12, 6)), None),
        doctor.vc_runtime_result(False),
        doctor.webview2_result(None),
        doctor.rlbot_result(doctor.RLBotFound(None)),
        doctor.torch_result(OSError("[WinError 126] c10.dll"), True),
        doctor.disk_result(Path("/"), 9.7),
        doctor.temp_space_result(Path("/"), 5.0),
    ]
    for result in results:
        said = f"{result.detail} {result.fix}"
        assert result.fix and not COMMAND.search(said) and not RAW.search(said), said
        assert "Errno" not in said and ".dll" not in said and "nitro" not in said, said
    assert "9.7 GB free" in results[-2].detail, "never rounded up to the limit it is under"
    buttons = {a["do"] for result in results for a in result.actions}
    assert {"get_arena", "repair", "install_rlbot", "open_url"} <= buttons


# What setup's scripts say to a person: the text given to these.
SAYS = re.compile(r"\b(?:tell|note|say|Stop|Write-Host|Fail|echo)\b[ (]", re.IGNORECASE)


@pytest.mark.parametrize(
    "file",
    [
        "install.ps1",
        "nitro.cmd",
        "Install NitroLearn.cmd",
        "Uninstall NitroLearn.cmd",
        "tools/app_shortcuts.ps1",
    ],
)
def test_setup_asks_for_no_command(file: str) -> None:
    lines = (ROOT / file).read_text(encoding="utf-8-sig").splitlines()
    found = [line.strip() for line in lines if SAYS.search(line) and COMMAND.search(line)]
    assert not found, "\n".join(found)


def test_setups_steps_and_boxes_ask_for_no_command() -> None:
    tree = ast.parse((ROOT / "tools" / "install_steps.py").read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("tell", "Stop")
        ):
            for piece in ast.walk(node):
                if (
                    isinstance(piece, ast.Constant)
                    and isinstance(piece.value, str)
                    and COMMAND.search(piece.value)
                ):
                    found.append(f"install_steps.py:{piece.lineno}: {piece.value[:120]}")
    boxes = (ROOT / "installer" / "NitroLearn.iss").read_text(encoding="utf-8-sig").splitlines()
    found += [
        line.strip()
        for line in boxes
        if re.search(r"MsgBox|Caption|SuppressibleMsgBox", line) and COMMAND.search(line)
    ]
    assert not found, "\n".join(found)
