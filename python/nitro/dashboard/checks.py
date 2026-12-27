"""Check this PC: the checks of `nitro doctor`, for the dashboard. The command runs as its own process, since
its graphics-card check loads PyTorch, which the dashboard's own process never does."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from nitro import problems
from nitro.dashboard import winapp
from nitro.doctor import NO_CARD

COMMAND = "nitro doctor"  # the same checks in a terminal (the handbook's commands page)
SECONDS = 300.0  # the first load of PyTorch from a cold disk can take minutes
_STATES = {"OK": "ok", "WARN": "warning", "FAIL": "problem"}


def run(project: Path, seconds: float = SECONDS) -> dict[str, Any]:
    """Runs `nitro doctor --json` in `project` and returns what the page shows (`read`)."""
    flags = 0
    if sys.platform == "win32":  # no console window flashing up
        flags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined, unused-ignore]
    try:
        done = subprocess.run(
            [winapp.console_python(), "-m", "nitro", "doctor", "--json"],
            cwd=project,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=seconds,
            creationflags=flags,
        )
    except subprocess.TimeoutExpired:
        return {
            "error": "The checks took too long and were stopped. This can happen on a first start. Restart "
            "the PC if it happens again, then press Check again"
        }
    except FileNotFoundError as err:  # NitroLearn's own Python is gone
        return problems.Problem(problems.PART, str(err), [problems.REPAIR]).view()
    return read(done.stdout, done.stderr)


def read(printed: str, complaints: str = "") -> dict[str, Any]:
    """What `nitro doctor --json` printed, as the page shows it: each check with its state ("ok", "note",
    "warning" or "problem"), its message and how to fix it, the counts, and the report's last line."""
    lines = [line for line in printed.splitlines() if line.strip()]
    try:
        report = json.loads(lines[-1])
        checks = [
            {
                "name": str(check["name"]),
                "state": "note" if check["detail"] == NO_CARD else _STATES[check["status"]],
                "message": str(check["detail"]),
                "fix": str(check.get("fix", "")),
                "details": str(check.get("details", "")),
                "actions": list(check.get("actions") or []),
            }
            for check in report["checks"]
        ]
    except (IndexError, ValueError, KeyError, TypeError):
        said = "\n".join((complaints.strip() or printed.strip()).splitlines()[-problems.DETAIL_LINES :])
        found = problems.from_output(said, 1)
        why = "" if found.text in (problems.FAULT, problems.CLOSED) else f" {found.text}"
        text = f"The checks stopped before they were done. Your bots are safe.{why}"
        problem = problems.Problem(text, said, found.actions or [problems.REPAIR])
        problems.keep(problem)
        return problem.view()
    out = {
        "verdict": str(report.get("verdict", "")),
        "version": str(report.get("version", "")),
        "command": COMMAND,
    }
    return _counted(out, checks)


def _counted(out: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return out | {
        "checks": rows,
        "problems": sum(row["state"] == "problem" for row in rows),
        "warnings": sum(row["state"] == "warning" for row in rows),
    }


def joined(out: dict[str, Any], more: list[dict[str, Any]]) -> dict[str, Any]:
    """`out` (`read`) with the rows of `self_check` after its own."""
    found = _counted(out, out["checks"] + more)
    if found["problems"] and not out["problems"]:
        found["verdict"] = "Something here keeps NitroLearn from working well: see below."
    return found
