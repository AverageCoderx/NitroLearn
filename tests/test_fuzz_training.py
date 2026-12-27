"""tools/fuzz_training.py and tools/fuzz_bots.py: a few of their cases with every test run, and that the first
sees what it looks for."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
TOOL = ROOT / "tools" / "fuzz_training.py"
sys.path.insert(0, str(TOOL.parent))

import fuzz_training  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="its runs start as forks")
NEEDS_MESHES = pytest.mark.skipif(
    not (ROOT / "collision_meshes" / "soccar").is_dir(), reason="no collision meshes in the project"
)


@NEEDS_MESHES
@pytest.mark.parametrize(
    ("check", "kind", "cases"),
    [("ends", "plain", 12), ("resume", "plain", 12), ("resume", "models", 4)],
)
def test_a_few_odd_bots_end_in_words_and_resume_to_the_bit(
    tmp_path: Path, check: str, kind: str, cases: int
) -> None:
    words = [check, "--with", kind, "--seed", "5", "--cases", str(cases), "--seconds", "300"]
    command = [sys.executable, str(TOOL), *words, "--out", str(tmp_path / "cases")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=400, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert " 0 went well" not in done.stdout, "a check that trains nothing checks nothing"


@NEEDS_MESHES
def test_quick_hands_break_no_bot_and_lose_no_kept_save(tmp_path: Path) -> None:
    command = [sys.executable, str(TOOL.with_name("fuzz_bots.py")), "--seconds", "12", "--seed", "3"]
    command += ["--out", str(tmp_path / "bots")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=400, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


def test_two_saves_are_told_apart_by_one_bit() -> None:
    save = {"learner": {"w": torch.tensor([1.0, float("nan")])}, "steps": [1, 2], "rate": float("nan")}
    other = {"learner": {"w": save["learner"]["w"].clone()}, "steps": [1, 2], "rate": float("nan")}  # type: ignore[index]
    assert fuzz_training.differences(save, other) == []
    other["learner"]["w"][0] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))  # type: ignore[index]
    other["steps"] = [1, 3, 4]
    assert fuzz_training.differences(save, other) == [".learner.w", ".steps[1]", ".steps[2]"]


def test_a_page_of_python_errors_and_a_crash_are_finds_and_a_sentence_is_not() -> None:
    assert fuzz_training.bad(99, "") and fuzz_training.bad(-11, "") and fuzz_training.bad(98, "")
    assert fuzz_training.bad(1, "Traceback (most recent call last):\n")
    assert not fuzz_training.bad(1, "1 problem in case.toml: ...") and not fuzz_training.bad(0, "Saved.")
