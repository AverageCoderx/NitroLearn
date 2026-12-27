"""nitro.dashboard.first_steps: what a new bot does by now, from its own training's numbers."""

from __future__ import annotations

from pathlib import Path

from nitro.dashboard import first_steps
from nitro.runs import RunFolder


def metrics(tmp_path: Path, touches: list[float], shots: float = 0.0, header: str = "") -> RunFolder:
    file = tmp_path / "metrics.csv"
    lines = [header or "agent_steps,touches_per_minute,shots_per_minute"]
    lines += [f"{(i + 1) * 50_000},{value},{shots}" for i, value in enumerate(touches)]
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return RunFolder(tmp_path)


def test_it_says_what_the_bot_does_and_what_comes_next(tmp_path: Path) -> None:
    random = first_steps.view(metrics(tmp_path, [0.4] * 8), speed=10_000)
    assert random is not None and "at random" in random["now"] and "finds the ball" in random["next"]
    assert random["minutes"] == [3, 6], "2 to 4 million steps, less the 0.4 million trained"
    assert random["touches"] == [0.4, 0.4] and not random["finds"]
    assert str(random["shots"]) == "[0.0, 0.0]", "never -0.0"

    chasing = first_steps.view(metrics(tmp_path, [0.4] * 5 + [18.0] * 30), speed=10_000)
    assert chasing is not None and chasing["now"] == "It goes for the ball." and chasing["minutes"] is None
    assert chasing["touches"] == [0.4, 18.0], "its first minutes beside its newest"
    assert "at the goal" in chasing["next"]

    shooting = first_steps.view(metrics(tmp_path, [20.0] * 30, shots=2.0), speed=10_000)
    assert shooting is not None and "shoots" in shooting["now"]


def test_a_late_or_stopped_bot_gets_no_time(tmp_path: Path) -> None:
    late = first_steps.view(metrics(tmp_path, [0.4] * 100), speed=10_000)
    assert late is not None and late["minutes"] is None, "past the usual steps: nothing is promised"
    stopped = first_steps.view(metrics(tmp_path, [0.4] * 8), speed=0)
    assert stopped is not None and stopped["minutes"] is None


def test_an_older_bot_that_hardly_touches_the_ball_is_not_called_new(tmp_path: Path) -> None:
    folder = metrics(tmp_path, [1.9] * 8)
    file = folder.metrics
    file.write_text(file.read_text(encoding="utf-8").replace("0000,", "00000000,"), encoding="utf-8")
    assert first_steps.view(folder, speed=10_000) is None


def test_nothing_is_said_without_enough_to_read(tmp_path: Path) -> None:
    assert first_steps.view(RunFolder(tmp_path / "missing"), 1.0) is None
    assert first_steps.view(metrics(tmp_path, [0.4] * 3), 1.0) is None
    assert first_steps.view(metrics(tmp_path, [0.4] * 9, header="agent_steps,other,more"), 1.0) is None
