from __future__ import annotations

import dataclasses
import logging

import pytest

from nitro.health import HealthMonitor, TrainingProblem, TrendWarnings, learning_problems
from nitro.learner import LearnStats

HEALTHY = LearnStats(
    policy_loss=0.1,
    value_loss=0.5,
    entropy=0.9,
    approx_kl=0.01,
    clip_fraction=0.1,
    explained_variance=0.3,
    grad_norms={"policy": 0.4, "value": 1.0},
    reward_scale=2.0,
    gradient_steps=8,
    skipped_updates=0,
    grad_scale=4096.0,
    param_change=1e-3,
    policy_change=2e-3,
    inference_mismatch=1e-9,
    params_finite=True,
)


def with_(**changes: object) -> LearnStats:
    return dataclasses.replace(HEALTHY, **changes)  # type: ignore[arg-type]


def test_a_nan_loss_stops_training_with_a_clear_message() -> None:
    with pytest.raises(TrainingProblem, match="NaN or infinite") as info:
        HealthMonitor("stop", fp16=True).check(with_(value_loss=float("nan")))
    assert 'on_training_problem = "warn"' in str(info.value)


def test_nan_weights_and_skipped_fp32_updates_are_problems() -> None:
    monitor = HealthMonitor("warn", fp16=False)
    assert monitor.check(with_(params_finite=False)) == ["the network weights contain NaN or infinity"]
    (problem,) = monitor.check(with_(skipped_updates=1))
    assert "1 of 8 learning updates had NaN or infinite gradients" in problem


def test_an_isolated_fp16_skip_is_normal_but_repeated_skips_stop_training() -> None:
    # With one update per iteration, FP16 loss scaling's designed overflow skips a whole iteration.
    monitor = HealthMonitor("stop", fp16=True)
    one_skipped = with_(gradient_steps=1, skipped_updates=1)
    assert monitor.check(one_skipped) == []
    assert monitor.check(with_(gradient_steps=1, skipped_updates=0)) == []
    monitor.check(one_skipped)
    monitor.check(one_skipped)
    with pytest.raises(TrainingProblem, match="100% of learning updates were skipped 3 iterations in a row"):
        monitor.check(one_skipped)
    # With eight updates per iteration, two fully skipped iterations already make 16 in a row.
    monitor = HealthMonitor("stop", fp16=True)
    monitor.check(with_(skipped_updates=8))
    with pytest.raises(TrainingProblem, match="the last 16 learning updates were all skipped"):
        monitor.check(with_(skipped_updates=8))


def test_a_collapsing_loss_scale_is_a_problem() -> None:
    (problem,) = HealthMonitor("warn", fp16=True).check(with_(grad_scale=0.25))
    assert "loss scale has fallen to 0.25" in problem


def test_repeated_partial_skipping_is_a_problem(caplog: pytest.LogCaptureFixture) -> None:
    monitor = HealthMonitor("warn", fp16=True)
    monitor.check(HEALTHY)
    with caplog.at_level(logging.WARNING, logger="nitro"):
        assert monitor.check(with_(skipped_updates=3)) == []
        assert monitor.check(with_(skipped_updates=3)) == []
        (problem,) = monitor.check(with_(skipped_updates=3))
    assert "38% of learning updates were skipped 3 iterations in a row" in problem
    assert "Training problem" in caplog.text


def test_learning_problems_spot_runs_whose_updates_did_not_work() -> None:
    assert learning_problems([HEALTHY, with_(entropy=0.8)]) == []
    frozen = learning_problems(
        [with_(param_change=0.0, policy_change=0.0), with_(param_change=0.0, policy_change=0.0)]
    )
    assert "the weights did not change in 2 of 2 iterations" in frozen
    assert any(p.startswith("the policy did not change") and "2 of 2" in p for p in frozen)
    assert any("entropy stayed" in p for p in frozen)
    assert learning_problems([with_(skipped_updates=8)]) == [
        "every learning update was skipped in 1 of 1 iterations"
    ]
    # One iteration in ten without an applied update (an FP16 overflow) is tolerated.
    one_skip = [with_(entropy=0.9 - i / 100) for i in range(9)] + [
        with_(skipped_updates=8, param_change=0.0, policy_change=0.0)
    ]
    assert learning_problems(one_skip) == []
    assert learning_problems([with_(value_loss=float("nan"), entropy=0.8), HEALTHY]) == [
        "NaN or infinity in losses or weights (iterations 1 to 1)"
    ]


SHARES = {"velocity_player_to_ball": 0.7, "face_ball": 0.1, "strong_touch": 0.2}


def test_a_steady_run_gets_no_trend_warnings() -> None:
    warnings = TrendWarnings()
    assert not any(warnings.check(HEALTHY, 300_000.0, SHARES) for _ in range(500))


@pytest.mark.parametrize(
    ("changes", "speed", "shares", "says"),
    [
        ({"entropy": 0.05}, 300_000.0, SHARES, "raise ppo.entropy"),
        ({"policy_change": 0.05}, 300_000.0, SHARES, "lower ppo.policy_lr"),
        ({"value_loss": 50.0}, 300_000.0, SHARES, "lower ppo.value_lr"),
        ({}, 100_000.0, SHARES, "another program"),
        ({}, 300_000.0, {"bump": 0.95, "goal": 0.05}, "'bump' reward makes up 95%"),
    ],
)
def test_a_trend_warning_says_what_to_change_and_is_not_repeated_every_iteration(
    changes: dict[str, float], speed: float, shares: dict[str, float], says: str
) -> None:
    warnings = TrendWarnings()
    for _ in range(30):
        assert warnings.check(HEALTHY, 300_000.0, SHARES) == []
    first = warnings.check(with_(**changes), speed, shares)
    assert len(first) == 1 and says in first[0]
    assert warnings.check(with_(**changes), speed, shares) == []


def test_a_single_paying_reward_is_a_choice_not_farming() -> None:
    warnings = TrendWarnings()
    only_one_pays = {"velocity_player_to_ball": 1.0, "goal": 0.0, "bump": 0.0}
    assert not any(warnings.check(HEALTHY, 300_000.0, only_one_pays) for _ in range(150))


def test_value_predictions_worse_than_the_average_warn_only_when_they_persist() -> None:
    warnings = TrendWarnings()
    bad = with_(explained_variance=-0.2)
    assert not any(warnings.check(bad, 300_000.0, SHARES) for _ in range(19))
    assert "predicted worse than simply guessing the average" in warnings.check(bad, 300_000.0, SHARES)[0]


def test_the_slow_first_iteration_after_the_games_are_rebuilt_is_not_a_speed_warning() -> None:
    warnings = TrendWarnings()
    for _ in range(30):
        assert warnings.check(HEALTHY, 300_000.0, SHARES) == []
    assert warnings.check(HEALTHY, None, SHARES) == [], "warming up after a save says nothing about the PC"
    assert "another program" in warnings.check(HEALTHY, 100_000.0, SHARES)[0]
