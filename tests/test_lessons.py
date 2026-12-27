"""Lessons from specialist bots: the package format, the lesson settings, the coach, the copy
loss, the Lessons tab's file editing, and (with collision meshes) a whole package-check-teach-resume round."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nitro import lessons, specialist
from nitro.config.loader import ConfigError, parse_toml
from nitro.config.schema import ModelConfig, NitroConfig, PPOConfig
from nitro.dashboard import lesson_tab
from nitro.dashboard.api import Api
from nitro.envs import core_settings
from nitro.learner import Learner
from nitro.model import ActorCritic, build_networks
from nitro.ppo import masked_kl, masked_log_probs
from nitro.rollout import Rollout
from nitro.runs import RunFolder

ROOT = Path(__file__).parents[1]
MESHES = Path(os.environ.get("NITRO_TEST_MESHES", ROOT / "collision_meshes"))
NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
NEEDS_MESHES = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")
CPU = torch.device("cpu")

SPECIALIST_SETTINGS = """
[env]
team_size = 1
opponents = false
[model]
policy = [16, 16]
value = [16, 16]
[[rewards]]
name = "touch_ball"
weight = 3
[[state_setters]]
name = "ball_touch"
min_distance_uu = 300
max_distance_uu = 600
"""


def settings(text: str, base: Path) -> NitroConfig:
    return parse_toml(text, NitroConfig, file=base / "settings.toml", base_dir=base)


def make_package(folder: Path, name: str = "toucher", text: str = SPECIALIST_SETTINGS, **files: str) -> Path:
    """A package as `nitro specialist package` makes one, with a random network; `files` adds or replaces
    files (name -> text)."""
    root = folder / name
    root.mkdir(parents=True)
    (root / "settings.toml").write_text(text, encoding="utf-8")
    config = settings(text, root)
    model = build_networks(config, specialist.observation_size(config), specialist.BASE_ACTIONS)
    torch.save({"format": 1, "policy": model.policy_state_dict()}, root / "policy.pt")
    (root / "specialist.toml").write_text(
        specialist.SPECIALIST_TEMPLATE.format(
            name=name, title="Touch", about="touches", made_by="a test", reward='{ name = "touch_ball" }',
            min_pay=0.5, max_seconds=3.0,
        ),
        encoding="utf-8",
    )  # fmt: skip
    for file, content in files.items():
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(content, encoding="utf-8")
    return root


def checked(package: specialist.Package, own: list[float], auto: list[float] = ()) -> specialist.Package:  # type: ignore[assignment]
    """`package` with a check.json as the check writes it (rates made up)."""
    specialist.write_check(
        package,
        {
            "format": 1,
            "stages": [
                {"name": s.name, "rate": r, "games": 200} for s, r in zip(package.stages, own, strict=True)
            ],
            "auto": [
                {"name": f"auto {k}", "within": list(w), "moments": 50, "rate": r, "games": 200}
                for k, (w, r) in enumerate(zip(specialist.AUTO_WINDOWS, auto, strict=False))
            ],
            "notes": [],
        },
    )
    return specialist.load(str(package.folder), package.folder.parent)


# ---------- settings ----------


def test_a_bot_without_lessons_sends_the_core_what_it_sent_before(tmp_path: Path) -> None:
    sent = json.loads(core_settings(settings("", tmp_path)))
    assert "lessons" not in sent
    assert [s["kind"]["name"] for s in sent["state_setters"]] == ["kickoff"]


def test_lesson_settings_load_and_mistakes_are_named(tmp_path: Path) -> None:
    config = settings('[[lessons]]\nspecialist = "a"\nshare = 0.3\n', tmp_path)
    assert config.active_lessons[0].share == 0.3 and config.active_lessons[0].graduate_at == 0.8
    off = settings('[[lessons]]\nspecialist = "a"\nenabled = false\n', tmp_path)
    assert off.active_lessons == () and "lessons" not in json.loads(core_settings(off))
    wrong = {
        '[[lessons]]\nspecialist = "a"\nshare = 0.6\n[[lessons]]\nspecialist = "b"\nshare = 0.5\n': "add up",
        '[[lessons]]\nspecialist = "a"\n[[lessons]]\nspecialist = "a"\n': "twice",
        '[env]\nsetter_blocks = true\nnum_arenas = 4\n[[lessons]]\nspecialist = "a"\n': "setter_blocks",
        "[[lessons]]\nshare = 0.2\n": "needs the name",
    }
    for text, words in wrong.items():
        with pytest.raises(ConfigError, match=words):
            settings(text, tmp_path)


def test_a_move_reward_the_bot_does_not_have_is_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lesson whose specialist's success reward is not among the bot's own rewards gets the settings
    check's warning (the bot would not keep the move in its own games); it never stops the bot."""
    monkeypatch.setattr(specialist, "FOLDER", tmp_path / "specialists")
    package = tmp_path / "specialists" / "mawkzy"
    package.mkdir(parents=True)
    (package / "specialist.toml").write_text(
        'format = 1\n[specialist]\nname = "mawkzy"\n[success]\nreward = { name = "mawkzy_flick" }\n',
        encoding="utf-8",
    )
    assert specialist.move_reward("mawkzy") == "mawkzy_flick" and specialist.move_reward("none") is None
    lesson = '[[lessons]]\nspecialist = "mawkzy"\n'
    (index, note), *more = settings(lesson, tmp_path).lesson_advice()
    assert index == 0 and not more and 'name = "mawkzy_flick"' in note and "dribble" in note
    assert note in settings(lesson, tmp_path).advice()
    paid = '[[rewards]]\nname = "mawkzy_flick"\nweight = 10\n'
    assert settings(lesson + paid, tmp_path).lesson_advice() == []
    off = paid + 'enabled = false\n[[rewards]]\nname = "touch_ball"\nweight = 1\n'
    assert len(settings(lesson + off, tmp_path).lesson_advice()) == 1, "a reward switched off pays nothing"
    assert settings(lesson + "enabled = false\n", tmp_path).lesson_advice() == []


def test_copying_above_the_safe_cap_is_warned_about(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """pull_cap above 0.1 gets the settings check's warning, in the Lessons tab too; it never stops the
    bot."""
    monkeypatch.setattr(specialist, "FOLDER", tmp_path / "specialists")  # no package: no move warning
    lesson = '[[lessons]]\nspecialist = "mawkzy"\n'
    warned = settings(lesson + "pull_cap = 1\n", tmp_path)
    (index, note), *more = warned.lesson_advice()
    assert index == 0 and not more and "overwritten a bot's other skills" in note
    assert note in warned.advice()
    for text in (
        lesson,  # the default cap
        lesson + "pull_cap = 0.1\n",
        lesson + "pull_cap = 1\nenabled = false\n",
        lesson + "pull_cap = 1\npull = 0\n",
    ):
        assert settings(text, tmp_path).lesson_advice() == [], text
    # The Lessons tab shows it on the lesson, while the change waits for Apply.
    runs = tmp_path / "runs"
    RunFolder.create(runs, "b", ROOT / "configs" / "presets" / "2v2_starter.toml")
    api = Api(ROOT, runs)
    view = lesson_tab.view({"specialist": "mawkzy", "pull_cap": 1})
    staged = api.stage_lessons("b", [{"from": None, "view": view}])
    assert any("overwritten a bot's other skills" in p for p in staged["lessons"][0]["problems"])
    view["pull_cap"] = 0.1
    assert api.stage_lessons("b", [{"from": None, "view": view}])["lessons"][0]["problems"] == []


MDR_LIKE = (
    '[start_from]\nrun = "older"\nkeep_close = 0.3\nkeep_close_half_life = 1_000_000_000\n'
    '[[lessons]]\nspecialist = "mawkzy"\npull = 0.5\npull_cap = 1\n'
)


# ---------- the package ----------


def test_a_package_teaches_its_own_starts_and_rewards_unless_it_names_others(tmp_path: Path) -> None:
    root = make_package(tmp_path)
    package = specialist.load(str(root), tmp_path)
    assert (package.name, package.title, package.tick_skip) == ("toucher", "Touch", 4)
    assert [s.name for s in package.stages] == ["Its own training starts"]
    assert [s.name for s in package.stages[0].setters] == ["ball_touch"]
    assert [(r.name, r.weight) for r in package.rewards] == [("touch_ball", 3.0)]
    assert package.check is None and not specialist.has_stale_check(package)
    (root / "rewards.toml").write_text('[[rewards]]\nname = "air"\nweight = 0.5\n', encoding="utf-8")
    (root / "starts.toml").write_text(
        '[[stages]]\nname = "Close"\nstate_setters = [{ name = "ball_touch", min_distance_uu = 300, '
        'max_distance_uu = 400 }]\n\n[[stages]]\nstate_setters = [{ name = "kickoff" }]\n',
        encoding="utf-8",
    )
    package = specialist.load(str(root), tmp_path)
    assert [s.name for s in package.stages] == ["Close", "Stage 2"]
    assert [(r.name, r.weight) for r in package.rewards] == [("air", 0.5)]
    found = checked(package, [0.5, 0.1], [0.9])
    assert [s.name for s in found.lesson_stages(auto=True)] == ["auto 0", "Close", "Stage 2"]
    assert found.stage_rates(auto=True) == [0.9, 0.5, 0.1] and found.stage_rates(auto=False) == [0.5, 0.1]
    (root / "starts.toml").write_text(
        '[[stages]]\nstate_setters = [{ name = "kickoff" }]\n', encoding="utf-8"
    )
    again = specialist.load(str(root), tmp_path)
    assert again.check is None and specialist.has_stale_check(again), "a check is for the files it checked"


def test_snapshot_stages_read_the_package_csv(tmp_path: Path) -> None:
    from nitro import _core

    row = [0.0] * 41
    row[2], row[12], row[13] = 17.0, 1.0, 1.0  # resting on its wheels, right way up
    csv = ",".join(_core.SNAPSHOT_COLUMNS) + "\n" + ",".join(str(v) for v in row) + "\n"
    root = make_package(
        tmp_path,
        **{
            "starts/a.csv": csv,
            "starts.toml": '[[stages]]\nname = "Mid"\nsnapshots = "starts/a.csv"\narea_x = [-100, 100]\n'
            "area_y = [0, 50]\nnudge = 20\n",
        },
    )
    stage = specialist.load(str(root), tmp_path).stages[0]
    assert stage.snapshots == root / "starts" / "a.csv" and stage.area == (-100, 100, 0, 50)
    assert lessons.core_stage(stage) == {
        "snapshots": str(root / "starts" / "a.csv"),
        "area": [-100, 100, 0, 50],
        "nudge": 20.0,
        "within": None,
    }
    (root / "starts" / "a.csv").write_text("cx,cy\n1,2\n", encoding="utf-8")
    with pytest.raises(specialist.PackageError, match="no column"):
        specialist.load(str(root), tmp_path)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (
            {"settings.toml": SPECIALIST_SETTINGS.replace("[env]", "[env]\ntick_skip = 6\naction_delay = 5")},
            "tick skip",
        ),
        ({"starts.toml": '[[stages]]\nstate_setters = [{ name = "replay", bundled = true }]\n'}, "replay"),
        ({"starts.toml": '[[stages]]\nsnapshots = "../elsewhere.csv"\n'}, "not inside the package"),
        ({"starts.toml": '[[stages]]\nname = "empty"\n'}, "snapshots or state_setters"),
    ],
)
def test_a_package_that_cannot_teach_says_why(
    tmp_path: Path, change: dict[str, str], words: str | None
) -> None:
    (tmp_path / "elsewhere.csv").write_text("x\n", encoding="utf-8")
    root = make_package(tmp_path, **change)
    if words is None:
        specialist.load(str(root), tmp_path)
        return
    with pytest.raises(specialist.PackageError, match=words):
        specialist.load(str(root), tmp_path)


def test_a_package_names_itself_as_its_folder_does(tmp_path: Path) -> None:
    root = make_package(tmp_path)
    root.rename(tmp_path / "other")
    with pytest.raises(specialist.PackageError, match="the two must be the same"):
        specialist.load("other", tmp_path)
    with pytest.raises(specialist.PackageError, match="no specialist package called 'missing'"):
        specialist.load("missing", tmp_path)


def test_the_teacher_is_the_packaged_policy(tmp_path: Path) -> None:
    package = specialist.load(str(make_package(tmp_path)), tmp_path)
    teacher = specialist.teacher(package, CPU)
    saved = torch.load(package.folder / "policy.pt", weights_only=True)["policy"]
    assert all(torch.equal(teacher.state_dict()[k], v) for k, v in saved.items())
    assert not any(p.requires_grad for p in teacher.parameters())


def test_a_specialist_brought_over_from_another_framework_teaches_as_itself(tmp_path: Path) -> None:
    """Its package holds the input map too; one made without it is refused, saying what to do."""
    file = tmp_path / "ported.toml"
    file.write_text(SPECIALIST_SETTINGS.replace("[model]\n", "[model]\ninput_map = 30\n"), encoding="utf-8")
    run = RunFolder.create(tmp_path / "runs", "ported", file)
    size = specialist.observation_size(run.load_settings())
    ported = build_networks(run.load_settings(), size, specialist.BASE_ACTIONS)
    ported.input_map.index.copy_(torch.arange(30).flip(0))
    ported.input_map.scale.uniform_(0.5, 3.0)
    state = {"agent_steps": 500, "learner": {"model": ported.state_dict()}}
    run.save_checkpoint(state, 500, keep=5, milestone_steps=0)
    folder = tmp_path / "specialists"
    root = specialist.package_run(
        run.root, "toucher", success='{ name = "touch_ball" }', min_pay=0.5, max_seconds=3.0, folder=folder
    )
    teacher = specialist.teacher(specialist.load("toucher", folder), CPU)
    seen = torch.randn(50, size)
    with torch.no_grad():
        assert torch.equal(teacher.logits(seen), ported.logits(seen))

    saved = torch.load(root / "policy.pt", weights_only=True)
    saved["policy"] = {k: v for k, v in saved["policy"].items() if not k.startswith("input_map.")}
    torch.save(saved, root / "policy.pt")
    with pytest.raises(specialist.PackageError, match=r"toucher: .*Make the specialist again from that bot"):
        specialist.load("toucher", folder)
    (found,) = specialist.listing(folder)
    assert "Make the specialist again" in found["problem"]
    torch.save({"other": 1}, root / "policy.pt")  # not a package's: a damaged one never hides the others
    assert [one["name"] for one in specialist.listing(folder)] == ["toucher"]


# ---------- the coach ----------


def record(stage: int, success: bool, lesson: int = 0) -> SimpleNamespace:
    return SimpleNamespace(lesson=lesson, stage=stage, success_seconds=1.0 if success else math.nan)


def test_the_coach_fades_the_pull_moves_back_stage_by_stage_and_graduates(tmp_path: Path) -> None:
    root = make_package(
        tmp_path,
        **{
            "starts.toml": '[[stages]]\nstate_setters = [{ name = "kickoff" }]\n'
            '[[stages]]\nstate_setters = [{ name = "random" }]\n'
        },
    )
    package = checked(specialist.load(str(root), tmp_path), [0.5, 0.25], [0.8])
    config = settings(
        f"[[lessons]]\nspecialist = '{root}'\nshare = 0.2\nmin_games = 10\ngraduate_at = 0.5\n"
        "after_graduating = 0.3\n",
        tmp_path,
    )
    coach = lessons.LessonCoach(config, [package])
    assert coach.stage_names[0] == ["auto 0", "Stage 1", "Stage 2"]
    assert coach.target(0) == pytest.approx(0.4) and coach.pull(0) == 1.0, "full pull before any game"
    coach.update([record(0, k < 2) for k in range(10)], 1000)  # 20% of games: half way to the 40% target
    assert coach.rate(0) == pytest.approx(0.2) and coach.pull(0) == pytest.approx(0.5)
    assert coach.progress[0].stage == 0
    coach.update([record(0, True) for _ in range(10)], 2000)  # the latest 10 games: all done
    assert coach.progress[0].stage == 1 and coach.pull(0) == 1.0, "a new stage starts with the full pull"
    assert "passed stage 1 of 3" in coach.notices[0]
    coach.update([record(0, True) for _ in range(30)], 2500)  # games that started at the old stage
    assert coach.progress[0].games == 0
    coach.update([record(1, True) for _ in range(10)], 3000)
    coach.update([record(2, True) for _ in range(10)], 4000)
    assert coach.progress[0].stage == 2 and coach.progress[0].graduated
    assert coach.setter_scale(0) == 0.3 and coach.pull(0) == 0.0
    row = coach.columns()
    assert row["lesson_toucher_stage"] == 3 and row["lesson_toucher_success"] == 1.0
    saved = coach.state_dict()
    again = lessons.LessonCoach(config, [package], saved)
    assert again.progress[0].stage == 2 and again.progress[0].graduated
    assert len(again.progress[0].passed) == 3
    (root / "starts.toml").write_text(
        '[[stages]]\nstate_setters = [{ name = "kickoff" }]\n', encoding="utf-8"
    )
    changed = checked(specialist.load(str(root), tmp_path), [0.5], [0.8])
    fresh = lessons.LessonCoach(config, [changed], saved)
    assert fresh.progress[0].stage == 0 and not fresh.progress[0].graduated, "another package starts again"


def test_few_lucky_games_keep_the_pull_and_targets_stay_reachable(tmp_path: Path) -> None:
    """A target is never above 100%, a few games right after a stage was passed do not
    switch the copying off, and rebuilt games start where the coach is."""
    package = checked(specialist.load(str(make_package(tmp_path)), tmp_path), [0.9], [0.95])
    config = settings(
        f"[[lessons]]\nspecialist = '{package.folder}'\nmin_games = 200\ngraduate_at = 1.2\n"
        "after_graduating = 0.4\n",
        tmp_path,
    )
    coach = lessons.LessonCoach(config, [package])
    assert coach.target(0) == 1.0, "1.2 x 95% is capped at 100%"
    coach.update([record(0, True) for _ in range(3)], 100)
    assert coach.rate(0) == 1.0 and coach.pull(0) == pytest.approx(1 - 3 / 50), "counted over 200 / 4 games"
    coach.progress[0].stage, coach.progress[0].graduated = 1, True
    games, _ = lessons.core_lessons(config, [package], coach)
    assert (games[0]["stage"], games[0]["share_scale"]) == (1, 0.4)
    fresh, _ = lessons.core_lessons(config, [package])
    assert (fresh[0]["stage"], fresh[0]["share_scale"]) == (0, 1.0)


def real(stage: int, success: bool, lesson: int = 0) -> SimpleNamespace:
    """A lesson game played with real opponents (lesson real_opponents)."""
    return SimpleNamespace(**vars(record(stage, success, lesson)), real_opponents=True)


class _Envs:
    def __init__(self) -> None:
        self.real: dict[int, float] = {}

    def set_lesson_stage(self, lesson: int, stage: int) -> None:
        pass

    def set_setter_scale(self, index: int, scale: float) -> None:
        pass

    def set_lesson_real_opponents(self, lesson: int, share: float) -> None:
        self.real[lesson] = share


def test_the_pull_keeps_its_floor_until_the_target_is_reached(tmp_path: Path) -> None:
    """Just below a stage's target the pull is pull_floor of full strength, not almost nothing; at the
    target it is 0; with pull_floor 0 it fades all the way, as before."""
    package = checked(specialist.load(str(make_package(tmp_path)), tmp_path), [0.9], [0.8])
    for floor, near in ((0.5, 0.5), (0.0, 1 - 0.36 / 0.4)):
        config = settings(
            f"[[lessons]]\nspecialist = '{package.folder}'\nmin_games = 100\ngraduate_at = 0.5\n"
            f"pull = 2\npull_floor = {floor}\n",
            tmp_path,
        )
        coach = lessons.LessonCoach(config, [package])
        assert coach.target(0) == pytest.approx(0.4)
        coach.update([record(0, k < 36) for k in range(100)], 100)  # 36%, just below the 40% target
        assert coach.progress[0].stage == 0 and coach.pull(0) == pytest.approx(2 * near)
        fresh = lessons.LessonCoach(config, [package])
        fresh.update([record(0, True) for _ in range(30)], 100)  # at the target, before min_games games
        assert fresh.progress[0].stage == 0 and fresh.pull(0) == 0.0
        coach.progress[0].graduated = True  # the floor is there to pass stages: none once graduated
        assert coach.pull(0) == pytest.approx(2 * (1 - 0.36 / 0.4))


def test_the_check_is_tied_to_every_snapshot_file_a_stage_reads(tmp_path: Path) -> None:
    from nitro import _core

    row = [0.0] * 41
    row[2], row[12], row[13] = 17.0, 1.0, 1.0
    csv = ",".join(_core.SNAPSHOT_COLUMNS) + "\n" + ",".join(str(v) for v in row) + "\n"
    root = make_package(
        tmp_path, **{"moves/a.csv": csv, "starts.toml": '[[stages]]\nsnapshots = "moves/a.csv"\n'}
    )
    assert checked(specialist.load(str(root), tmp_path), [0.5]).check is not None
    (root / "moves" / "a.csv").write_text(csv + ",".join(str(v) for v in row) + "\n", encoding="utf-8")
    assert specialist.load(str(root), tmp_path).check is None, "the moments changed: check again"


def test_lessons_take_their_share_of_all_games(tmp_path: Path) -> None:
    root = make_package(tmp_path)
    checked(specialist.load(str(root), tmp_path), [0.5])
    config = settings(
        f'[[state_setters]]\nname = "kickoff"\nweight = 3\n[[state_setters]]\nname = "random"\nweight = 1\n'
        f"[[lessons]]\nspecialist = '{root}'\nshare = 0.2\nreward_weight = 2\n",
        tmp_path,
    )
    sent = json.loads(core_settings(config))
    weights = [s["weight"] for s in sent["state_setters"]]
    assert sent["state_setters"][-1]["kind"] == {"name": "lesson", "lesson": 0}
    assert weights[-1] / sum(weights) == pytest.approx(0.2)
    lesson = sent["lessons"][0]
    assert lesson["rewards"][0]["weight"] == 6.0 and lesson["rewards"][0]["zero_sum"] is None
    assert lesson["success"]["kind"] == {"name": "touch_ball"} and lesson["max_seconds"] == 3.0
    unchecked = make_package(tmp_path, "other")
    with pytest.raises(specialist.PackageError, match="must be checked"):
        core_settings(settings(f"[[lessons]]\nspecialist = '{unchecked}'\n", tmp_path))
    big = settings(f"[env]\nteam_size = 1\nopponents = false\n[[lessons]]\nspecialist = '{root}'\n", tmp_path)
    core_settings(big)  # a lone specialist fits a lone bot
    duo = make_package(tmp_path, "duo", SPECIALIST_SETTINGS.replace("team_size = 1", "team_size = 2"))
    checked(specialist.load(str(duo), tmp_path), [0.5])
    with pytest.raises(specialist.PackageError, match="smaller"):
        core_settings(settings(f"[[lessons]]\nspecialist = '{duo}'\n", tmp_path))


# ---------- the copy loss ----------

OBS, ACTIONS, STEPS, AGENTS = 6, 90, 8, 4


def learner(**ppo: object) -> tuple[Learner, ActorCritic]:
    torch.manual_seed(3)
    model = ActorCritic(OBS, ACTIONS, ModelConfig(policy=(32,), value=(16,)))
    config = PPOConfig(epochs=4, minibatches=2, entropy=0.0, policy_lr=0.01, **ppo)  # type: ignore[arg-type]
    return Learner(model, config, gamma=0.9, device=CPU, fp16=False), model


def quiet_rollout(model: ActorCritic) -> Rollout:
    """Experience with no reward at all, so only the copy loss moves the policy."""
    generator = torch.Generator().manual_seed(5)
    r = Rollout.allocate(STEPS, AGENTS, OBS, ACTIONS, CPU)
    r.obs.copy_(torch.randn(STEPS, AGENTS, OBS, generator=generator))
    r.mask.fill_(True)
    with torch.no_grad():
        logits, values = model(r.obs)
    log_probs = masked_log_probs(logits, r.mask)
    r.actions.copy_(log_probs.argmax(-1))
    r.log_probs.copy_(log_probs.gather(2, r.actions[..., None]).squeeze(-1))
    r.values.copy_(values)
    return r


def targets(pull: float) -> lessons.LessonTargets:
    """Agent 1's rows at every step are lesson rows; the specialist always chooses action 7, and action 8 is
    not allowed to it."""
    step = torch.arange(STEPS)
    logits = torch.zeros(STEPS, specialist.BASE_ACTIONS)
    logits[:, 7] = 6.0
    allowed = torch.ones_like(logits, dtype=torch.bool)
    allowed[:, 8] = False
    return lessons.LessonTargets(
        step=step,
        agent=torch.ones_like(step),
        lesson=torch.zeros_like(step),
        log_probs=masked_log_probs(logits, allowed),
        pulls=torch.tensor([pull]),
    )


def test_the_copy_loss_pulls_the_lesson_rows_toward_the_specialist() -> None:
    def kl_after(pull: float) -> tuple[float, float]:
        learn, model = learner()
        r = quiet_rollout(model)
        lesson = targets(pull)
        stats = learn.learn(r, lessons=lesson)
        with torch.no_grad():
            mine = masked_log_probs(model.logits(r.obs[:, 1]), r.mask[:, 1])
        return stats.copy_kl[0], float(masked_kl(lesson.log_probs, mine, lesson.log_probs.isfinite()).mean())

    before, still = kl_after(0.0)
    measured, pulled = kl_after(5.0)
    assert measured == pytest.approx(before), "copy_kl is measured before the update"
    assert pulled < 0.8 * still, (pulled, still)


def capped(pull: float, cap: float | None) -> lessons.LessonTargets:
    plain = targets(pull)
    return dataclasses.replace(plain, caps=None if cap is None else torch.tensor([cap]))


def test_a_capped_lesson_adds_at_most_its_cap_times_the_steps_own_gradient() -> None:
    """The copying's gradient on the policy (and any shared trunk) is scaled down to pull_cap times the
    step's own; uncapped it is added whole, as before the cap."""
    for cap in (None, 0.5):
        learn, model = learner()
        r = quiet_rollout(model)
        n = STEPS * AGENTS
        obs, mask = r.obs.reshape(n, OBS), r.mask.reshape(n, ACTIONS)
        lesson = capped(100.0, cap)
        teach = learn._lesson_rows(lesson, None, AGENTS, n)
        assert teach is not None
        chosen = (teach >= 0).nonzero().squeeze(1)
        learn.optimizer.zero_grad(set_to_none=True)
        (model.logits(obs).pow(2).mean() * 1e-3).backward()  # the step's own gradient, small
        params = learn.groups["policy"]
        own = [p.grad.clone() for p in params if p.grad is not None]
        size = float(torch.sqrt(sum(g.pow(2).sum() for g in own)))
        present, factor = learn._add_copying(obs[chosen], mask[chosen], teach[chosen], lesson)
        added = float(torch.sqrt(sum((p.grad - g).pow(2).sum() for p, g in zip(params, own, strict=True))))
        assert bool(present[0])
        if cap is None:
            assert float(factor[0]) == 1.0 and added > 10 * size, (added, size)
        else:
            assert 0 < float(factor[0]) < 1 and added == pytest.approx(cap * size, rel=1e-3), (added, size)


def test_fp32_copying_is_the_capped_gradient_of_the_plain_copy_loss() -> None:
    """In FP32 the gradient added is the capped gradient of the plain copy loss."""
    learn, model = learner()
    lesson = capped(100.0, 0.5)
    r = quiet_rollout(model)
    n = STEPS * AGENTS
    obs, mask = r.obs.reshape(n, OBS), r.mask.reshape(n, ACTIONS)
    teach = learn._lesson_rows(lesson, None, AGENTS, n)
    assert teach is not None
    chosen = (teach >= 0).nonzero().squeeze(1)
    learn.optimizer.zero_grad(set_to_none=True)
    (model.logits(obs).pow(2).mean() * 1e-3).backward()
    params = [p for name in ("shared", "policy") for p in learn.groups.get(name, [])]
    own = [p.grad.clone() if p.grad is not None else None for p in params]
    # The gradient of scaler.scale(pull x mean KL), scaled by min(1, cap x own / its size).
    log_probs = masked_log_probs(model.logits(obs[chosen]), mask[chosen])
    theirs = lesson.log_probs[teach[chosen]]
    kl = masked_kl(theirs, log_probs[:, : theirs.shape[1]], theirs.isfinite())
    loss = lesson.pulls[0] * kl.sum() / max(kl.numel(), 1)
    grads = torch.autograd.grad(learn.scaler.scale(loss), params, allow_unused=True)
    zero = torch.zeros(())
    own_size = torch.sqrt(sum((g.float().pow(2).sum() for g in own if g is not None), zero))
    size = torch.sqrt(sum((g.float().pow(2).sum() for g in grads if g is not None), zero))
    factor = (lesson.caps[0] * own_size / size).clamp(max=1.0)
    expected = [
        None if g is None else (o if o is not None else 0) + g * factor
        for g, o in zip(grads, own, strict=True)
    ]
    learn._add_copying(obs[chosen], mask[chosen], teach[chosen], lesson)
    for p, e in zip(params, expected, strict=True):
        if e is not None:
            assert torch.allclose(p.grad, e, rtol=1e-5, atol=1e-8)


def test_a_capped_lesson_moves_the_other_rows_far_less_than_an_uncapped_one() -> None:
    """A pull far too strong (as a lesson's first updates, when the bot chooses nothing like the
    specialist) moved the rows that are not lesson rows a long way; the cap keeps that to the size of the
    bot's own learning."""

    def change(pull: float, cap: float | None) -> float:
        learn, model = learner()
        r = quiet_rollout(model)
        r.rewards.copy_(torch.randn(r.rewards.shape, generator=torch.Generator().manual_seed(9)))
        before = masked_log_probs(model.logits(r.obs[:, 0]), r.mask[:, 0]).detach()
        learn.learn(r, lessons=capped(pull, cap))
        with torch.no_grad():
            after = masked_log_probs(model.logits(r.obs[:, 0]), r.mask[:, 0])
        return float(masked_kl(before, after, r.mask[:, 0]).mean())

    own, free, kept = change(0.0, None), change(100.0, None), change(100.0, 1.0)
    # Measured: 0.008 by the bot's own learning, 0.066 uncapped (gradient clipping bounds it here), 0.023.
    assert kept < 0.5 * free and kept < 4 * own, (own, kept, free)


def test_lesson_rows_land_on_their_samples_among_the_driven_cars_and_never_on_mirror_images() -> None:
    learn, _ = learner()
    lesson = targets(1.0)
    flat = learn._lesson_rows(lesson, None, AGENTS, STEPS * AGENTS)
    assert flat is not None
    assert [int(i) for i in (flat >= 0).nonzero().squeeze(1)] == [t * AGENTS + 1 for t in range(STEPS)]
    rows = torch.tensor([False, True, False, True])  # self-play: agents 1 and 3 are the learner's
    driven = learn._lesson_rows(lesson, rows, 2, STEPS * 2)
    assert driven is not None
    assert [int(i) for i in (driven >= 0).nonzero().squeeze(1)] == [t * 2 for t in range(STEPS)]
    rows = torch.tensor([True, False, True, True])
    assert learn._lesson_rows(lesson, rows, 3, STEPS * 3).max() == -1, "an undriven car's rows are dropped"
    assert learn._lesson_rows(None, None, AGENTS, STEPS * AGENTS) is None


def with_dummies(lesson: lessons.LessonTargets, agent: int) -> lessons.LessonTargets:
    step = torch.arange(STEPS)
    return dataclasses.replace(lesson, dummy_step=step, dummy_agent=torch.full_like(step, agent))


def test_a_dummy_players_rows_are_left_out_of_the_update() -> None:
    """Agent 2 was a lesson game's dummy player at every step, so its rows (whose recorded actions
    were not the ones taken) are not learned from: the update equals one on the rollout without them."""
    learn, _ = learner()
    lesson = with_dummies(targets(1.0), 2)
    played = learn._played_rows(lesson, None, AGENTS, STEPS * AGENTS)
    assert played is not None
    assert [int(i) for i in played] == [t * AGENTS + a for t in range(STEPS) for a in (0, 1, 3)]
    rows = torch.tensor([False, True, True, True])  # self-play: agents 1-3 are the learner's
    driven = learn._played_rows(lesson, rows, 3, STEPS * 3)
    assert driven is not None
    assert [int(i) for i in driven] == [t * 3 + a for t in range(STEPS) for a in (0, 2)]
    assert learn._played_rows(targets(1.0), None, AGENTS, STEPS * AGENTS) is None, "no dummies: none left out"

    def after(lesson: lessons.LessonTargets, scramble: bool) -> torch.Tensor:
        learn, model = learner()
        r = quiet_rollout(model)
        r.rewards.copy_(torch.randn(r.rewards.shape, generator=torch.Generator().manual_seed(4)))
        if scramble:  # the action recorded for the dummy, which it never took, changes nothing
            r.actions[:, 2] = 7
            r.log_probs[:, 2] = -1.0
        learn.learn(r, lessons=lesson)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    marked = with_dummies(targets(0.0), 2)
    assert torch.allclose(after(marked, False), after(marked, True), atol=1e-6)
    assert not torch.allclose(after(targets(0.0), False), after(targets(0.0), True), atol=1e-6)


def test_a_lesson_scaled_apart_leaves_the_bots_own_samples_their_own_scale() -> None:
    """With scale_apart a lesson's samples are standardised among themselves, so its rewards, often far
    larger than the bot's, do not shrink the bot's own samples' advantages; without, all together."""
    from nitro.learner import _standardised

    generator = torch.Generator().manual_seed(3)
    own, lesson_rows = torch.randn(200, generator=generator), 40 * torch.randn(8, generator=generator) + 30
    advantages = torch.cat([own, lesson_rows])
    group = torch.cat([torch.zeros(200, dtype=torch.int64), torch.ones(8, dtype=torch.int64)])
    apart = _standardised(advantages, (group, 1))
    assert torch.allclose(apart[:200], (own - own.mean()) / (own.std() + 1e-8), atol=1e-5)
    assert float(apart[200:].mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(apart[200:].std()) == pytest.approx(1.0, abs=1e-4)
    together = _standardised(advantages, None)
    assert float(together[:200].std()) < 0.3, "scaled together, the lesson's spread shrinks the bot's own"
    single = _standardised(torch.tensor([1.0, 2.0, 3.0, 50.0]), (torch.tensor([0, 0, 0, 1]), 1))
    assert float(single[3]) == 0.0, "a lone lesson sample has nothing to be compared with"

    learn, model = learner()
    lesson = dataclasses.replace(targets(1.0), apart=torch.tensor([True]))
    teach = learn._lesson_rows(lesson, None, AGENTS, STEPS * AGENTS)
    groups = learn._advantage_groups(lesson, teach)
    assert groups is not None
    assert [int(g) for g in groups] == [int(a == 1) for _ in range(STEPS) for a in range(AGENTS)]
    assert learn._advantage_groups(targets(1.0), teach) is None, "not apart: as before"
    r = quiet_rollout(model)
    r.rewards[:, 1] += 50.0  # the lesson's large rewards
    learn.learn(r, lessons=lesson)
    assert all(bool(p.isfinite().all()) for p in model.parameters())


def test_the_teachers_keep_a_dummys_rows_apart_from_the_learning_cars() -> None:
    """The core marks a dummy player's rows with -(1 + lesson); they are kept to be left out, never
    as lesson rows the specialist is asked about."""
    from nitro.envs import GroupTensors

    teachers = lessons.Teachers([], [], CPU, False)
    teachers.start()
    tensors = GroupTensors.allocate(
        4, OBS, ACTIONS, pin_memory=False, lesson_obs_size=OBS, lesson_actions=specialist.BASE_ACTIONS
    )
    tensors.lesson.copy_(torch.tensor([1, -1, -1, 0], dtype=torch.int32))
    teachers.record(3, 10, tensors)
    rows = teachers.rows
    assert rows.agents.kept.tolist() == [10]
    assert rows.dummy_agents.kept.tolist() == [11, 12]
    assert rows.dummy_steps.kept.tolist() == [3, 3]


# ---------- the Lessons tab ----------


def test_the_lessons_tab_writes_lesson_blocks_and_keeps_comments() -> None:
    text = '# my bot\n[env]\ntick_skip = 8\n\n[[lessons]]\nspecialist = "a"  # the flick\nshare = 0.1\n'
    before = lesson_tab.read(text)
    assert before[0]["specialist"] == "a" and before[0]["share"] == 0.1 and before[0]["pull"] == 1.0
    changed = dict(before[0], share="0.3")
    added = lesson_tab.view({"specialist": "b", "pull": 2})
    entries = [{"from": 0, "view": changed}, {"from": None, "view": added}]
    out = lesson_tab.written(text, entries)
    assert "# the flick" in out and "# my bot" in out
    assert [v["share"] for v in lesson_tab.read(out)] == [0.3, 0.2]
    assert lesson_tab.read(out)[1]["pull"] == 2
    assert lesson_tab.changes(before, entries) == ["lesson a: share 0.1 -> 0.3", "lesson b: added"]
    assert lesson_tab.changes(before, []) == ["lesson a: removed"]
    settings(out, ROOT)  # the result loads


# ---------- a whole round, in the simulator ----------


# (device, precision): the eager CPU path and both CUDA-graph paths, as tests/test_training_runs.py.
PATHS = [
    pytest.param("cpu", "fp32", id="cpu-fp32"),
    pytest.param("cuda", "fp32", id="cuda-fp32", marks=NEEDS_GPU),
    pytest.param("cuda", "fp16", id="cuda-fp16", marks=NEEDS_GPU),
]


@NEEDS_MESHES
@pytest.mark.parametrize(("device", "precision"), PATHS)
def test_package_check_teach_save_and_resume(tmp_path: Path, device: str, precision: str) -> None:
    from nitro.runs import RunFolder
    from nitro.training import TrainingRun

    def written(text: str, name: str) -> NitroConfig:
        file = tmp_path / f"{name}.toml"
        file.write_text(text, encoding="utf-8")
        config = parse_toml(text, NitroConfig, file=file, base_dir=tmp_path)
        return dataclasses.replace(config, paths=dataclasses.replace(config.paths, collision_meshes=MESHES))

    small = "[env]\nnum_arenas = 4\nthreads = 2\n[ppo]\nsteps_per_iteration = 320\nminibatches = 2\n"
    spec_text = SPECIALIST_SETTINGS.replace("[env]\n", "[env]\nnum_arenas = 4\nthreads = 2\n") + (
        "[ppo]\nsteps_per_iteration = 320\nminibatches = 2\n"
    )
    folder = RunFolder.create(tmp_path / "runs", "toucher", _file(tmp_path, spec_text))
    first = TrainingRun(written(spec_text, "spec"), folder)
    first.iteration()
    first.checkpoint(continue_after=False)
    first.metrics.close()
    packs = tmp_path / "specialists"
    root = specialist.package_run(
        folder.root, "toucher", success='{ name = "touch_ball" }', min_pay=0.5, max_seconds=2.0, folder=packs
    )
    assert sorted(p.name for p in root.iterdir()) == ["policy.pt", "settings.toml", "specialist.toml"]
    package = specialist.load(str(root), packs)
    report = lessons.check(package, games=20, arenas=8, meshes=MESHES)
    assert report["stages"][0]["games"] >= 20 and (root / specialist.ATTEMPTS).is_file()
    package = specialist.load(str(root), packs)
    assert package.check is not None
    student_text = (
        f'[run]\ndevice = "{device}"\nprecision = "{precision}"\n'
        + small
        + f"[[lessons]]\nspecialist = '{root}'\nshare = 0.5\nmin_games = 10\n"
    )
    student = RunFolder.create(tmp_path / "runs", "student", _file(tmp_path, student_text, "student.toml"))
    config = written(student_text, "student")
    run = TrainingRun(config, student)
    assert run.coach is not None
    rows = [run.iteration() for _ in range(2)]
    assert all(math.isfinite(float(row["entropy"])) for row in rows)
    assert {"lesson_toucher_stage", "lesson_toucher_pull", "lesson_toucher_copy_kl"} <= set(rows[-1])
    assert "lesson_toucher_pull_scale" in rows[-1], "the cap's factor"
    assert run.coach is not None and all(lesson["copy_kl_is_kl"] for lesson in run.coach.report(0)["lessons"])
    assert sum(int(row["lesson_toucher_games"]) for row in rows) > 0, "lesson games were played"
    assert (student.root / specialist.PROGRESS).is_file()
    run.checkpoint()
    state = student.load_latest()
    assert state is not None and "toucher" in state["lessons"]
    straight = run.iteration()  # the run that never stopped
    run.metrics.close()
    resumed = TrainingRun(config, student, state)
    assert resumed.coach is not None and resumed.coach.progress[0].stage == run.coach.progress[0].stage  # type: ignore[union-attr]
    games = resumed.lesson_games()
    assert games is not None and games[0][0]["stage"] == resumed.coach.progress[0].stage  # type: ignore[union-attr]
    again = resumed.iteration()
    resumed.metrics.close()
    if device == "cpu":  # the teachers' networks drew from the save's random numbers
        assert again["reward_per_step"] == straight["reward_per_step"], "the same games"
        weights = resumed.model.state_dict()
        assert all(torch.equal(w, weights[name]) for name, w in run.model.state_dict().items())
    from nitro.training import build

    alone = build(config)  # as nitro ab does: no coach, but the lesson games still have their specialist
    assert alone.trainer.teachers is not None and len(alone.trainer.teachers.networks) == 1


def _file(folder: Path, text: str, name: str = "spec.toml") -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_snapshots_start_travels_with_the_package_and_ties_the_check(tmp_path: Path) -> None:
    """A specialist trained from a `snapshots` start packaging copies its CSV to the same place beside
    the package's settings, the check is tied to it, and a file outside the package is refused."""
    from nitro import _core

    row = [0.0] * 41
    row[2], row[12], row[13] = 17.0, 1.0, 1.0
    csv = ",".join(_core.SNAPSHOT_COLUMNS) + "\n" + ",".join(str(v) for v in row) + "\n"
    text = SPECIALIST_SETTINGS.split("[[state_setters]]")[0] + '[[state_setters]]\nname = "snapshots"\n'
    (tmp_path / "starts").mkdir()
    (tmp_path / "starts" / "m.csv").write_text(csv, encoding="utf-8")
    config = settings(text + 'file = "starts/m.csv"\n', tmp_path)
    assert specialist._snapshot_files(config, tmp_path) == [
        (tmp_path / "starts" / "m.csv", Path("starts/m.csv"))
    ]
    with pytest.raises(specialist.PackageError, match="cannot carry it"):
        specialist._snapshot_files(config, tmp_path / "elsewhere")
    packs = tmp_path / "packs"
    root = make_package(packs, **{"starts/m.csv": csv, "settings.toml": text + 'file = "starts/m.csv"\n'})
    assert checked(specialist.load(str(root), packs), [0.5]).check is not None
    (root / "starts" / "m.csv").write_text(csv + ",".join(str(v) for v in row) + "\n", encoding="utf-8")
    assert specialist.load(str(root), packs).check is None, "the moments changed: check again"
    outside = make_package(
        packs, "far", **{"settings.toml": text + f"file = '{tmp_path / 'starts' / 'm.csv'}'\n"}
    )
    with pytest.raises(specialist.PackageError, match="outside the package"):
        specialist.load(str(outside), packs)


def test_a_stage_whose_success_stops_rising_is_called_stuck_once_per_period(tmp_path: Path) -> None:
    """A lesson that sits at one stage for billions of steps is called stuck, once per period."""
    root = make_package(tmp_path)
    package = checked(specialist.load(str(root), tmp_path), [0.8], [0.8])
    config = settings(f"[[lessons]]\nspecialist = '{root}'\nmin_games = 10\n", tmp_path)
    coach = lessons.LessonCoach(config, [package])
    step = lessons.STALL_STEPS // 4
    for i in range(4):  # rising: no notice
        coach.update([record(0, k < 2 + i) for k in range(10)], (i + 1) * step)
    assert not coach.notices
    for i in range(4, 9):  # flat at 50% for STALL_STEPS
        coach.update([record(0, k < 5) for k in range(10)], (i + 1) * step)
    stuck = [n for n in coach.notices if "has not passed" in n]
    assert len(stuck) == 1 and "a stronger pull" in stuck[0] and "success 50%" in stuck[0]
    coach.update([record(0, k < 5) for k in range(10)], 10 * step)
    assert len([n for n in coach.notices if "has not passed" in n]) == 1, "not repeated within a period"
    saved = coach.state_dict()
    assert lessons.LessonCoach(config, [package], saved).progress[0].since == coach.progress[0].since


def test_a_stuck_stage_is_still_called_stuck_when_the_run_resumes_in_between(tmp_path: Path) -> None:
    """The stuck clock (the best rate and when) is kept in the save, so a run stopped and resumed more
    often than STALL_STEPS still hears that a stage stopped rising; and a resume does not repeat a notice."""
    root = make_package(tmp_path)
    package = checked(specialist.load(str(root), tmp_path), [0.8], [0.8])
    config = settings(f"[[lessons]]\nspecialist = '{root}'\nmin_games = 10\n", tmp_path)
    coach = lessons.LessonCoach(config, [package])
    step = lessons.STALL_STEPS // 4
    seen: list[str] = []
    for i in range(7):  # flat at 50% for longer than STALL_STEPS, resumed after every iteration
        coach.update([record(0, k < 5) for k in range(10)], (i + 1) * step)
        seen += coach.notices
        coach = lessons.LessonCoach(config, [package], coach.state_dict())
    stuck = [n for n in seen if "has not passed" in n]
    assert len(stuck) == 1 and "success 50%" in stuck[0], "called stuck once, not again within a period"


def test_a_graduated_lesson_reopens_when_the_bot_loses_the_move_only_if_asked(tmp_path: Path) -> None:
    """Teaching one move can make a bot forget another; reopen_below brings the lesson back."""
    root = make_package(tmp_path)
    package = checked(specialist.load(str(root), tmp_path), [0.8], [0.8])
    for reopen, expect_open in ((0.0, False), (0.6, True)):
        config = settings(
            f"[[lessons]]\nspecialist = '{root}'\nmin_games = 10\nreopen_below = {reopen}\n", tmp_path
        )
        coach = lessons.LessonCoach(config, [package])
        graduate(coach)
        assert coach.progress[0].graduated and coach.setter_scale(0) == 0.25
        last = coach.progress[0].stage
        coach.update([record(last, k < 3) for k in range(10)], 2000)  # 30%, under 0.6 x the 64% target
        assert coach.progress[0].graduated is not expect_open
        if expect_open:
            assert coach.setter_scale(0) == 1.0 and coach.pull(0) == 1.0
            assert any("open again" in n and "30%" in n for n in coach.notices)
            coach.update([record(last, True) for _ in range(10)], 3000)
            assert coach.progress[0].graduated, "passes the last stage once more"


def graduate(coach: lessons.LessonCoach) -> None:
    """Passes every stage of the first lesson with perfect games."""
    step = 1000
    while not coach.progress[0].graduated:
        coach.update([record(coach.progress[0].stage, True) for _ in range(10)], step)
        step += 1000


def test_the_lessons_tab_in_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Lessons tab of a bot's page: a lesson is added from a specialist, shown as a row with its settings
    and the specialist's facts, counted as a waiting change, and written by Apply."""
    from browser import open_bot, open_chromium, open_practice, playwright_or_skip
    from nitro.dashboard.app import page

    sync_api = playwright_or_skip()
    monkeypatch.setattr(specialist, "FOLDER", tmp_path / "specialists")
    monkeypatch.setattr(specialist, "SHIPPED", tmp_path / "shipped")
    package = specialist.load(str(make_package(tmp_path / "specialists")), tmp_path / "specialists")
    checked(package, [0.5] * len(package.stages))
    runs = tmp_path / "runs"
    folder = RunFolder.create(runs, "learner", ROOT / "configs" / "presets" / "1v1_starter.toml")
    api = Api(ROOT, runs)
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = open_chromium(p)
        try:
            tab = browser.new_page(viewport={"width": 1440, "height": 920})
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.expose_function("__py", lambda method, args: getattr(api, method)(*args))
            tab.add_init_script(
                "window.__testApi = new Proxy({}, {get: (t, m) => (...a) => window.__py(m, a)});"
            )
            tab.goto("about:blank")
            tab.set_content(page(api))
            open_bot(tab, "learner")
            open_practice(tab, "lessons")
            tab.wait_for_selector("#ls-list >> text=No lessons")
            assert "Where the lessons stand" in tab.text_content("#ls-aside")
            tab.select_option("#ls-add", "toucher")
            tab.wait_for_selector("[data-lesson='0'] .badge.new")
            row = tab.text_content("[data-lesson='0']")
            assert "Touch" in row and "toucher" in row and "Recommended rewards" in row
            assert tab.input_value("#ls-0-pull_cap") == "0.1" and tab.is_checked("#ls-0-dummy_players")
            tab.wait_for_selector("#practice [data-tab=lessons] .count")
            tab.wait_for_selector("#pending:not([hidden])")
            tab.click("#pending [data-act=review]")
            assert "Lesson" in tab.text_content("#pending") and "Lessons tab" in tab.text_content("#pending")
            tab.fill("#ls-0-share", "0.3")
            tab.dispatch_event("#ls-0-share", "change")
            tab.wait_for_selector("[data-lesson='0'] .sharechip >> text=30%")
            tab.click("#pending [data-act=apply]")
            tab.click("[data-act=apply-go]")
            tab.wait_for_selector("#pending", state="hidden")
            written = folder.load_settings().lessons
            assert [(lesson.specialist, lesson.share) for lesson in written] == [("toucher", 0.3)]
            open_practice(tab, "lessons")
            tab.wait_for_selector("[data-lesson='0']")
            assert tab.locator("[data-lesson='0'] .badge.new").count() == 0, "applied: the file's own now"
        finally:
            browser.close()
    assert errors == []
