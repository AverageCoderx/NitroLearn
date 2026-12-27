"""The local ladder's ratings, pairing and file, with synthetic players of known strength; and its matches in
the simulator."""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from nitro import ladder as ld
from nitro.cli import main
from nitro.config.schema import NitroConfig
from nitro.dashboard import bots
from nitro.eval import DifferentGames, EvalError, MatchResult, Side, load_side, meet, play
from nitro.runs import RunFolder, fixed_settings
from nitro.strength import expected

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "ladder"))
import ladder_check

from test_gauntlet import _bot


def _save(name: str, run: str = "", steps: int = 1, size: int = 1, saved: int = 0) -> ld.Entry:
    return ld.Entry(name, "save", run=run or name, steps=steps, team_size=size, saved=saved)


def _ladder(*names: str) -> ld.Ladder:
    lad = ld.Ladder()
    for n in names:
        lad.add(_save(n))
    return lad


def _with_chaser(*names: str) -> ld.Ladder:
    lad = _ladder(*names)
    lad.put(ld.scripted_entry("chaser"))
    return lad


def _made_up(truth: dict[str, float], seed: int = 0) -> ld.Play:
    """Matches between players whose true ratings are `truth`."""
    rng = random.Random(seed)

    def play_one(a: ld.Entry, b: ld.Entry, games: int, _seed: int) -> tuple[int, int, int]:
        won = sum(rng.random() < expected(truth[a.name], truth[b.name]) for _ in range(games))
        return won, games - won, 0

    return play_one


# --- ratings ----------------------------------------------------------------------------------------


def test_the_ratings_pass_their_rule_on_made_up_players() -> None:
    lines = ladder_check.check(ladders=200)
    assert lines[-1] == "verdict: PASS", "\n".join(lines)


def test_one_play_everyone_round_passes_its_rule_on_made_up_players() -> None:
    """Also for a new bot beside a strong one, where a margin that spans the gap was right too seldom, for one
    that trained on, and for bots that cannot meet."""
    lines = ladder_check.check_everyone()
    verdicts = [line for line in lines if line.startswith("verdict: ")]
    assert verdicts == ["verdict: PASS"] * 6, "\n".join(lines)


def test_two_players_match_the_strength_scale() -> None:
    lad = _ladder("a", "b")
    lad.matches.append(ld.Match("a", "b", won=90, lost=9, draws=3, seed=1))
    s = {x.name: x for x in ld.fit(lad)}
    assert s["a"].rating == 0 and s["a"].low == 0 and s["a"].variance == 0
    # with half a goal added each way, b took 9.5 of 100: r = -400 log10(90.5 / 9.5)
    assert s["b"].rating == pytest.approx(-400 * math.log10(90.5 / 9.5), abs=0.2)
    assert s["b"].low < s["b"].rating < s["b"].high
    assert s["a"].games == s["b"].games == 99


def test_scripted_chaser_is_the_anchor_and_unlinked_entries_have_no_rating() -> None:
    lad = _with_chaser("bot", "lonely")
    lad.matches.append(ld.Match("bot", "chaser", 70, 30, 0, 1))
    assert lad.anchor() == "chaser"
    s = {x.name: x for x in ld.fit(lad)}
    assert s["chaser"].rating == 0 and s["bot"].rating is not None and s["bot"].rating > 0
    assert s["lonely"].rating is None
    assert ld.next_pair(lad) == ("lonely", "bot")  # the unrated one first, against the most played
    assert any("no rating yet" in line for line in ld.lines(lad))


def test_order_of_matches_and_colours_does_not_change_the_fit() -> None:
    one, two = _ladder("a", "b", "c"), _ladder("a", "b", "c")
    one.matches += [ld.Match("a", "b", 30, 20, 0, 1), ld.Match("b", "c", 25, 25, 0, 2)]
    two.matches += [ld.Match("c", "b", 25, 25, 0, 2), ld.Match("b", "a", 20, 30, 0, 1)]
    assert ld.fit(one) == ld.fit(two)


def test_bots_that_all_crush_the_chaser_keep_their_order_and_gaps() -> None:
    """The half goal added each way is shared out over an entry's opponents: added in full to every pair,
    eight bots that beat the chaser 100-0 were pulled toward it, and their range from it was always wrong."""
    truth = {"chaser": 0.0, **{f"b{i}": 1000.0 + 50 * i for i in range(8)}}
    inside, gaps = [], []
    for seed in range(40):
        lad = _with_chaser(*(n for n in truth if n != "chaser"))
        ld.play_everyone(lad, _made_up(truth, seed), 1, lad.names(), 100, seed)
        rated = ld.rate(lad)
        found = {s.name: s for s in rated.standings}
        for s in found.values():
            if s.name != "chaser":
                assert s.low is not None and s.high is not None
                inside.append(s.low <= truth[s.name] <= s.high)
        for a, b in itertools.pairwise(n for n in truth if n != "chaser"):
            gap = (found[b].rating or 0.0) - (found[a].rating or 0.0)
            sure = ld.ahead_chance(found[b], found[a], rated.covariance)
            assert sure is not None
            gaps.append(abs(gap - 50))
        assert rated.places["b7"].margin is not None and 20 < rated.places["b7"].margin < 60
        assert rated.places["chaser"].behind is not None, "how far below them is not known"
    assert sum(inside) / len(inside) >= 0.8, "with half a goal for every pair: 0"
    assert sum(gaps) / len(gaps) < 40


def test_a_margin_never_spans_a_gap_with_hardly_a_goal_across_it() -> None:
    """A new bot beside two strong ones: the two are compared with each other, the new one is told to be at
    least so far behind."""
    lad = _with_chaser("new", "strong", "stronger")
    lad.matches += [
        ld.Match("new", "chaser", 60, 40, 0, 1),
        ld.Match("strong", "chaser", 100, 0, 0, 2),
        ld.Match("stronger", "chaser", 99, 1, 0, 3),
        ld.Match("strong", "new", 98, 2, 0, 4),
        ld.Match("stronger", "new", 100, 0, 0, 5),
        ld.Match("stronger", "strong", 60, 40, 0, 6),
    ]
    rated = ld.rate(lad)
    top, near, new = rated.places["stronger"], rated.places["strong"], rated.places["new"]
    assert top.margin and near.margin and top.margin == pytest.approx(near.margin) and top.margin < 45
    assert new.margin is None and new.behind and new.of == "strong" and new.low is None
    assert [g[:2] for g in rated.gaps] == [("strong", "new")] and rated.gaps[0][2] == new.behind
    # 2 goals in 200 points: not more than 6.3 with 95% certainty, so at least about 600 points.
    assert 500 < new.behind < 700
    shown = "\n".join(ld.lines(lad))
    assert "at least" in shown and "behind strong" in shown and "too few goals to say how far" in shown

    lad.entries = [e for e in lad.entries if e.name != "stronger"]
    lad.matches = [m for m in lad.matches if "stronger" not in (m.a, m.b)]
    alone = ld.rate(lad).places
    assert alone["strong"].ahead and alone["strong"].of == "new" and alone["strong"].margin is None
    assert alone["new"].behind and alone["new"].of == "strong"


def _trained_on() -> tuple[ld.Ladder, ld.Saves]:
    """Two strong bots and two new ones; the older save of a strong one stands last above the gap."""
    lad = _with_chaser("best", "new", "newer")
    lad.put(_save("ace@1", "ace", 1, saved=10))
    for save, best in (("ace@1", 64), ("ace@2", 43)):
        lad.put(_save(save, "ace", int(save[-1]), saved=10 * int(save[-1])))
        lad.matches += [
            ld.Match("best", save, best, 100 - best, 0, 1),
            ld.Match("new", "newer", 60, 40, 0, 2),
            *(ld.Match(strong, new, 100, 0, 0, 3) for strong in (save, "best") for new in ("new", "newer")),
            *(ld.Match(strong, "chaser", 100, 0, 0, 4) for strong in (save, "best")),
            ld.Match("new", "chaser", 70, 30, 0, 5),
            ld.Match("newer", "chaser", 60, 40, 0, 6),
        ]
    return lad, {"best": {1: 0}, "new": {1: 0}, "newer": {1: 0}, "ace": {1: 10, 2: 20}}


def test_a_gap_is_told_also_when_the_save_at_its_edge_is_not_shown() -> None:
    """The page leaves older saves out unless asked: with one of them beside the gap, the gap was left out
    too, and four margins stood there as if the two sides could be compared."""
    lad, saves = _trained_on()
    every = ld.view(lad, saves)
    assert [r["name"] for r in every["rows"]] == ["ace@2", "best", "ace@1", "new", "newer", "chaser"]
    assert [g[:2] for g in every["gaps"]] == [["ace@1", "new"]]
    newest = ld.view(lad, saves, every_save=False)
    assert [r["name"] for r in newest["rows"]] == ["ace@2", "best", "new", "newer", "chaser"]
    ((upper, lower, least),) = newest["gaps"]
    assert (upper, lower) == ("best", "new") and least > every["gaps"][0][2] > 500
    assert all(r["margin"] for r in newest["rows"][:4])


def test_a_bot_is_only_compared_with_those_the_table_shows() -> None:
    lad, saves = _trained_on()
    lad.entries = [e for e in lad.entries if e.name not in ("best", "newer")]
    lad.matches = [m for m in lad.matches if not {"best", "newer"} & {m.a, m.b}]
    assert next(r["of"] for r in ld.view(lad, saves)["rows"] if r["name"] == "new").startswith("ace@")
    ace, new, _ = ld.view(lad, saves, every_save=False)["rows"]
    assert ace["margin"] is None and ace["ahead"] and ace["of"] == "new"
    assert new["margin"] is None and new["behind"] and new["of"] == "ace@2"

    lad = _with_chaser()  # the only bot, trained on: its range is from the chaser, not from its older save
    for steps, won in ((1, 80), (2, 88)):
        lad.add(_save(f"ace@{steps}", "ace", steps, saved=10 * steps))
        lad.matches.append(ld.Match(f"ace@{steps}", "chaser", won, 100 - won, 0, 1))
    row, s = ld.view(lad, saves, every_save=False)["rows"][0], ld.fit(lad)[0]
    assert row["name"] == s.name == "ace@2" and s.high is not None and s.rating is not None
    assert row["margin"] == pytest.approx(s.high - s.rating, abs=0.1)
    assert ld.view(lad, saves)["rows"][0]["margin"] < row["margin"], "with it in the table: between the two"


def test_two_sides_that_never_met_are_not_compared() -> None:
    """Two imported bots and two of your own, linked only through the chaser far below them: not even which
    side is better is sure."""
    lad = _with_chaser("import", "import2", "mine", "first")
    lad.matches += [
        ld.Match("import", "import2", 55, 45, 0, 1),
        ld.Match("mine", "first", 60, 40, 0, 2),
        *(ld.Match(n, "chaser", 100, 0, 0, 3) for n in ("import", "import2", "mine")),
        ld.Match("first", "chaser", 99, 1, 0, 4),
    ]
    view = ld.view(lad)
    sides = [r["name"] for r in view["rows"]]
    assert {*sides[:2]} == {"import", "import2"} and sides[4] == "chaser", sides
    assert view["gaps"][0] == [sides[1], sides[2], None] and all(r["margin"] for r in view["rows"][:4])
    assert not {(sides[1], sides[2])} & {(a, b) for a, b, _ in view["close"]}, "said once"
    assert "too few goals to say how far apart they are or which is better" in "\n".join(ld.lines(lad))


def test_bots_that_hardly_score_are_not_called_apart() -> None:
    """Untrained bots: both far behind the chaser, nothing told between the two."""
    lad = _with_chaser("one", "two")
    lad.matches += [
        ld.Match("one", "chaser", 1, 74, 25, 1),
        ld.Match("two", "chaser", 0, 74, 26, 2),
        ld.Match("one", "two", 0, 0, 100, 3),
    ]
    rated = ld.rate(lad)
    assert rated.places["one"].behind and rated.places["one"].of == "chaser"
    assert rated.places["two"].behind and rated.places["two"].of == "chaser"
    view = ld.view(lad)
    assert [c[:2] for c in view["close"]] == [["one", "two"]]
    assert [g[:2] for g in view["gaps"]] == [["chaser", "one"]]


def test_one_bot_alone_has_its_range_from_the_chaser() -> None:
    lad = _with_chaser("bot")
    lad.matches.append(ld.Match("bot", "chaser", 60, 40, 0, 1))
    place, s = ld.rate(lad).places["bot"], ld.fit(lad)[0]
    assert place.margin and s.high is not None and s.rating is not None
    assert place.margin == pytest.approx(s.high - s.rating, abs=0.1)


def test_a_hundred_entries_are_fitted_in_a_moment() -> None:
    """Twenty bots with five saves each took 1.7 s of processor time for one fit, before every match."""
    rng = random.Random(1)
    lad = _with_chaser(*(f"b{i}@{j}" for j in range(5) for i in range(20)))
    truth = {n: rng.uniform(300, 900) for n in lad.names()}
    truth["chaser"] = 0.0
    play_one = _made_up(truth)
    for j in range(5):
        for a, b in itertools.combinations(["chaser", *(f"b{i}@{j}" for i in range(20))], 2):
            won, lost, _ = play_one(lad.entry(a), lad.entry(b), 100, 0)
            lad.matches.append(ld.Match(a, b, won, lost, 0, 1))
    start = time.process_time()
    ld.rate(lad)
    assert time.process_time() - start < 1.0


# --- one table for each game size -------------------------------------------------------------------


def test_each_game_size_is_rated_on_its_own() -> None:
    lad = _with_chaser("one", "other")
    lad.add(_save("pair", size=2))
    lad.matches += [ld.Match("one", "chaser", 70, 30, 0, 1), ld.Match("one", "other", 55, 45, 0, 1)]
    assert lad.sizes() == [1, 2]
    before = ld.fit(lad.sized(1))
    lad.matches.append(ld.Match("pair", "chaser", 10, 90, 0, 1))
    assert ld.fit(lad.sized(1)) == before, "a 2v2 match changes no 1v1 rating"
    assert lad.sized(2).names() == ["chaser", "pair"] and len(lad.sized(2).matches) == 1
    assert ld.view(lad.sized(1))["matches"] == 2
    shown = ld.lines(lad)
    assert sum(line.startswith(("1v1: ", "2v2: ")) for line in shown) == 2
    lad.matches.append(ld.Match("chaser", "goalie", 5, 5, 0, 1))  # an older ladder's
    assert len(lad.sized(1).matches) == 2 and len(lad.sized(2).matches) == 1


# --- who is on it -------------------------------------------------------------------------------------


def test_a_save_joins_once_and_keeps_its_own_matches() -> None:
    lad = ld.Ladder()
    assert lad.put(_save("bot@1.23M", "bot", 1_230_000, saved=100)) == "bot@1.23M"
    assert lad.put(_save("bot@1.23M", "bot", 1_230_000, saved=101)) == "bot@1.23M", "the same save"
    assert lad.put(_save("bot@1.23M", "bot", 1_231_000, saved=200)) == "bot@1231000", "the short one is taken"
    # Another save of that name and step count: its bot was replaced, or trained again from an earlier one.
    assert lad.put(_save("bot@1.23M", "bot", 1_230_000, saved=900)) == "bot@1230000"
    assert lad.put(_save("bot@1.23M", "bot", 1_230_000, saved=1900)) == "bot@1230000 (2)"
    assert len(set(lad.names())) == len(lad.names()) == 4
    lad = ld.Ladder([_save("old", "bot", 5)])  # from a ladder that did not know when a save was made
    assert lad.put(_save("bot@5", "bot", 5, saved=70)) == "old" and lad.entry("old").saved == 70
    assert lad.put(_save("bot@5", "bot", 5, saved=700)) == "bot@5"
    chaser = lad.put(ld.scripted_entry("chaser", "mine"))
    assert chaser == "mine" == lad.put(ld.scripted_entry("chaser"))


def test_the_table_lists_each_bots_newest_save_that_is_there() -> None:
    lad = ld.Ladder(
        [
            ld.scripted_entry("chaser"),
            _save("a@1", "a", 1, saved=10),
            _save("a@2", "a", 2, saved=20),
            _save("b@5", "b", 5, saved=50),
            _save("c@9", "c", 9, saved=90),
            _save("d@3", "d", 3, saved=30),
            _save("old", "a/went-back/x", 8, saved=80),
        ]
    )

    def listed(saves: ld.Saves) -> list[str]:
        return [e.name for e in lad.newest(saves)]

    there = {"a": {1: 10, 2: 20}, "b": {5: 50}, "c": {9: 90}}
    assert listed(there) == ["chaser", "a@2", "b@5", "c@9"], "d was deleted; a's set-aside saves are no bot"
    assert listed({"a": {1: 10}, "b": {5: 50}}) == ["chaser", "a@1", "b@5"], "a went back to its first save"
    assert listed({"a": {1: 10, 2: 77}, "b": {5: 51}}) == ["chaser", "b@5"], "another save of a's at 2 steps"
    assert lad.moved_on({"a": {1: 10, 2: 77}, "b": {5: 51}}) == ["a"]
    # Trained on, and the save that played was cleared away: not its older one instead.
    assert listed({"a": {1: 10, 30: 300}}) == ["chaser"] and lad.moved_on({"a": {1: 10, 30: 300}}) == ["a"]
    assert lad.moved_on({"b": {2: 20}}) == [], "b went back: nothing of it played yet"


def test_renaming_a_bot_moves_its_entries_and_matches() -> None:
    lad = _with_chaser()
    lad.add(_save("racer@1k", "racer", 1000, saved=5))
    lad.add(_save("mine", "racer", 2000, saved=6))
    lad.add(_save("racer2@1k", "racer2", 1000, saved=7))
    lad.add(_save("racer@9k", "racer/set-aside/x", 9000, saved=9))  # a save kept inside its folder
    lad.add(_save("fast@1k", "fast", 1000, saved=8))  # of a bot deleted before, once called what racer is now
    lad.matches += [ld.Match("racer@1k", "racer2@1k", 60, 40, 0, 1), ld.Match("mine", "chaser", 10, 5, 0, 1)]
    lad.apart = {frozenset(("racer@1k", "mine")): "why"}
    before = {s.rating for s in ld.fit(lad)}
    assert lad.rename_run("racer", "fast")
    assert lad.names() == ["chaser", "fast@1000", "mine", "racer2@1k", "fast@9k", "fast@1k"]
    assert [e.run for e in lad.entries[1:]] == ["fast", "fast", "racer2", "fast/set-aside/x", "fast"]
    assert [(m.a, m.b) for m in lad.matches] == [("fast@1000", "racer2@1k"), ("mine", "chaser")]
    assert set(lad.apart) == {frozenset(("fast@1000", "mine"))}
    assert {s.rating for s in ld.fit(lad)} == before
    assert not lad.rename_run("nobody", "else")


# --- which match next ---------------------------------------------------------------------------------


def test_playable_rules() -> None:
    save, save2 = _save("s"), _save("t", size=2)
    script, script2 = ld.scripted_entry("chaser"), ld.scripted_entry("goalie")
    assert ld.playable(save, script) is None and ld.playable(script, script2) is not None
    assert ld.playable(save, save2) is not None and ld.playable(save, save) is not None


def test_play_round_refits_and_the_same_seed_plays_the_same_matches(tmp_path: Path) -> None:
    truth = {"a": 0.0, "b": 200.0, "c": 400.0}

    def make() -> ld.Ladder:
        lad = _ladder(*truth)

        def play_one(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
            return _made_up(truth, seed)(a, b, games, seed)

        told: list[str] = []
        assert ld.play_round(lad, play_one, 12, 80, seed=7, told=told.append) == 12
        assert len(told) == 12
        return lad

    first, second = make(), make()
    assert first.matches == second.matches
    assert [s.name for s in ld.fit(first)] == ["c", "b", "a"]
    first.apart = {frozenset(("a", "b")): "why"}
    path = tmp_path / ld.FILE
    ld.write(path, first)
    back = ld.read(path)
    assert back == first
    back.remove("b")
    assert all("b" not in (m.a, m.b) for m in back.matches) and not back.apart


def test_a_stopped_round_is_finished_by_the_next_and_a_new_bot_catches_up() -> None:
    lad = _with_chaser("a", "b", "c")
    names = lad.names()
    played: list[frozenset[str]] = []

    def play_one(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
        if len(played) == stop:
            raise KeyboardInterrupt
        played.append(frozenset((a.name, b.name)))
        return 60, 40, 0

    stop = 4
    with pytest.raises(KeyboardInterrupt):
        ld.play_everyone(lad, play_one, 1, names, 100, 1)
    assert len(lad.matches) == 4 and all("chaser" in p for p in played[:3]), "the chaser's come first"
    assert len(ld.pairs_left(lad, names)) == 2
    stop = 1000
    assert ld.play_everyone(lad, play_one, 1, names, 100, 1) == 2
    assert len(set(played)) == len(played) == 6, "each pair once"
    assert len(ld.pairs_left(lad, names)) == 6, "then everyone again"
    lad.add(_save("new"))
    assert ld.pairs_left(lad, lad.names()) == [("a", "new"), ("b", "new"), ("c", "new"), ("chaser", "new")]


def test_play_everyone_says_how_far_it_is() -> None:
    lad = _with_chaser("a", "b")
    seen: list[tuple[int, int]] = []
    ld.play_everyone(
        lad,
        _made_up({"a": 0, "b": 100, "chaser": 0}),
        1,
        lad.names(),
        10,
        1,
        before=lambda done, of, a, b: seen.append((done, of)),
    )
    assert seen == [(0, 3), (1, 3), (2, 3)]


def test_pairs_that_cannot_meet_are_found_before_anything_is_played() -> None:
    lad = _with_chaser("a", "b", "import", "broken")
    asked: list[frozenset[str]] = []
    fixed = False

    def can(a: ld.Entry, b: ld.Entry) -> None:
        pair = frozenset((a.name, b.name))
        asked.append(pair)
        if "broken" in pair and not fixed:
            raise ld.CannotMeet("broken: cannot be read", "broken", brief="cannot be read")
        if "import" in pair and "chaser" not in pair:
            raise ld.CannotMeet("import sees another game", *pair, brief="they see another game")

    names, told = lad.names(), []
    ld.find_apart(lad, can, names, told.append)
    assert lad.apart == {
        frozenset(("broken",)): "cannot be read",
        frozenset(("a", "import")): "they see another game",
        frozenset(("b", "import")): "they see another game",
    }
    assert len(told) == 3 and all(t.startswith(ld.SKIPPED) for t in told)
    assert sum("broken" in p for p in asked) == 1, "asked once"
    # Such a pair would stay the one that met least, and every later round play nothing else.
    for _ in range(2):
        play_one = _made_up(dict.fromkeys(names, 0.0))
        assert ld.play_everyone(lad, play_one, 1, names, 20, 1) == 4
        ld.find_apart(lad, can, names)
    fixed = True
    ld.find_apart(lad, can, names)
    assert frozenset(("broken",)) not in lad.apart, "an old reason is forgotten"
    assert len(ld.pairs_left(lad, names)) == 3, "and the one that was broken catches up"


def test_who_cannot_play_whom_is_gathered_by_reason() -> None:
    lad = _with_chaser("import", "import2", "mine", "first", "slow", "gone")
    sees = "they see the game differently"
    lad.apart = {frozenset(p): sees for p in itertools.product(("import", "import2"), ("mine", "first"))}
    lad.apart |= {frozenset(("slow", "mine")): "other rhythm", frozenset(("gone",)): "cannot be read"}
    assert ld.cannot_play(lad, lad.names()) == [
        {"who": ["gone"], "whom": [], "why": "cannot be read"},
        {"who": ["import", "import2"], "whom": ["mine", "first"], "why": sees},
        {"who": ["mine"], "whom": ["slow"], "why": "other rhythm"},
    ]
    assert ld.cannot_play(lad, ["chaser", "mine"]) == []
    lad.apart = {frozenset(p): sees for p in itertools.combinations(("import", "mine", "slow"), 2)}
    said = {frozenset((a, b)) for g in ld.cannot_play(lad, lad.names()) for a in g["who"] for b in g["whom"]}
    assert said == set(lad.apart), "three that all differ"


def test_a_pair_that_cannot_meet_is_skipped_and_the_others_still_play() -> None:
    """Two saves that see the game differently are found out when they play: told once, not picked again, and
    the rest of the round goes on. Before, the round ended there and the next one picked the same pair."""
    lad = _ladder("a", "b", "c", "gone")
    tried: list[frozenset[str]] = []

    def play_one(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
        pair = frozenset((a.name, b.name))
        tried.append(pair)
        if "gone" in pair:
            raise ld.CannotMeet("gone: its save is gone", "gone")
        if pair == {"a", "b"}:
            raise ld.CannotMeet("a against b: trained on different games", "a", "b")
        return games // 2, games // 2, 0

    told: list[str] = []
    assert ld.play_round(lad, play_one, 6, 10, seed=1, told=told.append) == 6
    assert tried.count(frozenset("ab")) == 1 and sum("gone" in p for p in tried) == 1
    assert {frozenset((m.a, m.b)) for m in lad.matches} <= {frozenset("ac"), frozenset("bc")}
    skipped = [t for t in told if t.startswith(ld.SKIPPED)]
    assert len(skipped) == 2 and any("different games" in t for t in skipped)
    s = {x.name: x.rating for x in ld.fit(lad)}
    assert s["b"] is not None and s["gone"] is None, "b is rated through c"

    only = _ladder("a", "b")
    assert ld.play_round(only, play_one, 5, 10, seed=1, told=told.append) == 0, "ends when no pair is left"


def test_a_refusal_over_another_entry_does_not_loop() -> None:
    lad = _ladder("a", "b", "c", "other")
    tried: list[frozenset[str]] = []

    def play_one(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
        tried.append(frozenset((a.name, b.name)))
        assert len(tried) < 50, "the same pair again and again"
        if tried[-1] == {"a", "b"}:
            raise ld.CannotMeet("other: its save is gone", "other")
        return games // 2, games // 2, 0

    assert ld.play_round(lad, play_one, 4, 10, seed=1) == 4
    assert tried.count(frozenset("ab")) == 1


def test_a_refusal_without_names_leaves_out_its_pair_and_other_errors_stop_the_round() -> None:
    lad = _ladder("a", "b", "c")

    def play_one(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
        if {a.name, b.name} == {"b", "c"}:
            raise ld.CannotMeet("different games")
        return 8, 8, 0

    told: list[str] = []
    assert ld.play_round(lad, play_one, 6, 16, 1, told.append) == 6
    assert told.count(f"{ld.SKIPPED}different games") == 1 and len(told) == 7

    def broken(a: ld.Entry, b: ld.Entry, games: int, seed: int) -> tuple[int, int, int]:
        raise ld.LadderError("no memory left")

    with pytest.raises(ld.LadderError, match="no memory left"):
        ld.play_round(lad, broken, 1, 16, 1)


# --- the files ----------------------------------------------------------------------------------------


def test_errors_are_plain() -> None:
    lad = _ladder("a")
    with pytest.raises(ld.LadderError, match="already on the ladder"):
        lad.add(ld.Entry("a", "scripted", script="chaser"))
    with pytest.raises(ld.LadderError, match="no 'zz'"):
        lad.entry("zz")
    assert ld.read(Path("/nonexistent/ladder.json")).entries == []


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        '{"entries": [{"name": "a", "colour": "blue"}]}',
        '{"entries": [1]}',
        '{"matches": [{"a": "x"}]}',
        '{"apart": [{"who": ["a"]}]}',
    ],
)
def test_a_ladder_file_of_another_shape_is_a_plain_error(tmp_path: Path, text: str) -> None:
    """The page reads ladder.json again and again: a file it cannot understand (edited by hand, or written by
    a newer version) is a plain LadderError, never a crash."""
    path = tmp_path / ld.FILE
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ld.LadderError, match="cannot be read"):
        ld.read(path)


def test_a_ladder_from_before_saves_had_a_time_is_read(tmp_path: Path) -> None:
    entry = {"name": "a@1", "kind": "save", "run": "a", "steps": 1, "team_size": 1}
    old = {"entries": [entry], "matches": []}
    path = tmp_path / ld.FILE
    path.write_text(json.dumps(old), encoding="utf-8")
    lad = ld.read(path)
    assert lad.entries[0].saved == 0 and not lad.apart
    assert [e.name for e in lad.newest({"a": {1: 123}})] == ["a@1"], "taken for the save that is there"


def test_reading_and_writing_wait_for_each_other_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to replace a file while it is read, and to read it while it is replaced: tried again,
    and never told as a broken file to move aside (which would throw the results away)."""
    path = tmp_path / ld.FILE
    monkeypatch.setattr(time, "sleep", lambda _: None)
    refused = 0
    replace, read_text = Path.replace, Path.read_text

    def busy(real: object, times: int) -> object:
        def once(self: Path, *args: object, **kwargs: object) -> object:
            nonlocal refused
            if refused < times:
                refused += 1
                raise PermissionError(13, "Access is denied")
            return real(self, *args, **kwargs)  # type: ignore[operator]

        return once

    monkeypatch.setattr(Path, "replace", busy(replace, 5))
    ld.write(path, _ladder("a"))
    assert refused == 5
    monkeypatch.setattr(Path, "replace", replace)
    refused = 0
    monkeypatch.setattr(Path, "read_text", busy(read_text, 5))
    assert ld.read(path).names() == ["a"] and refused == 5
    refused = 0
    monkeypatch.setattr(Path, "read_text", busy(read_text, 10_000))
    with pytest.raises(ld.LadderError, match="in use by another program") as told:
        ld.read(path)
    assert "move it aside" not in str(told.value)
    refused = 0
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "replace", busy(replace, 10_000))
    with pytest.raises(ld.LadderError, match="in use by another program"):
        ld.write(path, _ladder("b"))
    assert ld.read(path).names() == ["a"], "left as it was"


SECOND = """
import os, sys
from pathlib import Path
from nitro import ladder as ld
with ld.claimed(Path(sys.argv[1]), 2) as note:
    note(3, 9, "a", "b")
    print(os.getpid(), flush=True)
    sys.stdin.read()
"""


def test_only_one_process_plays_the_ladder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ld.playing(tmp_path) is None
    other = subprocess.Popen(
        [sys.executable, "-c", SECOND, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        assert other.stdout is not None
        pid = int(other.stdout.readline())  # on Windows not `other`'s: a venv's python.exe starts another one
        info = ld.playing(tmp_path)
        assert info is not None and info["pid"] == pid and (info["done"], info["of"]) == (3, 9)
        assert info["now"] == ["a", "b"] and info["size"] == 2 and info["since"] > 0
        with pytest.raises(ld.LadderError, match="already"), ld.claimed(tmp_path):
            pass
        assert main(["ladder", "add", "--scripted", "chaser", "--runs", str(tmp_path)]) == 1
        assert "already" in capsys.readouterr().err and not (tmp_path / ld.FILE).exists()
        os.kill(pid, signal.SIGTERM)
    finally:
        assert other.stdin is not None
        other.stdin.close()
        other.wait(30)
    assert (tmp_path / ld.PLAYING).is_file() and ld.playing(tmp_path) is None, "it was ended: nobody plays"
    with ld.claimed(tmp_path) as note:
        note(0, 1, "a", "b")
        mine = ld.playing(tmp_path)
        assert mine is not None and mine["pid"] == os.getpid()
    assert list(tmp_path.iterdir()) == []


def test_another_programs_process_number_is_not_taken_for_the_player(tmp_path: Path) -> None:
    """Stop ends the process the file names: after a crash that number can belong to a trainer."""
    info = {"pid": os.getpid(), "born": 12345, "size": 1, "done": 0, "of": 0, "now": ["", ""], "since": 0}
    (tmp_path / ld.PLAYING).write_text(json.dumps(info), encoding="utf-8")
    if bots.pid_born(os.getpid()) is None:
        pytest.skip("this system does not say when a process started")
    assert ld.playing(tmp_path) is None
    info["born"] = bots.pid_born(os.getpid())
    (tmp_path / ld.PLAYING).write_text(json.dumps(info), encoding="utf-8")
    assert ld.playing(tmp_path) is not None


def test_a_missing_runs_folder_is_a_plain_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ladder", "play", "--everyone", "--runs", str(tmp_path / "none")]) == 1
    assert "There is no folder" in capsys.readouterr().err


def _save_steps(folder: RunFolder, *steps: int) -> None:
    """Its save again, as if made at each of `steps`."""
    first = folder.complete_checkpoints()[-1]
    for at in steps:
        shutil.copytree(first, folder.checkpoints / f"{at:012d}")
        state = torch.load(first / "state.pt", weights_only=True)
        torch.save(state | {"agent_steps": at}, folder.checkpoints / f"{at:012d}" / "state.pt")


def test_a_save_is_added_by_the_name_the_ladder_shows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _bot(tmp_path)
    _save_steps(folder, 2004, 3001, 3002)
    runs = tmp_path / "runs"

    def add(target: str) -> tuple[int, str]:
        done = main(["ladder", "add", target, "--runs", str(runs)])
        return done, capsys.readouterr().err.strip()

    assert add("my-bot@2k") == (0, "") == add("my-bot@3,001") == add("my-bot@5_00")
    assert [e.steps for e in ld.read(runs / ld.FILE).entries] == [2004, 3001, 500]
    done, said = add("my-bot@3k")
    assert done == 1 and said.startswith("'3k' fits more than one save of my-bot: write the steps in full.")
    assert said.endswith("Those saves: 3001, 3002.")
    done, said = add("my-bot@newest")
    assert done == 1 and said.endswith("Its saves: 500, 2004, 3001, 3002.")
    assert "There is no run called 'nobody'" in add("nobody@2k")[1]


@pytest.mark.parametrize(
    "damage", [(b"agent_steps", b"agent_step\xff"), (b"agent_steps", b"agent_stepz")], ids=("text", "key")
)
def test_a_damaged_save_is_not_blamed_on_the_settings_and_never_ends_a_round(
    tmp_path: Path, damage: tuple[bytes, bytes]
) -> None:
    """A few wrong bytes make PyTorch's reader fail in many ways, some as a settings file that is not text
    does."""
    folder = _bot(tmp_path)
    _save_steps(folder, 700)
    save = folder.checkpoints / f"{700:012d}" / "state.pt"
    data = save.read_bytes()
    assert damage[0] in data
    save.write_bytes(data.replace(*damage))
    with pytest.raises(ld.LadderError, match="its save cannot be read"):
        ld.save_entry(tmp_path / "runs", "my-bot", None)
    with pytest.raises(ld.LadderError, match="damaged"):
        ld.save_entry(tmp_path / "runs", "my-bot", 700)
    assert ld.save_entry(tmp_path / "runs", "my-bot", 500).steps == 500
    folder.settings.write_bytes(b"\xff\xfe[\x00")
    with pytest.raises(ld.LadderError, match=r"settings file cannot be read \(it is not plain text"):
        ld.save_entry(tmp_path / "runs", "my-bot", 500)


# --- in the simulator (needs the collision meshes) ------------------------------------------------------

MESHES = Path(os.environ.get("NITRO_TEST_MESHES", Path(__file__).parents[1] / "collision_meshes"))
needs_meshes = pytest.mark.skipif(not (MESHES / "soccar").is_dir(), reason=f"no collision meshes in {MESHES}")


# What makes a bot see another game than `_bot`'s: it waits longer before acting.
LATE = ("[env]\n", f"[env]\naction_delay = {NitroConfig().env.action_delay + 1}\n")


def _another(first: RunFolder, name: str, *changes: tuple[str, str], in_save: bool = True) -> RunFolder:
    """A copy of the bot `first` with `changes` to its settings, its save as if trained with them."""
    folder = RunFolder(first.root.parent / name)
    shutil.copytree(first.root, folder.root)
    text = folder.settings.read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    folder.settings.write_text(text, encoding="utf-8")
    if changes and in_save:
        save = folder.complete_checkpoints()[-1] / "state.pt"
        state = torch.load(save, weights_only=True)
        state["settings"] = fixed_settings(folder.load_settings())
        torch.save(state, save)
    return folder


@needs_meshes
def test_play_everyone_goes_on_without_the_bots_that_cannot_play(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two bots alike, and one whose arena files are gone; one that waits longer before acting, one with a
    mistake in its settings, one whose settings are not text, one whose save was cut off, one without a save.
    Before, one of these ended the whole round."""
    runs = tmp_path / "runs"
    first = _bot(tmp_path)
    _another(first, "twin")
    _another(first, "late", LATE)
    _another(first, "typo", ("[env]\n", "[env]\nthread = 2\n"), in_save=False)
    (_another(first, "garbled").settings).write_bytes(b"\xff\xfe[\x00")
    cut = _another(first, "cut").complete_checkpoints()[-1] / "state.pt"
    cut.write_bytes(cut.read_bytes()[:2000])
    shutil.rmtree(_another(first, "bare").checkpoints)
    _another(first, "lost", ('collision_meshes = "', 'collision_meshes = "/nowhere'))
    command = ["ladder", "play", "--everyone", "--runs", str(runs), "--games", "16"]
    assert main(command) == 0
    out = capsys.readouterr().out
    lad = ld.read(runs / ld.FILE)
    assert sorted(lad.names()) == ["chaser", "late@500", "lost@500", "my-bot@500", "twin@500"]
    pairs = {frozenset((m.a, m.b)) for m in lad.matches}
    alike = ("chaser", "lost@500", "my-bot@500", "twin@500")
    assert pairs == {frozenset(p) for p in [("chaser", "late@500"), *itertools.combinations(alike, 2)]}
    skipped = [line.strip() for line in out.splitlines() if line.strip().startswith(ld.SKIPPED)]
    assert len(skipped) == 7, out
    assert any("typo: its settings have a mistake" in s and "thread" in s for s in skipped)
    assert any("cut: " in s and "cannot be read" in s for s in skipped)
    assert any("bare: " in s and "no save yet" in s for s in skipped)
    assert any("garbled: its settings file cannot be read" in s for s in skipped)
    assert sum("late@500" in s for s in skipped) == 3
    assert out.rstrip().endswith(f"{ld.FINISHED}7.") and "Traceback" not in out
    assert set(lad.apart) == {
        frozenset(("late@500", "my-bot@500")),
        frozenset(("late@500", "twin@500")),
        frozenset(("late@500", "lost@500")),
        frozenset(("garbled@500",)),
        frozenset(("cut@500",)),
        frozenset(("typo@500",)),
    }, "the page counts without those too"
    assert len(set(lad.apart.values())) == 4, "the three pairs give one reason"
    assert all(e.saved > 0 for e in lad.entries if e.kind == "save")
    assert main(command) == 0
    assert len(ld.read(runs / ld.FILE).matches) == 14, "once more each"
    assert main([*command, "--without", "twin", "--without", "late", "--without", "lost"]) == 0
    assert len(ld.read(runs / ld.FILE).matches) == 15
    assert not (runs / ld.PLAYING).exists()


@needs_meshes
def test_bots_with_their_own_arena_files_play_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulator loads one folder of arena files in a process and refuses a second: a bot with a folder of
    its own (a good one) shut out all the others, in every round. A folder with a file that is not right is
    not the one they all play from."""
    runs = tmp_path / "runs"
    first = _bot(tmp_path)
    _another(first, "twin")
    for name in ("mine", "spoilt"):
        folder = tmp_path / f"{name} arena"
        shutil.copytree(MESHES, folder)
        text = first.load_settings().paths.collision_meshes.as_posix()
        settings = _another(first, name).settings
        settings.write_text(settings.read_text(encoding="utf-8").replace(text, folder.as_posix()), "utf-8")
        assert RunFolder(runs / name).load_settings().paths.collision_meshes == folder
    mesh = next((tmp_path / "spoilt arena" / "soccar").glob("*.cmf"))
    data = mesh.read_bytes()
    mesh.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))  # the simulator takes it for no mesh it knows
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    command = ["ladder", "play", "--everyone", "--runs", str(runs), "--games", "16"]
    for played, order in ((10, ("spoilt", "mine")), (20, ("mine", "spoilt"))):
        for name in order:  # the one that changed last is asked first
            os.utime(runs / name / "settings.toml", (time.time() + 60, time.time() + 60 + order.index(name)))
        done = subprocess.run([sys.executable, "-m", "nitro", *command], capture_output=True, text=True)
        assert done.returncode == 0 and ld.SKIPPED not in done.stdout, done.stdout + done.stderr
        assert len(ld.read(runs / ld.FILE).matches) == played


@needs_meshes
def test_a_bot_whose_games_cannot_start_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found out only when it plays, it stayed the one that had met least and used up every later round."""
    from nitro import _core, gauntlet

    runs = tmp_path / "runs"
    first = _bot(tmp_path)
    _another(first, "twin")
    _another(first, "bad")
    play_scripted = gauntlet.play_scripted

    def refuses(side: Side, *args: Any) -> MatchResult:
        if side.label.startswith("bad"):
            raise _core.EnvError("no such reward")
        return play_scripted(side, *args)

    command = ["ladder", "play", "--everyone", "--runs", str(runs), "--games", "16"]
    with monkeypatch.context() as patched:
        patched.setattr(gauntlet, "play_scripted", refuses)
        for played in (3, 6):
            assert main(command) == 0
            assert "bad@500: its games cannot start (no such reward)" in capsys.readouterr().out
            lad = ld.read(runs / ld.FILE)
            assert len(lad.matches) == played and set(lad.apart) == {frozenset(("bad@500",))}

    # No arena files anywhere: each bot says which folder it looked in.
    monkeypatch.setattr("nitro.config.schema.PROJECT", tmp_path / "none")
    for folder in bots.bot_folders(runs):
        text = folder.settings.read_text(encoding="utf-8")
        folder.settings.write_text(
            text.replace('collision_meshes = "', 'collision_meshes = "/nowhere'), "utf-8"
        )
    assert main(command) == 0
    out = capsys.readouterr().out
    assert out.count("its games cannot start (") == 3 and "nowhere" in out
    assert out.rstrip().endswith(f"{ld.FINISHED}0.")


@needs_meshes
def test_the_same_seed_plays_the_same_matches_and_the_command_rates_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _bot(tmp_path)
    _another(first, "twin")
    runs = tmp_path / "runs"

    def once() -> list[ld.Match]:
        (runs / ld.FILE).unlink(missing_ok=True)
        assert main(["ladder", "add", "--scripted", "idle", "--runs", str(runs)]) == 0
        command = ["ladder", "play", "--everyone", "--runs", str(runs), "--games", "64", "--seed", "3"]
        assert main(command) == 0
        return ld.read(runs / ld.FILE).matches

    one, two = once(), once()
    assert [(m.a, m.b, m.won, m.lost, m.draws) for m in one] == [
        (m.a, m.b, m.won, m.lost, m.draws) for m in two
    ]
    assert len(one) == 5, "each bot against the chaser and idle, and the other"
    lad = ld.read(runs / ld.FILE)
    s = {x.name: x for x in ld.fit(lad.sized(1))}
    assert all(s[n].rating is not None and (s[n].rating or 0) < 0 for n in ("my-bot@500", "twin@500"))
    assert main(["ladder", "show", "--runs", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "1v1: chaser = 0" in out and "my-bot@500" in out
    assert main(["ladder", "add", "--scripted", "chaser", "--runs", str(runs)]) == 1, "the name is taken"
    assert main(["ladder", "remove", "idle", "--runs", str(runs)]) == 0
    left = ld.read(runs / ld.FILE)
    assert "idle" not in left.names() and len(left.matches) == 3
    assert main(["ladder", "play", "--runs", str(runs), "--matches", "2", "--games", "16"]) == 0
    assert len(ld.read(runs / ld.FILE).matches) == 5, "the pairs that teach the most"


@needs_meshes
def test_a_bot_saved_on_a_graphics_card_plays_on_the_processor(tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("this PC has a graphics card")
    first = _bot(tmp_path)
    _another(first, "from-a-card", ('device = "cpu"', 'device = "cuda"'))
    runs = tmp_path / "runs"
    assert main(["ladder", "play", "--everyone", "--runs", str(runs), "--games", "16"]) == 0
    assert {"from-a-card@500", "my-bot@500"} in [{m.a, m.b} for m in ld.read(runs / ld.FILE).matches]


@needs_meshes
def test_meet_and_play_refuse_the_same_pairs(tmp_path: Path) -> None:
    first = _bot(tmp_path)
    skip = NitroConfig().env.tick_skip  # 4 or 8: one is a multiple of the other
    others = {
        "twin": _another(first, "twin"),
        "late": _another(first, "late", LATE),
        "rhythm": _another(first, "rhythm", ("[env]\n", f"[env]\ntick_skip = {12 - skip}\n")),
        "odd": _another(first, "odd", ("[env]\n", "[env]\ntick_skip = 6\n")),
    }
    ours = load_side(first, None)
    refused = {}
    for name, folder in others.items():
        side = load_side(folder, None)
        said = []
        for ask in (lambda: meet(ours, side), lambda: play(ours, side, 16, 1, None, 5.0)):  # noqa: B023
            try:
                ask()
                said.append("")
            except EvalError as err:
                said.append(str(err))
        assert said[0] == said[1]
        refused[name] = said[0]
    assert refused["twin"] == "" == refused["rhythm"] and refused["late"] and refused["odd"]
    with pytest.raises(DifferentGames) as told:
        meet(ours, load_side(others["late"], None))
    assert len(told.value.settings) == 1 and "delay" in told.value.settings[0]


def test_bots_too_close_to_call_share_a_rank() -> None:
    def ranks(*goals: tuple[str, str, int, int]) -> dict[str, tuple[int, bool]]:
        table = ld.Ladder()
        table.put(ld.scripted_entry("chaser"))
        for name in ("a", "b", "c"):
            table.put(ld.Entry(name, "save", run=name, steps=1, team_size=1, saved=1))
        table.matches = [ld.Match(a, b, won, lost, 0, 0) for a, b, won, lost in goals]
        return {row["name"]: row["rank"] for row in ld.view(table)["rows"] if row["kind"] == "save"}

    chaser = [("a", "chaser", 300, 100), ("b", "chaser", 290, 110), ("c", "chaser", 100, 300)]
    assert ranks(*chaser, ("a", "b", 51, 49)) == {"a": (1, True), "b": (1, True), "c": (3, False)}
    # Nobody of the last side scored: far behind, how far unknown, but surely behind.
    alone = ranks(("a", "chaser", 200, 100), ("b", "chaser", 200, 100), ("a", "c", 100, 0))
    assert alone["c"] == (3, False)


def test_bots_with_other_action_masks_do_not_meet(tmp_path: Path) -> None:
    """A game has one set of rules for which actions are allowed: one of the two would play by the other's."""
    first = _bot(tmp_path)
    other = _another(first, "other", ("[env]\n", '[env]\naction_masks = "gigalearn"\n'))
    with pytest.raises(DifferentGames, match="action masks") as told:
        meet(load_side(first, None), load_side(other, None))
    assert told.value.settings == ["which actions are allowed when (the action masks)"]
