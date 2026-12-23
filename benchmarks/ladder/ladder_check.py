"""No-training checks of the ladder's ratings: made-up players of known strength, the ladder's own pairing and
fit, 200 ladders each, against rules written down first.

`check`: `nitro ladder play` (the pairs that teach the most). `check_everyone`: one Play everyone round, as
the Ladder page plays it.

    python benchmarks/ladder/ladder_check.py --out benchmarks/results/ladder
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
from pathlib import Path

from nitro import ladder as ld
from nitro.strength import expected

TRUE = (0.0, 120.0, 260.0, 380.0, 520.0, 700.0)
Garage = tuple[tuple[float, ...], ...]  # each Play everyone round's true strengths, the chaser's first
# The scripted chaser (0) and a garage's bots: all of them strong; a new one beside strong ones, where hardly
# a goal joins the two sides; two strong and two new ones, a strong one of which trained on between two rounds
# (the table shows its newest save only); and two bots that see the game differently from the other two.
GARAGES: dict[str, Garage] = {
    "strong": ((0.0, 700.0, 760.0, 900.0, 1000.0, 1200.0),),
    "one new, one strong": ((0.0, 100.0, 1300.0),),
    "one new, two strong": ((0.0, 300.0, 1300.0, 1400.0),),
    "one trained on": ((0.0, 1150.0, 1250.0, 150.0, 60.0), (0.0, 1300.0, 1250.0, 150.0, 60.0)),
    "two and two that cannot meet": ((0.0, 1000.0, 950.0, 800.0, 700.0),),
}
CANNOT_MEET = {"two and two that cannot meet": tuple(itertools.product((1, 2), (3, 4)))}
EVERYONE_SEEDS = range(1000, 1200)


def one_ladder(seed: int, matches: int = 30, points: int = 100) -> tuple[list[ld.Standing], dict[str, float]]:
    rng = random.Random(seed)
    truth = {f"p{i}": r for i, r in enumerate(TRUE)}
    lad = ld.Ladder()
    for name in truth:
        lad.add(ld.Entry(name, "save", run=name, team_size=1))
    ld.play_round(lad, _player(rng, truth), matches, points, seed)
    return ld.fit(lad), truth


def _player(rng: random.Random, truth: dict[str, float]) -> ld.Play:
    def play(a: ld.Entry, b: ld.Entry, games: int, _seed: int) -> tuple[int, int, int]:
        p = expected(truth[a.name], truth[b.name])
        won = sum(rng.random() < p for _ in range(games))
        return won, games - won, 0

    return play


def play_rounds(
    seed: int, garage: Garage, cannot: tuple[tuple[int, int], ...] = (), points: int = 100
) -> tuple[ld.Ladder, ld.Rated, dict[str, float]]:
    """The scripted chaser and a bot of each other strength after `garage`'s Play everyone rounds, and what
    the page says of each bot's newest save. A bot of another strength than the round before is a new save."""
    lad, truth, player = ld.Ladder(), {}, random.Random(seed)
    now: list[str] = []
    for number, true in enumerate(garage, 1):
        for i, rating in enumerate(true):
            if number == 1 or rating != garage[number - 2][i]:
                name = f"p{i}" if number == 1 else f"p{i}, round {number}"
                bot = ld.Entry(name, "save", run=f"p{i}", steps=number, team_size=1)
                name = lad.put(bot if i else ld.scripted_entry(ld.ANCHOR_SCRIPT))
                now[i : i + 1] = [name]
                truth[name] = rating
        lad.apart = {frozenset((now[a], now[b])): "they see the game differently" for a, b in cannot}
        ld.play_everyone(lad, _player(player, truth), 1, now, points, seed)
    return lad, ld.rate(lad, now), {name: truth[name] for name in now}


def check(ladders: int = 200) -> list[str]:
    return _from_the_anchor(
        [one_ladder(seed) for seed in range(ladders)], "p0", "30 matches of 100 points each"
    )


def _from_the_anchor(
    ladders: list[tuple[list[ld.Standing], dict[str, float]]], anchor: str, played: str
) -> list[str]:
    covered: dict[str, list[bool]] = {}
    errors, ordered = [], 0
    for standings, truth in ladders:
        for s in standings:
            if s.name == anchor or s.rating is None or s.low is None or s.high is None:
                continue
            covered.setdefault(s.name, []).append(s.low <= truth[s.name] <= s.high)
            errors.append(abs(s.rating - truth[s.name]))
        order = [s.name for s in standings if s.rating is not None]
        ordered += order == sorted(truth, key=lambda n: -truth[n])
    pooled = statistics.mean(c for v in covered.values() for c in v)
    worst = min(statistics.mean(v) for v in covered.values())
    mae, share = statistics.mean(errors), ordered / len(ladders)
    passed = 0.90 <= pooled <= 0.99 and worst >= 0.85 and mae < 60 and share >= 0.8
    return [
        f"ladders {len(ladders)}, players {len(TRUE)} (true {TRUE}), {played}",
        "coverage per player: "
        + ", ".join(f"{k} {statistics.mean(v):.3f}" for k, v in sorted(covered.items())),
        f"pooled coverage {pooled:.3f} (rule 0.90-0.99), worst {worst:.3f} (rule >= 0.85)",
        f"mean absolute error {mae:.1f} (rule < 60)",
        f"order right in {ordered}/{len(ladders)} = {share:.3f} (rule >= 0.80)",
        f"verdict: {'PASS' if passed else 'FAIL'}",
    ]


def check_everyone(seeds: range = EVERYONE_SEEDS) -> list[str]:
    """The six players by the rule of `check`; and for each of GARAGES, what the page says of each bot: a
    margin holds its true place among the bots on its side of the table (90-99% of all, none under 85%), an
    "at least" is true (90%), and of those that met each other the gaps on one side are right within 60 points
    on average and the order is right in 80% of the ladders."""
    rounds = [play_rounds(seed, (TRUE,))[1:] for seed in seeds]
    out = ["One Play everyone round, seen from the chaser:"]
    out += _from_the_anchor(
        [(r.standings, t) for r, t in rounds], ld.ANCHOR_SCRIPT, "15 matches of 100 points each"
    )
    for name, garage in GARAGES.items():
        played = "One Play everyone round" if len(garage) == 1 else f"{len(garage)} Play everyone rounds"
        true = ", then ".join(map(str, garage))
        out += ["", f"{played}, {name} (true {true}), what is said of each bot:"]
        out += _said([play_rounds(seed, garage, CANNOT_MEET.get(name, ())) for seed in seeds])
    return out


def _said(rounds: list[tuple[ld.Ladder, ld.Rated, dict[str, float]]]) -> list[str]:
    placed: dict[str, list[bool]] = {}
    least: list[bool] = []
    gaps: list[float] = []
    ordered = 0
    for lad, rated, truth in rounds:
        rating = {s.name: s.rating for s in rated.standings if s.rating is not None and s.name in truth}
        bots = [n for n in rating if n != ld.ANCHOR_SCRIPT]
        met = {pair for m in lad.matches for pair in ((m.a, m.b), (m.b, m.a))}
        ordered += all(truth[a] > truth[b] for a, b in itertools.combinations(bots, 2) if (a, b) in met)
        cut = {upper for upper, _, _ in rated.gaps}
        least += [truth[a] - truth[b] >= gap for a, b, gap in rated.gaps if gap]
        side: list[str] = []
        for i, name in enumerate(rating, 1):
            if name in bots and rated.places[name].margin is not None:
                side.append(name)
            if side and (name in cut or i == len(rating)):
                middle = statistics.mean(rating[n] - truth[n] for n in side)
                for n in side:
                    off = abs(rating[n] - truth[n] - middle)
                    placed.setdefault(n, []).append(off <= (rated.places[n].margin or 0.0))
                gaps += [
                    abs(rating[a] - rating[b] - truth[a] + truth[b])
                    for a, b in itertools.pairwise(side)
                    if (a, b) in met
                ]
                side = []
    share = ordered / len(rounds)
    lines, passed = [], share >= 0.8
    if placed:
        pooled = statistics.mean(c for v in placed.values() for c in v)
        worst = min(statistics.mean(v) for v in placed.values())
        shown = sum(map(len, placed.values()))
        lines.append(
            f"margin shown {shown} times: right in {pooled:.3f} (rule 0.90-0.99), worst bot {worst:.3f} "
            "(rule >= 0.85)"
        )
        passed &= 0.90 <= pooled <= 0.99 and worst >= 0.85
    if least:
        lines.append(
            f"'at least' shown {len(least)} times: true in {statistics.mean(least):.3f} (rule >= 0.90)"
        )
        passed &= statistics.mean(least) >= 0.90
    if gaps:
        lines.append(
            f"neighbours' gaps on one side: mean absolute error {statistics.mean(gaps):.1f} (rule < 60)"
        )
        passed &= statistics.mean(gaps) < 60
    return [
        *lines,
        f"order right in {ordered}/{len(rounds)} = {share:.3f} (rule >= 0.80)",
        f"verdict: {'PASS' if passed else 'FAIL'}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = ["The pairs that teach the most:", *check(), "", *check_everyone()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ladder_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
