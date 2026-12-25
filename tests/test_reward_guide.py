"""Every reward's "See more" explanation in the Rewards tab."""

from __future__ import annotations

from nitro.dashboard import rewards
from nitro.dashboard.reward_guide import MORE, PLAIN


def test_every_reward_that_comes_with_nitrolearn_explains_how_it_works() -> None:
    catalog = rewards.catalog()
    shipped = [k for k in catalog if not k.get("own") or k.get("source") in ("library", "example")]
    missing = [k["name"] for k in shipped if not k["more"]]
    assert not missing, missing
    for name, text in MORE.items():
        assert text.startswith("What it does:"), name
        assert 40 <= len(text.split()) <= 320, name
        assert "Watch out for:" in text or "When to use it:" in text, name
    assert {k["name"] for k in shipped} <= set(MORE)


def test_the_trick_rewards_say_what_they_pay_for_in_one_plain_line() -> None:
    kinds = {k["name"]: k for k in rewards.catalog()}
    assert set(PLAIN) <= set(kinds)
    tricks = {n for n, k in kinds.items() if len(k["params"]) > 20 and k.get("source") == "library"}
    assert tricks <= set(PLAIN)
    for name, line in PLAIN.items():
        assert kinds[name]["about"] == line and len(line) <= 200, name
        assert kinds[name]["notes"], f"{name}: its file's text is kept for the nerd explanation"


def test_a_rewards_usual_weight_names_the_file_it_is_from() -> None:
    usual = {k["name"]: k["usual"] for k in rewards.catalog()}
    assert usual["strong_touch"] == "the starter mix uses 60"
    assert usual["air_dribble"] == "the air dribble bot set uses 10"
    assert usual["mawkzy_flick"] == "the mawkzy flick bot set uses 100", "the set that is about it"
    assert usual["touch_ball"] == "", "no file has it: nothing is said"
