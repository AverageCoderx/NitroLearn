# Lessons from a specialist

A **specialist** is a small bot trained for one move, such as the Mawkzy flick. A **lesson** lets a
specialist teach that move to one of your full bots: a share of your bot's games start where the specialist
practised, one of your bot's cars plays them, and its choices are pulled a little toward what the
specialist would do. As your bot gets the move, the pull fades and the lesson's starts move further back
from the move, stage by stage, until your bot does it from ordinary play.

Lessons are new. How much a lesson helps is not measured: results vary from bot to bot, and a bot can learn
a move in its lesson games without using it in real games. Compare your bot's play with and without the
lesson (`nitro eval`, the Overview tab) before keeping it.

## Before you start

A lesson teaches a move to a bot that is ready for it:
- **The bot's own rewards must already pay for the move.** Give it the specialist's move reward (for the Mawkzy
  flick, `mawkzy_flick`) among its own `[[rewards]]`. A lesson shows the move, but your bot keeps doing it in
  its own games only when its rewards pay for it. The settings check and the Lessons tab warn when the reward
  is missing.
- **The bot should already dribble well.** Moves like the Mawkzy flick start from a dribble: a bot that cannot
  keep the ball on its car yet has nothing to start the move from.

## 1. Train the specialist

Train a small bot on the move alone. NitroLearn comes with one ready to train:

```
nitro train configs/presets/mawkzy_specialist.toml --name mawkzy-specialist
```

(or in the dashboard: **+ New bot**, then **Mawkzy flick specialist**). Watch it now and then
(`nitro watch mawkzy-specialist`) and stop it once it does the flick reliably. A specialist must play at the
tick skip of the bots it teaches (4 for the starter presets) and use NitroLearn's standard actions.

## 2. Package it

A package is the specialist's network and settings, plus how NitroLearn tells that the move happened (a
success reward and how much it must pay in a game):

```
nitro specialist package mawkzy-specialist mawkzy --title "Mawkzy flick" --success '{ name = "mawkzy_flick", jump_setup_bonus = 0, setup_shape_bonus = 0, pose_shaping_weight = 0, reset_grants_possession = true }' --min-pay 0.25 --max-seconds 6
```

The package goes into NitroLearn's `specialists` folder, which is yours and never touched by an update. Its
stages are the specialist's own training starts, and its recommended rewards are the specialist's own
rewards. To choose others, put a `starts.toml` or a `rewards.toml` into the package folder (`[[stages]]` with
`state_setters` or `snapshots`, and `[[rewards]]` blocks), then check it again.

## 3. Check it

```
nitro specialist check mawkzy
```

The check plays the specialist from each of its stages and measures how often it does the move from there.
It also records the specialist's successful attempts and makes automatic stages from them: starts half a
second, one, two and four seconds before the move. Only a checked package can teach. `nitro specialist list`
shows every package and whether it is checked; `nitro specialist import <folder>` adds one someone else made.

## 4. Add the lesson to your bot

On your bot's page, open the **Lessons** tab, choose the specialist under **Add a lesson**, and press
**Apply**. Or add this to the bot's settings file:

```toml
[[lessons]]
specialist = "mawkzy"
share = 0.2        # one game in five is a lesson game
```

Every lesson setting has a **See more** text in the Lessons tab. The ones that protect your bot are on by
default and are best left on:
- **pull_cap** (0.1): the copying never moves your bot more than a tenth as far as its own learning does in a
  step. Without it, a lesson has overwritten a trained bot's other skills within a few updates.
- **dummy_players**: the other cars in lesson games drive to realistic places and keep clear of the play, so
  your bot practises the move undisturbed, as the specialist did.
- **specialist_endings**: a lesson game ends where the specialist's own game would have.
- **scale_apart**: lesson games' large rewards do not drown out your bot's other games.

## 5. While it trains

The Lessons tab shows each lesson's stage, your bot's success rate there against the target, and the pull
now. The metrics have the same as `lesson_<name>_...` columns. When a stage is passed, the run log says so;
after the last stage the lesson graduates and its games become rarer (after_graduating). If a stage stops
improving for a long time, the run log says that too, with what to try.

Lessons cannot be used yet with several graphics cards, with several game sizes (`env.team_sizes`), in a
multi-model bot, or with `ppo.advantage_keep_rest`; the settings check says so.
