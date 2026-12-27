# Rewards

A bot learns by being paid. Each **reward** pays it for something: moving towards the ball, touching it,
the ball moving towards the other net, a goal. Each has a **weight**: how much that thing is worth next to
the others. The bot slowly learns to do whatever pays the most, so rewards decide what kind of player it
becomes.

The starter bots come with a proven mix, so you do not have to touch rewards for a first bot.

## Teach it something

The quickest way to change what your bot learns. On its page, open **Rewards** and press **Teach it something**: pick what it should learn,
such as *Go for aerials*, *Flick the ball* or *Make saves*. The rewards for it and games that begin with practice for it are added to
what the bot has. Nothing is taken away, and nothing changes until you press **Apply**.

Each choice says what the bot should do already and what to look for afterwards. Teach one thing at a time, and give it
days, not hours: hard tricks stay near 0% of the pay for a long while before the first ones come.

## Show me a play

Every reward has **Show me a play**. It looks through real recorded games and opens one at the moment this reward pays
most, with the pay under the game and up to five such moments to jump between. If nobody in those games did what
the reward pays for, it says so: that is a rare move, and your bot will not find it by luck either.

## The Rewards tab

The **Rewards** tab lists every reward the bot has. For each one you can:
- switch it on or off (an off reward stays in the settings for later, but is not paid or measured);
- change its weight and its own settings (1.5 and 1,5 are the same);
- press **More** to read what it pays, when to use it and what to watch out for, see the exact explanation, and write a note;
- make it **zero-sum** (what one team gains the other loses), with **team spirit** in 2v2 and 3v3 (how much a
  car shares its teammates' pay).

**+ Add reward** picks another from the list: the built-in ones, trick moves and many more, each with a line
on what it pays. [The rewards that come with NitroLearn](../rewards.md) lists them all with where each came
from. **More…** beside it loads or saves a reward set (several rewards at once) and makes folders to sort the list.

Changes wait until you press **Apply**. If the bot is training, Apply saves it, stops it and starts it again
with them; nothing it learned is lost.

## What each reward pays

Beside the list, **what each reward pays** ranks every reward by its share of all the reward paid over the
last minute of training (or 10 minutes, or the last hour). This is the most useful view of rewards: a weight
alone does not tell you how much a reward actually pays, because that depends on how often the bot earns it.

What to look for:
- **One reward makes up over 90%** of everything paid: the dashboard warns. The bot may be farming it (below).
- **A share suddenly doubles**: the dashboard warns too. The bot found a new way to earn it; check that it is
  what you wanted.
- **A reward you care about pays almost nothing**: raise its weight, or the bot will ignore it.

## Farming: paid without playing

A bot is "farming" a reward when it finds a way to be paid that is not good Rocket League: driving in
circles next to the ball, juggling it in a corner, never letting a game end. Signs:
- one reward's share of the pay climbs far above the others;
- the reward chart rises while the charts of what the bots actually do (touches, speed, goals) stay flat or
  fall;
- games get much longer while the goal's share of the pay falls. The console warns when this happens.

What to do: beside the reward under **What each reward pays**, press **What is it doing for this?** The bot plays two minutes
against itself, and the game opens where that reward paid it most, with a line on what it does then: standing still,
driving in circles, staying beside a ball that goes nowhere. If that is not what you want, lower the weight of the reward it
farms, or add a reward that pays for what it should do instead. The [training coach](coach.md) points out
these signs too.

## Try rewards before training

**Try these rewards** on the Rewards tab plays the bot as last saved, learning nothing, for a short while,
and shows what each reward would pay it, changes not yet applied included. Nothing about the bot changes.
It is the quick way to set weights so that no reward drowns out the others, especially for a bot copied
from replays ([Learning from replays](replays.md)).

## Rewards without code

In a bot's Rewards tab, **Add reward**, *Build your own (no code)*, puts a reward together
from ready-made blocks (conditions such as "in the air" or "ball above 300", measures such as "speed toward
the ball" or "a goal", and weights), with nothing to install ([Rewards without code](../reward_builder.md)).

## What each reward paid in a game

Press **Watch it play** and record a game: under it is a chart of what each of the bot's rewards paid the
followed car in every step (pay above the line, charges below), moving with the game. Click a spike to jump to
the moment just before it; click a reward's name to hide it; R hides the chart.

**Practise a moment it got wrong:** pause where the bot should have done better, follow its car, open
**Practice** (top right) and press **Practice this moment**. It goes straight to the bot's training starts,
used from its next start. **Place a start by hand** in the same panel lets you drag the car (and its nose, to
turn it) and the ball on the field from above and type heights and speeds.

## What your rewards would pay a pro

Press **Watch it play**, open **More**, press **Choose a game…**, and pick a replay. Every player of that real game is paid
with your bot's rewards, step by step, and it opens with the same reward chart, plus a table of what each reward
paid each player. **Practice this moment** works here too.

## Rewards you wrote for RLGym or GigaLearn
In a bot's Rewards tab, **Add reward**, *From code (RLGym, GigaLearn)…*: paste a reward you wrote for RLGym in
Python or for GigaLearn in C++, or choose its file, and press **Read it**. NitroLearn turns it into a reward it can pay at full speed, with nothing to
install, and compares it with your code in a few short games. Each reward says whether it pays the same. One that
cannot come over says which line is in the way and why. The code is read, never run.

A whole bot comes over with all its rewards at once: [from RLGym](rlgym.md), [from GigaLearn](gigalearn.md).

## Rewards of your own

Rewards of your own are written in Rust and built into NitroLearn from the **Resources** page's **Build**
button. [Your own rewards, in Rust](../your_own_rewards.md) shows how, starting from an example. Most people
never need this.

## For people who edit the settings file

Each reward is a `[[rewards]]` block with its `name`, a `weight` and its own settings. `enabled = false` in a
block leaves that reward out of the run while keeping its settings. `metrics.csv` shows what each reward paid
per step after its weight and zero-sum sharing (`paid_<reward>`) next to its raw value (`raw_<reward>`).
