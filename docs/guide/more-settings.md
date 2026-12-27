# More settings

The starters work as they are. This page is for later: settings worth knowing, the choices to make before a
long run, bigger networks, attention networks for 2v2 and 3v3, starting from a bot you already have, and
comparing two settings. Every setting also has its own explanation in the bot's **Settings** tab (**See
more**).

## Settings worth knowing

All are in the bot's **Settings** tab, most under **Show advanced**, and the tab's search box finds them. Each
is off unless you turn it on.

**What the bot sees** (Games): **nitro_v2** gives the bot everything the standard view has plus the relative,
goal-aware and speed numbers the strongest public bots use (148 numbers in 1v1 instead of 112). **The starters
use it**: on the shot practice task bots with it scored on 88% of shots against 53% with the standard view
(every seed); on ball touch and on saves it was no different, and no task measured worse. A bot made before
keeps its own view. The view is fixed after the first save.

**One bot for 1v1, 2v2 and 3v3:** set **Observation room (players per team)** to 3 (Games). The bot's view
then has a place for every car of a 3v3 game, with empty places marked as empty in smaller games. The same
network plays 1v1, 2v2 and 3v3, both in training and in RLBot, and a bot can start in 1v1 and go on as 2v2 or
3v3 later: change **Players per team** and press Apply. Up to 4 works; 0 keeps the view sized for one game
size. It is off in the starters because nothing has measured yet whether it learns as fast; it costs a few
more numbers per car.

**All three sizes at the same time (not proven yet):** list 1, 2 and 3 under **Several game sizes in one bot**
(Games), with **Players per team** and the observation room at 3. Every game then plays one of the sizes for as
long as the bot trains, spread evenly or by **Share of games for each size**.
- A 3v3 game has six cars to a 1v1's two, so equal shares give 3v3 half of the steps; the Console says each
  size's share when training starts.
- The charts gain numbers for each size (game length, goals and touches a minute). Self-play works: past
  versions drive Orange in every size, with one rating for all. It does not work with starts from recorded
  games yet, and NitroLearn says so.
- **Start in 1v1** and add the bigger sizes once the bot touches the ball well: Pulsar's authors found that
  training every size from scratch spread the first touches thin and the training stalled.
- **Shuffle the cars' places** helps a plain network learn that every place in its view can hold a car;
  attention networks do not need it.

**Seeing where the ball will be:** see [Ball prediction](ball-prediction.md).

**A reward you do not want for now:** switch it off on the Rewards tab. It is not paid or measured, and its
settings are kept for later.

## Playing against past versions

Turn on **Play against its past versions** (Settings, Basics). One game in five is then played against a saved
earlier version of the bot; a copy joins the pool every 20 million steps. The charts show the bot's rating
against its past selves and how even the matches are. It is off in the starters: only full games could show
whether it helps. It is standard practice in self-play training.

## How strong is it getting?

A report card against scripted players, a strength chart against a few pinned saves, and a skill check with the
bot's weak spots, also by itself while it trains: see [Measuring your bot](measuring.md).

## Before your first long run

These are fixed after the bot's first save (they shape its networks), so choose them first, in the new-bot
steps or its Settings tab.
- **Game sizes:** **Observation room** at 3 if the bot may ever train at 2v2 or 3v3 (one bot for all three);
  leave it for a bot that trains at one size. An attention network needs nothing here: it plays any size anyway,
  and its team size and room may change later.
- **What the bot sees:** the starters' **nitro_v2** (it scored on 88% of shots against 53%).
- **Network size and precision:** the starters' 3 layers of 512 for the policy and the value network trained
  at about 197,000 steps a second on the test machine in a 2v2 set-up, against 376,000 for 3 layers of 256,
  the starters' size before. Bigger networks can learn more but train slower: 4 layers of 1024 run at about
  140,000 in half precision (FP16; it learned as well as full precision on every check) with **LayerNorm and
  ReLU as one routine** on (measured 11% faster at that size; NitroLearn turns both on for a network that
  big). At 3 layers of 256 that routine is no faster, and at the starters' size it is not measured by itself,
  so leave it off there.
- **Plain or attention network:** for 1v1, the plain network; attention is not for 1v1 (it learned slower
  there, and NitroLearn says so). For 2v2 and 3v3, either the plain network with the observation room or
  attention (below), at the recommended sizes: 2 looks per decision, 4 things looked for at once, 128 of
  detail per car. Attention trained at about a fifth of the speed of a plain network with 3 layers of 256. Its
  learning was compared only with no other car (slower) and in 1v1 (the same), never in 2v2 or 3v3, where it
  is meant to help; there the tests check that it works.
- **Playing past versions** can be switched on or off at any time; it has not had a long-run check yet.

## Will an update break my bot?

No, from version 1.0 on. A bot you start on a release keeps training, exporting and playing the same in every
later version: its settings keep their meaning, new features are off unless you turn them on, and tests built
from real saves of each release check this for every change.

## Starting from a bot you already have

This is called transfer learning. Press **New bot from this one** (Tools) with its box ticked: the new bot
starts from this one's newest save, taking everything it learned, and keeps its rewards. The new bot's
Settings tab opens with **Transfer learning** at the top: a switch, which bot and which save, and what to
take: everything, or the policy only with a fresh value network. Change any of it before the first start; if
you change the rewards first, NitroLearn switches it to the policy only and says so.

The transfer happens once, at the first start: from then on the bot trains its own networks, so every later
start carries on from those, and the section shows where it started, read-only.

Both bots need the same network sizes and observation; **New bot from this one** sees to that. To move a bot
from 1v1 to 2v2 or 3v3, train it with **Observation room** at 3 from the start; then a 3v3 bot can start from
it.

## Attention networks (for 2v2 and 3v3)

For 2v2 and 3v3 only, never for 1v1. Pick **attention** under **Kind of network (encoder)** (Network, Show
advanced) before the first save. It puts an attention encoder in front of the policy and value layers: the bot's
own car looks at every other car through one shared set of weights, so what it learns about one opponent carries
to the others and the order of the cars does not matter. Expect a gain in 2v2 and 3v3 rather than in 1v1. It is
new and not proven yet; it plays in RLBot like any bot.

- **Its speed.** At the recommended size with 3 layers of 256 after it, it has about three times the
  parameters of a plain network with those layers and runs at about 81,000 steps a second on the test machine:
  about a fifth of that plain network's speed, and under half of a plain network of its size (3 layers of 512,
  197,000). With the starters' 3 layers of 512 after it, it is slower still (not measured). The bot itself
  stays fast (0.14 ms per decision, measured with the smaller layers).
- **Not yet proven where it should help.** It has been checked only where it has little to do: ball touch has
  no other car (it learned slower than a plain network of its size) and kickoffs are 1v1 (no difference). It
  has not been compared in 2v2 or 3v3; there the tests only check that it works.
- **Options:** **Attention: also read the observation directly** gives the policy and value layers the ball's,
  your own car's and the pads' numbers and the last action too; **Encoder's learning rate, as a multiple**
  lets the encoder learn faster or slower than the layers after it; and the faster routine for the same maths
  (same answers and saves) trained 10% faster: NitroLearn turns it on for a new attention bot.

**Attention with talking** is a separate kind of network. First the other cars, the ball and your own car
"talk": each looks at all the others, so the network can work out how they relate (who is nearer the ball, who
covers whom); then your car looks at them as plain attention does. It is all one bot's thinking: nothing is
sent between bots, so teammates still coordinate only through what they see. Much slower to train: 31% of
plain attention's speed; the bot stays far inside RLBot's time per decision (0.48 ms, 6% of a tick).

**Seeing what it pays attention to:** with either attention network, **Watch it play** draws yellow lines from
the car you follow to what its network looked at (thicker means more) and lists the shares on its card; with
the talking network, pale lines show which car (or the ball) each one listened to most. View, Attention lines
hides them.

**Any number of cars, like Nexto.** An attention network uses one shared set of weights for every car, so its
weights do not depend on how many cars there are. Training still needs a fixed-size observation: the simulator
writes every game's numbers into one block of memory of a fixed length, the networks run on whole batches of
them at once, and the rollout memory of a run is made once for that length. So each car gets a place of its
own, marked present or empty, and the room (the number of places) is fixed while a run trains. That is all
padding was for, and an empty place changes nothing: the RLBot bot's answer for the same game is the same to
the bit with room for 2 or 3. An attention bot gets room for its own team size by itself, and at play time it
reads however many cars there are: the RLBot bot gives the observation one place per car in the match (RLBot's
12v12 included), and **Watch it play** can play it at 1v1 to 4v4 (the simulator's limit). At the sizes it
trained at it answers exactly as with a fixed room; beyond them it works, but how well it plays there is not
measured. To train it at another size, change **Players per team** in its settings and press Apply, or make a
**New bot from this one**.

**The transformer** (not proven yet) is a standard transformer. Your car, the ball, every other car and, with
**boost pads as tokens** on, each of the 34 boost pads are tokens; in each block every token looks at every
other one, then thinks on what it saw, and the policy and value layers read your car's token (or one extra
learned token). Its sizes and options are the **Transformer:** settings under Network. It uses PyTorch's fused
attention on the graphics card. Its speed and learning are not measured: it is checked for working only.
**Watch it play** lists what it looked at ("Boost pads" for all pads).

RLBot bots of these networks made with an older NitroLearn keep working; after changing the kind of network,
press **Make RLBot bot** again.

## Bigger networks without starting over

Tools, **Change the network's size** makes a new bot from the newest save with every hidden layer 2, 3 or 4
times as wide, built so that it plays like the old bot at first (the networks compute the same numbers to
within the computer's rounding, checked before anything is written) and then keeps learning with the bigger
networks. The old bot stays as it is; its self-play pool is widened into the new one too. A fresh bot trained
for as long usually ends up stronger than a widened one, so use this when the training so far is worth more
than a restart.

## Comparing two settings

Tools, **Compare two settings** trains fresh bots with each of two settings files on the same seeds and tells
you in plain English whether one is better, allowing for the luck between seeds. Pick the two files, what to
compare on, and press **Start the comparison**.

- **A practice task** (hours): touch a ball at rest, land on the wheels, collect boost, a kickoff, an
  empty-net shot, a save, a ball hanging in the air, and a few more. Only the settings for how the bot learns
  count (its networks, learning, precision, what it sees); the task provides the rest. Tick **Use each file's
  own rewards** to compare two reward designs on the same skill, still judged by the task's measure, never by
  the reward.
- **Training speed** (minutes): leave the PC alone meanwhile.

The answer is "B is better", "B is worse", "borderline" or "no measurable difference", with every seed's result
listed. A practice task shows whether a setting helps the bot learn *that* skill; your own full training is the
real test. If the comparison stops, start it again under the same name: it carries on.

## For people who edit the settings file

Every setting's name in the file is in its **exact explanation** (under **More**) in the Settings tab. The blocks behind this
page:

```toml
[env]
observation = "nitro_v2"
team_size = 3                       # the largest of team_sizes
team_sizes = [1, 2, 3]
team_size_shares = [0.5, 0.25, 0.25] # share of the games; left out = equal
obs_team_size = 3                   # room for the largest (or use an attention/transformer encoder)
shuffle_slots = true                # optional: cars take random places in the view each game

[model]
encoder = "attention"               # or "attention_communication", "transformer"
attention_width = 128
attention_blocks = 2
attention_heads = 4
attention_fast = true               # the same maths, 10% faster
attention_skip = false              # true: also read the observation directly
# encoder = "transformer": transformer_layers (2), transformer_width (128), transformer_heads (4),
# transformer_ff (512), transformer_pads = true, transformer_readout = "summary"
# very big networks: fused_norm = true, with precision = "fp16" under [run]

[start_from]
enabled = true                # false: start from scratch, keeping run for later
run = "my-first-bot"
at = 0                        # which save, by its agent steps; 0 = its newest when this bot starts
parts = "policy"              # "all" (default): policy, value network and scaling, for the same rewards;
                              # "policy": a fresh value network, for new rewards; "matching": the policy
                              # whole and every part of the value network that fits, for the same rewards
                              # with another value network, e.g. a lighter critic
```
