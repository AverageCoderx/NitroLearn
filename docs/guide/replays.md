# Learning from replays

Your saved Rocket League replays show real players at work. NitroLearn can use them two ways: **before
training**, a new bot first learns to choose what the players chose (a copy of their play), and **while
training**, a share of every update keeps copying the players. Neither needs anything extra installed.

## Before training: copy the players first

1. Press **+ New bot** and choose **Learn from my replays first**, then the game size, a name and a brain size.
2. Its Settings tab opens at **Learn from replays**. Add the folder your replays are in under **Replay folders**
   (left empty, NitroLearn looks in the game's own folder: Documents, My Games, Rocket League, TAGame, then
   `DemosEpic`, or `Demos` for Steam). **How many replays** takes the newest ones of the bot's game size. Press
   **Apply**.
3. Press **Copy replays** on the bot's page. NitroLearn converts the replays (each once, kept for later bots),
   learns to choose as the players did, says how often its first choice matches the player's on replays it kept
   back, saves that copy as the bot's first save, and stops.
4. Watch the copy play, try rewards on it (below), then press **Start training**.

Nothing else needs installing. A copy stopped part way keeps what it has done and carries on at the next start.
It has been shown to learn the players' choices; whether it makes a better bot than training from scratch is not
proven yet.

## Try rewards on the copy

Guessing rewards that suit a bot copied from replays is hard, so try them first. On the bot's **Rewards** tab,
**Try these rewards** plays the bot as last saved, learning nothing, and shows each reward's share of all the
reward paid, what it pays a step and a minute of play, and its value before the weight. It tries the rewards as
shown there, changes not yet applied included, and nothing of the bot changes. Change the weights until no
reward drowns out the others and each one you care about pays something, then press **Apply** and **Start
training**.

## No replays of your own? Download some

On the **Resources** page, **Download replays** gets ranked 1v1 or 2v2 games from 2024 or newer in which every
player was Supersonic Legend (SSL), the best games first, and only as many as you ask for (about 1 MB each to
download, about 10 MB once converted; it checks the free disk space first). A stopped download carries on where it
stopped, replays you already have are never downloaded again, and they are converted straight away. Then press **Use
the replays for a bot**: it adds their folder to a bot that has no save yet. No ballchasing.com key needed.

**Without converting:** converting thousands of replays can take hours. In Resources, Download replays, choose
**Already converted**: the same games, converted already with the timing fit and with no player names in them. The
download is several times bigger than the replays themselves; the page shows how big for the number of games you
type, and how much room your disk has. If it stops, press Download again and it carries on where it stopped. A replay
you converted yourself is never written over. **Use the replays for a bot** adds these to a bot in the same way. A bot takes them best first, in turn with the replays in its other folders, with **Replays a round** above 0
and the timing fit on (a new bot from **Learn from my replays first** has both). One download runs at a time; a
second window shows it too. They only fit a NitroLearn that converts replays in the same way. If yours does not, the
choice is greyed out and says so, as it does when there are none to download; take the replays themselves then.

The replays come from Rolv Arild's High-Level Rocket League Replay Dataset and from Auro's sets of SSL duels and
doubles (games from ballchasing.com). Finding and sorting them was their work, not NitroLearn's: thank you both!

## Thousands of replays

Under **Learn from replays** in the Settings tab, **Show advanced** has **Replays a round**. With 0, every
replay is held in memory at once, which tops out at a few hundred. With 100 or 200, that many are converted
and learned from at a time, so memory and disk stay small however many replays you ask for. A new bot from
**Learn from my replays first** has it on.

- Replays are converted several at once (half your PC's threads; **Replays converted at once** sets it) into a
  compact form kept in memory only: about 2 MB per 5-minute 1v1 replay, 6 MB for 2v2 and 13 MB for 3v3.
- Each batch is learned from together with the one before it (**Rounds learned from together**) and then
  dropped.
- Progress is saved after every batch: if you stop it or the PC turns off, the next start carries on where it
  was. Each round says how many replays are done, how often the copy picks the player's choice on replays it
  keeps back, and about how long is left.
- The copy goes as fast as your processor converts replays: the graphics card learns a batch in a fraction of
  the time and then waits for the next. **What converts the replays** is NitroLearn's own build of Rolv's
  replicar, which gives exactly the same states and controls but skips what the copy never reads: 14% more
  replays a minute. Replicar's own tool is the other choice.

## More accurate conversion (the timing fit)

When NitroLearn converts a replay, it re-simulates the game and then works out on exactly which tick each
jump, each update from the game's server and each throttle, steering, powerslide and boost change took effect,
so the simulated cars stay close to where the replay shows them. It is on for bots made with 1.0.4 or later
(**Fit the timing of presses and updates**); converting takes about 2.5 to 3 times as long. Replays converted
with and without it are kept in separate folders and never mixed, and bots made before 1.0.4 keep using the
replays they had. Nothing is converted again unless you tick **Also convert those again** on the **Converted
replays** card (Resources page). For a big collection that takes hours (roughly 12 hours for 40,000 replays on
a fast PC).

## Every game size at once

One bot can learn 1v1s, 2v2s and 3v3s together. Before its first save, set **Observation room (players per
team)** to 3 in its Settings tab (Games, Show advanced). Then under **Learn from replays** add a folder of each
size and list 1, 2 and 3 under **Game sizes**: the folders are taken in turn, so every batch mixes them, and
**How many replays** counts all of them.

A bot copied this way can use an attention network with shared layers and still trains on from the copy as
usual. Training plays one game size at a time unless **Several game sizes in one bot** is set ([More
settings](more-settings.md)); otherwise change **Players per team** when you want the next size. With a
graphics card and half precision (FP16), the copy learns in FP16 too.

## More replays later

**Carry on another bot's copy** (Learn from replays, Show advanced) starts from another bot's copy and adds new
replays to it, and **Only replays not converted before** leaves out the ones a copy on this PC used already.
Nothing in it needs the internet.

## While training: replays in training

A bot that already plays well can keep learning from the players while it trains against itself. After
each update a few extra learning steps copy the players' choices from your converted replays; they change
how the bot chooses, never how it judges a moment.

1. Convert replays of the bot's game size first: the **Converted replays** card on the **Resources** page.
2. On the bot's page, open the **Replays in training** tab, switch it on, keep the suggested share (0.2) and
   learning rate (3e-5) to begin with, and press **Apply** (or **Start training**).
3. The same tab shows how close the bot is to the players (the copy loss, lower is closer) and how often its
   first choice is the player's.

Use it late in a bot's training, when it has stopped improving or plays oddly against people; it can also
be on from the start. Without converted replays of its size the bot says so and trains as usual. Each
update takes a little longer.

## For people who edit the settings file

The large mode, with two game sizes copied together. Every other setting's name is in its **Nerd explanation**.

```toml
[env]
obs_team_size = 3

[pretrain]
enabled = true
replays = ["my-replays/1v1", "my-replays/2v2"]   # left out: the game's own folder
team_sizes = [1, 2]
limit = 10_000              # how many replays in all
batch_replays = 200         # converted and learned from this many at a time
passes = 2                  # passes over each round's replays
value_warmup_steps = 10_000_000   # first train only the new value network, holding the copied play
```
