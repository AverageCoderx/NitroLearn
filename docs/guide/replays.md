# Learning from replays

A bot can learn from games that people played: yours, or thousands by the best players. There are two ways. A new bot can first learn to choose what the
players chose, and then train on from there. A bot that already plays can keep copying a little while it trains.

It does learn to choose like the players; that is shown. Nobody has shown yet that it ends up better than a bot trained from nothing.

## Copy the players first

1. Open **Resources**, **Teach a bot with replays**. (**Learn from my replays first**, when you make a new bot, leads there too.)
2. Choose the replays: Rocket League's own folder, another folder, or games you downloaded. NitroLearn says at once how many games of each size are in it, and
   leaves out what is broken, there twice, very short, or not a normal match. Your files stay as they are.
3. Give the bot a name, choose the game size and how many replays, and press **Make the bot**. The page says how long the copying will take, about.
4. Press **Start copying**. You can stop at any time; it carries on where it was. At the end it says how often the bot picks what the player did.
5. **Watch it play,** then press **Start training**.

**Before you train on,** look at its rewards. Ones that do not suit it can spoil what it copied. **Try these rewards** in its **Rewards** tab shows what each would pay
it. No reward should drown out the others.

## No replays of your own? Download some

**Resources**, **Download replays** has 10,211 1v1 and 11,772 2v2 games (on 23 December 2026) in which every player was Supersonic Legend. You get the best first, and as
many as you ask for.

- **The replays themselves** are about 1 MB each to download and 10 MB once converted on your PC.
- **Already converted** is a bigger download that is ready at once. Converting thousands yourself takes hours.

A stopped download carries on where it was. When it is done, press **Teach a bot with them**.

The replays come from Rolv Arild's High-Level Rocket League Replay Dataset and from Auro's sets of SSL duels and doubles, games from ballchasing.com. Finding and
sorting them was their work: thank you both!

## While the bot trains

A bot that already plays can keep learning from players. It changes how the bot chooses, not how it judges a moment.

1. Convert replays of its game size: **Resources**, **Converted replays**.
2. On the bot's page open **Practice**, **Replays in training**, switch it on and press **Apply**. The values there are good to begin with.
3. The same page shows how close the bot is to the players.

Try it when a bot has stopped getting better or plays oddly against people. Training gets a little slower.

## Thousands of replays

A bot made with **Teach a bot with replays** takes a few hundred at a time, so your memory and disk stay free however many there are. The speed depends on your processor. The
settings for it are in the bot's Settings tab, **Learn from replays**, **Show advanced**: **Replays a round**, and how many are converted at once.

## Every game size in one bot

1. Before the first save, set **Observation room (players per team)** to 3 in the Settings tab.
2. Under **Learn from replays**, add a folder of each size and list 1, 2 and 3 under **Game sizes**.

Afterwards it trains one size at a time, unless you set **Several game sizes in one bot** ([More settings](more-settings.md)).

## More replays later

**Carry on another bot's copy** (Learn from replays, Show advanced) starts from another bot's copy and adds new replays. **Only replays not converted before** leaves out the ones
that were used already.

## How exact is it?

A replay does not say when a button was pressed. NitroLearn plays the game again and works out the moment of every press, so that its cars drive like the ones in the replay
(**Fit the timing of presses and updates**). That takes 2.5 to 3 times as long and is on for new bots. Replays converted without it are kept apart, and bots that used them go on using
them.

## For people who edit the settings file

Two game sizes copied together, many replays a round:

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
