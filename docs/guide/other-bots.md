# Training against other bots

Your bot normally plays itself (and, with self-play on, its own past versions). It can also play other bots
in a share of its games:

- **An RLBot bot**: any bot RLBot v5 can run, such as Nexto, Element, a friend's bot, or one you made
  with **Make RLBot bot**. NitroLearn starts the bot's own program, as RLBot would, and plays it inside its own
  simulated games. Rocket League is not needed.
- **Your own bots**: other NitroLearn bots in your runs folder, such as an older bot or one trained with other
  rewards. They play inside the same games, on the same graphics card, at full speed.

Your bot learns only from its own cars in those games: the other bot's cars are left out of learning and out
of the statistics, and every goal there counts as a game won or lost against it. Both work together with
self-play. Both are off by default.

How much this helps is not measured: it depends on the bots. Compare your bot's play with and without it
(Tools, **Test against older saves**) before keeping it.

## An RLBot bot

Open your bot's **Settings** tab, then **Other bots**. Press **Choose folder…** and pick
the bot's folder (the one with its `bot.toml`), then set **Games against the RLBot bot**.
Press **Apply**.

Keep that number small: a few out of hundreds. Each game runs its own copy of the bot's program (one per car
when the bot is not a hivemind), and those games wait for the bot every physics tick. On one desktop PC, 10 of
1,024 games against Element trained at 85% of the speed without it. The **Other bots** charts show the games
against it, your bot's share of the goals, and how often the bot answered late. If it often answers late, try
fewer games, or under **Show advanced**: 8 for **Show the RLBot bot the game every (ticks)** with a bot that
decides every 8 ticks (most RLGym-made bots), and **One processor thread per RLBot bot copy** for Python bots.

Good to know:
- **It runs the bot's program on your PC**, as RLBot does. Use bots you trust.
- NitroLearn talks to the bot through a port that only this PC can reach, open only while your bot trains.
  The bot's programs end when training ends.
- Some bots are for private use only (Nexto, for example). Training against them is fine; never share or
  publish their files.
- RLBot v4 bots (`bot.cfg`) are not supported.

## Your own bots

In the **Other bots** group, tick your bots under **Your bots to play against** and set **Share of games
against your bots**. Then press **Apply**.

Each bot must read the same observation as yours: the same game size, observation, ball prediction and
tick skip. Its networks may be of another size. The start says which setting differs when one does not
fit. It plays that bot's newest save at every start. The charts show the games and
the goal share against each bot.

Not yet together with exploiters, several game sizes in one bot, several graphics cards, or a multi-model
bot; NitroLearn says so.

## For people who edit the settings file

```toml
[opponents]
bot = "D:/RLBotPack/Element"   # the bot's folder, or its bot.toml
games = 8                      # games with it driving the Orange cars
my_bots = ["racer", "flicker@500000000"]   # a bot's newest save, or one save by its steps
my_bots_share = 0.1            # one game in ten, split evenly between them
```
