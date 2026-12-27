# Your first bot

## Step by step

1. **Install:** download
   [NitroLearn-Setup.exe](https://github.com/AverageCoderx/NitroLearn/releases/latest/download/NitroLearn-Setup.exe) and
   double-click it. If Windows says "Windows protected your PC", press **More info**, then **Run anyway**. Leave everything as it is
   and wait, about 20 minutes on a normal connection. **Finish** opens NitroLearn.
2. **See one play:** press **Watch a bot play**. A trained 1v1 bot comes with NitroLearn. Press Esc to close it.
3. **Make your own:** press **Make your first bot**, give it a name, and press **Make it and start training**.
4. **Watch it:** after about a minute, press **Watch it play**. It drives at random, like every new bot. Look again in ten minutes.
5. **Play against it:** press **Play against it**, then **Play**. Rocket League has to be installed, and closed: NitroLearn opens it. If
   RLBot is missing, the window offers to set it up.

You can close the window. Training goes on until you press **Stop and save**, and **Carry on training** goes on exactly where it
stopped, also after the PC was off.

## How long does it take?

A new 1v1 bot usually goes for the ball within minutes, on a PC without an NVIDIA card too. To be fun to play against it needs a
day or more with an NVIDIA card, and many times longer without one. The bot's page says what it does by now and what comes next.

Do not worry if it looks bad for hours. That is how every bot starts.

## A bot that is already trained

**Watch a bot play** (**Watch a trained bot** once you have bots of your own) also adds that trained bot to yours. Strong bots beat it
easily, but it plays: play against it with **Play against it**. Do not train it further for now: it then plays worse and worse. NitroLearn
asks before that, and **Go back to how it came** brings it back. Use it, change it and share it like your own, but never online against
real players.

## Watching your bot

**Watch it play** opens a 3D viewer. You can use it while the bot trains.

- **Watch live** plays on and on, always with the newest save.
- **Record a game** plays one quickly and shows it a few seconds later, with a chart of what each reward paid.
- **Against** is the bot itself, an older save, another of your bots, or a bot such as Nexto.
- **Find its best plays** lets it play 20 minutes in a minute or two and picks out the best goals, saves and moves. With **Also look by
  itself** it does that every 3 hours while the bot trains, so in the morning the best plays of the night are there.
- **Recorded games** keeps the newest ten. **Keep** holds on to one for good.

In the viewer, click a car's card to see what its bot thinks: how good the moment is for its team, and how sure it was of its move. Drag
the line under the picture to go to another moment. Press ? for every key.

**To show it to someone,** press **Save clip**: a video of the last seconds, a goal or the best play, wide or tall, small enough for
Discord if you like. **Send…** beside a recorded game saves the whole game as one page that plays in any browser.

## What can my bot do?

Press **Measure it** on its Overview. Among other things it does nine short tests: a ball at rest, landing on its wheels, boost, an empty net, a save,
a ball in the air, a kickoff, a 50/50 and a ball off the wall. **Over the bar** means the skill is there. Do it again every few hours and
see the skills arrive. [Measuring your bot](measuring.md) has more.

## What is in its folder

Tools, **Open its folder** shows everything the bot is made of. You never have to open these files.

| File | What it is |
|---|---|
| `report.html` | Charts of its training, plus any warnings (Tools, **Progress report** opens it). It updates every 2 minutes. |
| `metrics.csv` | Every number in the report, one row per learning update, for your own analysis. |
| `train.log` | A detailed log of every update, and every warning. |
| `settings.toml` | The bot's own copy of its settings. |
| `checkpoints` | Its saves: the newest 5, plus one per billion steps. The first save comes after about a minute, then one every 15 minutes. |

Your own settings files and reward sets are in the `my-settings` folder. Updates never touch it. It is on your
PC only, so copy it somewhere if you want a backup.

## Next

- Teach it something: [Rewards](rewards.md#teach-it-something).
- Train while you sleep: [Overnight](overnight.md).
- Something is wrong? [Find what you see](troubleshooting.md).
