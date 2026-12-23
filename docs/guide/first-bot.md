# Your first bot

## Quick start (Windows)
1. **Install:** download
   [NitroLearn-Setup.exe](https://github.com/AverageCoderx/NitroLearn/releases/latest/download/NitroLearn-Setup.exe)
   and double-click it. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.
   Accept the licence, keep the folder and the ticked parts as they are, and wait (about 20 minutes on a
   normal connection). **Finish** opens NitroLearn.
2. **Make a bot:** press **+ New bot**, choose the **1v1 starter**, give it a name, keep the suggested size,
   and make it.
3. **Train it:** on the bot's page, press **Start training**. Training goes on when you close the window;
   open NitroLearn again to see how it is doing, and press **Stop and save** to stop it.
4. **How long?** Roughly, with an NVIDIA graphics card: the first save comes about 15 minutes in, the bot starts
   chasing and touching the ball within the first hour, and it needs many hours (a day or more) of training
   before it is fun to play against. Without an NVIDIA card everything takes many times longer.
5. **Make its RLBot bot:** on the bot's page, press **Make RLBot bot**, then **Make it**. When it says the
   bot is ready, press **Open folder**.
6. **Copy the folder's address:** press **Copy folder path** (or, in the folder window, click the address bar
   at the top and copy it with Ctrl+C). NitroLearn's folder is inside AppData, which Windows hides in its
   file pickers, so pasting the address is the easy way to reach it.
7. **Play it:** open RLBot v5 (the **Open RLBot** button in NitroLearn's top band starts it), add a bot
   folder and paste the address into the folder picker's address bar, then put your bot on a team and start a
   match. Rocket League (Epic Games or Steam) must be installed; RLBot starts it for you.

### No time to wait?
NitroLearn comes with a ready-trained starter bot for 1v1: it plays, and strong bots still beat it easily. On the
**Bots** page press **Add a bot that is already trained** (once you have a bot of your own the button is **Add the
ready-trained bot…**), then **Add it**. From then on it is a bot like any of yours:
- **Play against it:** steps 5 to 7 above put it into a real match. That needs no NVIDIA card.
- **Train it further:** press **Carry on training** on its page.
- **Make your own from it:** **New bot from this one** makes a bot that starts from what it knows.

The rest of this page explains each part in more detail. [Reading the dashboard](dashboard.md) explains
what the bot's page shows while it trains, and [Playing your bot in RLBot](rlbot.md) has more on step 5 to 7.

## Your first training run

**Pick a kind of bot.** **+ New bot** asks first what to start from. The **1v1 starter** is the best tested. The
2v2 and 3v3 starters have the same learner and rewards; how many games they play at once is a guess until
measured. The **GCO starter** is an untested design to try: a 1v1 bot that learns from goals alone (+1 for
scoring, -1 for conceding), with the extra learning signals that design needs. It is sized for a graphics card
with 8 GB; the design's full size is for cards with 12 GB or more.

A starter works as it is: a proven mix of rewards, 1024 games at once. The rest is there to switch on when you
want it: learning from your replays first, attention for 2v2 and 3v3, starting from another bot, W&B charts.

**Press Start training.** The bot's **Overview** shows how it goes: its speed, its reward, its touches and more,
each with a line saying which way is good. The **Console** tab says what happens as it happens. A warning says
in plain words what looks off and what to change. Training stops by itself, with a clear message, only if the
maths breaks.

**Stop and carry on.** **Stop and save** finishes the update it is on, saves and stops. **Carry on training**
goes on exactly where the last save left off, also after a restart of the PC.

**Change a setting.** Open the bot's **Settings** or **Rewards** tab, change what you want, and press
**Apply**. If the bot is training, Apply saves it, stops it and starts it again with the change; nothing it
learned is lost. What the bot's networks are built on (team size, network sizes, precision and a few others)
cannot change after the first save: the page marks those settings as fixed.

## Watching your bot

Press **Watch it play** on the bot's page. You choose how long the game is, which save plays and which game
size, and it opens in the 3D match viewer: the arena, the cars, the ball and the boost pads, with the score and
the clock on top. You can use it while the bot trains.

- **Cameras:** Broadcast (from the side, like TV), Ball cam and Car cam behind any car, Top (the whole field
  from above) and Free (drag to look around, wheel to zoom).
- **What the bot thinks:** each car has a card with its boost and speed. Click a card to follow that car and see
  how good its bot thinks the moment is for its team, how sure it was of its move, how random its choices are,
  and the controls it is using. Letters on the card name the mechanics it spotted (aerial touches, dribbles,
  flicks, double taps, flip resets, shots, saves, demolitions).
- **The timeline** under the picture shows every car's view of the moment, with goals, touches and kick-offs
  marked. Click or drag it to jump.
- **View** switches name tags, attention lines, hitboxes and a minimap, and sets the picture's quality: Low,
  Medium, High or Ultra, or Auto, which picks what runs smoothly.
- **Keys:** ] and [ follow the next car and the one before, Tab and Shift+Tab move between the buttons, and
  Space presses the one with the frame around it. Press ? for every key and mouse action.

**Watch live** plays the newest save on and on as you watch: a LIVE badge, the newest moment followed, the last
two minutes on the timeline. Pause or click the timeline to look back, and **Go live** takes you back to now.
While the bot trains, each new save takes over from its next game. Nothing is sent over a network for it.

**To show it to someone,** pass on `watch.html` from the bot's folder (Tools, **Open its folder**): the newest
recording as one page that works offline. The arena's own shapes are Rocket League's files and are not in it, so
on another PC the page draws an arena of its own.

## What can my bot do?

Open the bot's **Tools** and press **Skill check**, then **Run the drills**. The bot plays nine short drills,
most of them alone: touching a resting ball, landing on its wheels, collecting boost, an empty-net shot, a
save, an aerial touch, a kickoff, a 50/50 and a ball off the wall. Each is scored against a bar: what a fresh
bot trained on that one drill alone reaches, or what a simple scripted player reaches. "Over the bar" says
the skill is there, "Not yet" that it is not. Run it again every few hours of training and see the skills arrive
([Measuring your bot](measuring.md)).

## What is in its folder

Tools, **Open its folder** shows everything the bot is made of. You never have to open these files.

| File | What it is |
|---|---|
| `report.html` | Charts of its training, plus any warnings (Tools, **Progress report** opens it). It updates every 2 minutes. |
| `metrics.csv` | Every number in the report, one row per learning update, for your own analysis. |
| `train.log` | A detailed log of every update, and every warning. |
| `settings.toml` | The bot's own copy of its settings. |
| `checkpoints` | Its saves: the newest 5, plus one per billion steps. A save is made every 15 minutes. |

Your own settings files and reward sets are in the `my-settings` folder. Updates never touch it. It is on your
PC only, so copy it somewhere if you want a backup.
