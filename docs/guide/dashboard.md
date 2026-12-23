# Reading the dashboard

The dashboard is NitroLearn's window, and it does everything: open it with **NitroLearn** in the Start menu.

## Your bots

**The Bots page** shows the bot that is training on top, with its steps, speed and saves and the two buttons
you need most (**Stop and save**, **Watch it play**). Under it a short **Getting set up** checklist (this PC,
the arena files, your first bot, where RLBot is) that goes away once everything is done, and then **Your bots**:
every other bot as a row with the one button that fits it (Start training, Carry on, See progress, Fix
settings). Each bot has its own [emblem](#a-bots-emblem), so you know it at a glance. With many bots, a box
above the list finds one by its name, and another sorts them.

## A bot's emblem

An emblem is a small two-colour sign that NitroLearn picks for a bot. You see it wherever the dashboard shows
the bot; on the big card of the bot that is training, and at the top of a bot's Overview, it is painted on the
floor of an arena. It is picked once and then stays: adding, renaming or deleting bots never changes it. With
many bots an emblem can be used again, in other colours or with its two colours swapped.

**To change it,** click the emblem at the top of the bot's page. Choose another emblem (a small corner shows
which ones your other bots use), one of the ready-made colours or two colours of your own, look at the
preview, and press **Save**. The two colours must be different enough to tell apart. **Back to the automatic
one** undoes your choice. You can also choose the emblem while you make a new bot. Your choice goes along when
you [pack the bot](sharing.md#to-keep-training-it-pack-it) for another computer; an automatic emblem is picked
anew there.

**Colours you chose earlier are kept**, together with an emblem picked for the bot. On the dark or the light
page a colour that would be hard to see is shown a little lighter or darker; your choice itself stays the same.
The emblem is only for show: it changes nothing about how the bot trains or plays.

## Making a bot

**+ New bot** is four steps: the kind of bot (a 1v1, 2v2 or 3v3 starter, the
[GCO starter](first-bot.md#your-first-training-run) (an untested design that learns from goals alone), learning from your
replays first, or starting from one of your bots), its name with its emblem and colours, its brain size
(four sizes with their parameter counts, or Custom for every detail), and a review that lists what is fixed
after its first save. The bot is made but not started, so you can set up its rewards first.

## Finding anything

**The search box** in the top band (Ctrl+K) finds bots, pages, the open bot's settings (by their plain name,
by their name in the file such as `ppo.policy_lr`, or by a word of their explanation), the answers of this
handbook, and actions: type "stop" while a bot trains to stop it from any page.

## A bot's page

- **The header:** start or carry on training, stop it (it saves first), **Watch it play** and **Make RLBot
  bot**. Under it four steps (set up, training, watch it play, play it in RLBot) show how far the bot is, and
  a **Next** board says the most useful next thing to do. Below them it says why its last training stopped, and
  warns when the bot plays clearly worse than at its best or seems to collect rewards instead of scoring. The
  other tabs show it as one row: the bot, its state, the buttons and what is next.
- **Overview:** charts of its reward, speed, randomness, value prediction, touches and game length, each with a
  line saying which way is good; point at a chart to read a value, and switch between all of its training,
  since your last change, the last day, the last hour and the last 10 minutes. A dashed line marks each settings
  change; point at it to read it. Click a chart to open it large: drag over a part to zoom in, double-click to
  see it all again, and **Compare with...** draws another bot's line in it.
  [Reading the charts](#reading-the-charts) below says what each one tells you.
- **Coach:** a plan in four stages (basics, shooting, air play, duels and reads) read from its skill checks, with "ready for
  the next stage" when it gets there, and hints when its training looks flat, farmed, too certain or held
  back by its learning rate. Suggestions only; see [The training coach](coach.md).
- **Tools** (beside the charts and as a tab), each with one line saying what it does: test the newest save
  against an older one, a skill check (nine short drills), a report card against scripted players, compare two
  settings, make a wider copy of the bot (**Change the network's size** makes a new bot and leaves this one
  alone), make its RLBot bot, check a settings file, make a new bot from this one, pack it for another
  computer, its progress report and its folder. Results show in the tool and its output goes to the Console
  tab. One heavy tool runs at a time, and never beside that bot's own training.
- **Watch it play** opens the 3D match viewer inside the dashboard window. **Watch live:** the newest save
  plays on and on, and while the bot trains each new save takes over (it runs on the processor, not the
  graphics card). **Record a game:** 30 seconds to 5 minutes, at any game size the bot can play, with the
  newest or an older save. The last five recordings are kept in the bot's `recordings` folder, and `watch.html`
  in the bot's folder is the newest one as a page you can pass on (there it draws a generated arena).
- **Rewards:** every reward with a search box: switch it on or off (an off reward stays in the settings for
  later), its weight and own settings, zero-sum with team spirit, a note, **See more** and a **Nerd
  explanation** (the block for the settings file), and **+ Add reward** to pick another from the list with
  what each pays for. A reward you removed by mistake comes back with **Undo** in the message at the bottom.
  Beside them, **what each reward pays**: each reward's share of all reward paid over the last minute (or 10
  minutes, or hour) of training, ranked, with a warning when one reward makes up over 90% (the bot may be
  farming it) or its share at least doubles.
- **Settings:** in plain-named groups with **Basics** first (the few settings most people change); **Show
  advanced** reveals the rest, and a search box looks through all of them. Every setting has its explanation,
  **See more**, a **Nerd explanation** (its name in the file, type, default, limits, and the exact line for
  the settings file), **Put it back** where yours differs from the starter's value, and a note you can write.
  Self-play has its own on/off card. A change waits (marked, with what it was) until you press **Apply**:
  change as many as you like, then one Apply writes them all. If the bot is training, Apply saves it, stops it
  and starts it again with them; nothing it learned is lost. Settings its trained networks depend on (sizes,
  team size, observation) are marked fixed: make a new bot from this one to change them. A value that is
  unusual gets a warning beside the waiting change, saying what it may do; you can still apply it.
- **Console:** what its training and tools print, live. **Notes:** anything to remember about it.

Training started from the dashboard keeps going when you close the window; open it again to see it. One
dashboard is open at a time: starting it again brings the open window to the front. Dark by default; a button
switches to light.

## The Ladder

**Ladder** (in the top band) ranks your bots by matches against each other: **Play everyone** plays them, and
the table is made to be shared as a picture (Windows key + Shift + S takes one). What the numbers mean is in
[Measuring your bot](measuring.md#your-bots-against-each-other-the-ladder).

## The top band

**Check this PC** (in the top band) looks at everything NitroLearn needs and says what is wrong, with a button
that puts it right where there is one. **Open RLBot** starts RLBot, and the first time says what RLBot is for
and asks where its program is. **App settings** has the look, where RLBot is, whether this PC [stays
awake](overnight.md) while a bot trains, and an About block with the version and the licences of what comes
with NitroLearn. **Help** holds this handbook, a **Copy a report for Discord** button, and where to ask for
help, report a bug or suggest an idea (the NitroLearn Discord server). Nothing in the dashboard listens on a
network port.

## Resources

**Resources** (in the top band) is the library: **Add a file…** takes a settings file, a reward set (a file
with only `[[rewards]]` blocks) or a Rust file, recognises which it is (and says why when NitroLearn cannot
use one: C++ files and Python files are refused with the reason), and remembers where it is. Settings files,
with your files in `my-settings` and the presets, are starting points in the new-bot form; reward sets load
into a bot from its Rewards tab, which can also save its rewards as one (into `my-settings\reward-sets`).
Notes can go on every file and on the built-in rewards, observations and the action table. **Rewards of your
own** are written in Rust ([Your own rewards](../your_own_rewards.md) shows how, starting from an example) and
compiled into NitroLearn by the Resources page's **Build** button (a few minutes); then they are in every
bot's Add reward list. **84 more rewards come with it**, in every bot's Add reward list, and 8 reward sets are
in Load a reward set; [the list of rewards](../rewards.md) says where each came from. Your own observation
builders and action parsers come later.

## Reading the charts

Each chart on the Overview tab has a line saying which way is good. What they tell you, in short:

| Chart | What it shows | What to look for |
|---|---|---|
| Reward | what the bots are paid per step | rising early on; flat later is normal in self-play (it plays a better opponent too) |
| Speed | agent steps a second | steady; a sudden drop means something else is using the PC or the card |
| Randomness | how random its choices are (1 any move, 0 always the same) | falling slowly; near 0 it has stopped exploring |
| Value prediction | how well it predicts how a moment will go (1 perfect, 0 no better than the average) | rising towards 1; below 0 for long is a warning |
| Touches | ball touches per car and minute | rising in the first hours |
| Game length | how long its games last | falling as it learns to score; rising a lot can mean farming |

The console warns in plain words when one of these goes wrong, and the [Coach](coach.md) tab reads them for
you.

## Following a run
The report (`report.html`) and `metrics.csv` show how learning goes; two more ways to look:

**What the bots do:** besides the rewards, the report charts what the bots actually do each iteration:
ball touches per minute, time in the air, speed, speed toward the ball, boost held, and time spent
supersonic or demolished. If the rewards climb while these look wrong, the bots have found
a way to be paid without playing.

**The console report:** a starter's **Console** tab shows a full report every 10 seconds while training: the
speed and where each iteration's time goes, the reward and each reward's part, how the policy and value
learn, what the bots do, self-play, the bot the run started from, the next save and new
warnings. A copy of replays in the large mode shows one for every round (replays learned, losses,
agreement with the players, speed, time left). **What the console shows** (Settings, Saving and the run) can be
one short line instead.

**Charts on Weights & Biases (optional):** NitroLearn can also send the bot's numbers to wandb.ai, where you can
watch them from any device and put bots side by side.
1. Make a free account at wandb.ai.
2. In the bot's **Settings** tab, open **Tracking** and press **Log in to W&B…**. It opens the page with your
   key; copy the key, paste it and press **Log in**. This is needed once on this PC.
3. Turn on **Send the numbers to Weights & Biases**, give the project a name if you like, and press **Apply**.

It works for every kind of training: from scratch, carried on, started from another bot, and every copy of
replays. It also sends the time each part of an iteration takes and how far each update moves the networks.
Training is the same with or without it, and if W&B stops working the bot keeps training and `metrics.csv`
keeps every number. Without internet (or before you log in) the numbers are kept on this PC; **Send what is
missing** sends them later, together with whatever the bot did before the charts were on. Use it while that
bot is not training. **Send while training or later** can keep them on the PC always. W&B keeps your key on
this PC; it never goes in the settings file. While a bot sends, W&B's helper program talks to it through a
port on this PC that only this PC can reach.
