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
you [pack the bot](sharing.md#keep-training-it-pack-it) for another computer; an automatic emblem is picked
anew there.

**Colours you chose earlier are kept**, together with an emblem picked for the bot. On the dark or the light
page a colour that would be hard to see is shown a little lighter or darker; your choice itself stays the same.
The emblem is only for show: it changes nothing about how the bot trains or plays.

## Making a bot

**Your first bot** needs only a name: the rest is chosen for you, and **Make it and start training** does both at
once. **Choose everything myself** there, and **+ New bot** from then on, is four steps: the kind of bot (a 1v1, 2v2 or 3v3 starter, the
GCO starter (an untested design that learns from goals alone), learning from your
replays first, or starting from one of your bots), its name with its emblem and colours, its brain size
(four sizes with their parameter counts, or Custom for every detail), and a review that lists what is fixed
after its first save. **Make it and start training** starts it at once; **Only make it** leaves it for you to
change its rewards first.

For its first 100 million steps a new bot's **Overview** says on top what it does by now (it drives at random, it goes
for the ball, it shoots) and what comes next.

## Finding anything

**The search box** in the top band (Ctrl+K) finds bots, pages, the open bot's settings (by their plain name,
by their name in the file such as `ppo.policy_lr`, or by a word of their explanation), the answers of this
handbook, and actions: type "stop" while a bot trains to stop it from any page.

## A bot's page

- **The header:** start or carry on training, stop it (it saves first), **Watch it play** and **Play
  against it** in Rocket League. The other tabs show it as one row: the bot, its state, the buttons and what is next.
- **What changed lately**, at the top of the Overview once the bot has a save, answers "what happened since I
  was here?": what it does more or less of since you last looked, a day or a week ago, or since your last
  change; what you changed; how long it trained. Beside it, **Next** says the most useful next thing to do.
  [Below](#what-changed-lately) is how it decides. A new bot shows its four steps there instead (set up,
  training, watch it play, play against it).
- **Overview:** charts of its reward, speed, randomness, value prediction, touches and game length, each with a
  line saying which way is good; point at a chart to read a value, and switch between all of its training, the
  last day, the last hour and the last 10 minutes. A dashed line marks each settings change; point at it to read
  it. Click a chart to open it large: drag over a part to zoom in, double-click to see it all again, and
  **Compare with...** draws another bot's line in it.
  [Reading the charts](#reading-the-charts) below says what each one tells you.
  Above them the [coach's](coach.md) hints, when its training looks flat, farmed, too certain or held back.
  Beside them, **Saves** lists every save of the bot, lets you keep one, and takes the bot back to an earlier one
  ([Going back to an earlier save](#going-back-to-an-earlier-save)); **Skills** shows what it can do, in four
  stages; and the most used tools stand under that.
- **Practice:** what its training games are like. **Starts:** how they begin: a kickoff, a practice moment,
  or the shots of a Rocket League training pack by its code. **Lessons:** other bots teach it a
  move. **Replays in training:** it copies players' games while it trains.
- **Tools**, each with one line saying what it does: **Is it getting better?** (matches and nine
  short drills), test the newest save against an older one or another bot, compare two
  settings, make a wider copy of the bot (**Change the network's size** makes a new bot and leaves this one
  alone), make its RLBot bot, check a settings file, make a new bot from this one, pack it for another
  computer, its progress report and its folder. Results show in the tool and its output goes to the Console
  tab. One heavy tool runs at a time, and never beside that bot's own training. For a test, a
  skill check or a report card a bot that trains saves and stops, and carries on by itself afterwards.
- **Watch it play** opens the 3D match viewer inside the dashboard window: the bot against itself, an earlier
  save or another of your bots, live or as a recorded game. **Find its best plays** picks the best moments of 20
  minutes of play by itself. **Keep** holds a recorded game, and **Send…** makes a page of it for someone else.
  See [Watching your bot](first-bot.md#watching-your-bot).
- **Rewards:** **Teach it something** adds the rewards and practice games for a goal such as aerials or flicks
  ([Rewards](rewards.md#teach-it-something)). Below it every reward with a search box: switch it on or off (an
  off reward stays in the settings for later), its weight and own settings, zero-sum with team spirit, **Show me a
  play** (a real game at the moment it pays most), **More** (what it pays, the exact explanation, a note), and
  **+ Add reward** to pick another from the list with
  what each pays for. A reward you removed by mistake comes back with **Undo** in the message at the bottom.
  Beside them, **what each reward pays**: each reward's share of all reward paid over the last minute (or 10
  minutes, or hour) of training, ranked, with a warning when one reward makes up over 90% (the bot may be
  farming it) or its share at least doubles.
- **Settings:** in plain-named groups with **Basics** first (the few settings most people change); **Show
  advanced** reveals the rest and the settings' names in the file, and a search box looks through all of them.
  Many say what happens when they go higher or lower. **More** opens the long explanation, the **exact
  explanation** (its name in the file, type, default, limits, and the line for the settings file) and a note you
  can write. **Put it back** stands where yours differs from the starter's value.
  Self-play has its own on/off card. A change waits (marked, with what it was) until you press **Apply**:
  change as many as you like, then one Apply writes them all. If the bot is training, Apply saves it, stops it
  and starts it again with them; nothing it learned is lost. Settings its trained networks depend on (sizes,
  team size, observation) are marked fixed: make a new bot from this one to change them. A value that is
  unusual gets a warning beside the waiting change, saying what it may do; you can still apply it.
  A setting that needs another one offers a button that sets both. Settings that belong to something that is off
  are folded away.
  - **What do you want?** Pick what should be different ("It got worse", "My training runs too slowly", "Its saves
    fill my disk") and get the two or three settings that change it, with a value to try. Typing it in the search
    box works too.
  - **Changes you made** keeps every Apply: when, at how many steps, what it was and what it became. **Go back to
    before this** makes the earlier settings wait for Apply, also while the bot trains. **Undo** in the message
    after Apply is the quick way for the newest one.
  - **Compare** lists only what another of your bots, or a starter, has otherwise: settings, rewards, starts and
    lessons. **Take over** makes one of them, or all of them, wait for Apply.
- **Console:** what happened, live: starts, saves, tests, warnings and the newest numbers. **Everything** shows every
  line its training and tools print. **Notes:** anything to remember about it.

Training started from the dashboard keeps going when you close the window; open it again to see it. One
dashboard is open at a time: starting it again brings the open window to the front. Dark by default; a button
switches to light.

## What changed lately

The report holds the newest stretch of the bot's training against the stretch before the moment you compare
with, and names only what changed by more than the bot's own ups and downs. "No clear change" means just
that: nothing stood out, not that the bot stands still.

The counts (goals, shots, touches) come from its training games, where it plays against itself. A better
defence means fewer goals, so more is not always better. **Play it against its save from then** settles it:
the newest save and the old one play each other, and you see who takes more of the goals. When its strength or
its skills were measured since then, the report says "It got better" or "It got worse" from those.

Press a number to see its chart. "Since you last looked" starts anew when you were away for half an hour.

## Going back to an earlier save

When a bot plays worse than it did (a reward that turned out badly, say), take it back to a save from before.
**Saves**, beside the charts on its Overview, lists every save with its date, its size, how strong the bot was
(when it is [measured](measuring.md)) and what you changed after it. You can **Watch** a save, or **Test it**: the
newest one plays it, and you see who takes more of the goals.

**Keep a save you like.** The newest five saves stay, and the first of every billion steps; the others go by
themselves as new ones come. **Keep** holds on to one for good, with a few words of yours, such as "before I
taught it flicks".

To go back, press **Go back to here** on the save you want (a bot that trains is saved and stopped first):

- **Nothing is deleted.** What the bot learned after that save (its later saves, chart lines, ratings, past
  versions and [exploiters](exploiters.md)) moves into a `set-aside` folder inside the bot's folder. **Put it
  back**, at the foot of the list, undoes it, also after you trained on: what it trained since is then set
  aside in its place, so you can go back and forth between the two. Files you put in that folder yourself
  (recordings, notes) stay there.
- **Which settings it trains with is up to you.** When the settings changed since that save, it lists what
  changed and asks: the settings that save was made with, or today's.
- **It does not start by itself.** Press **Carry on training** when you are ready.
- **With W&B on**, it goes on in a new W&B run, and the one so far stays there as it is. Putting training back
  goes on in the run it had then.

Going back frees no disk space: the list says how much is set aside. **Delete it for good** frees it, after
asking. You can also delete only some of the saves in its `set-aside` folder yourself: **Put it back** then
brings back the rest, and says first what is missing. If the PC is switched off half way,
nothing is lost: the list offers **Finish**, and starting the bot finishes it first. Packing a bot leaves its set-aside training here.

## The Ladder

**Ladder** (in the top band) ranks your bots by matches against each other: **Play everyone** plays them, and
the table is made to be shared as a picture (Windows key + Shift + S takes one). What the numbers mean is in
[Measuring your bot](measuring.md#your-bots-against-each-other-the-ladder).

## The top band

**Check this PC** (in the top band) looks at everything NitroLearn needs and says what is wrong, with a button
that puts it right where there is one. It also reads your bots: a settings file with a mistake, a damaged newest
save, or a bots folder NitroLearn cannot write in shows up there. **Open RLBot** starts RLBot, and the first time says what RLBot is for
and asks where its program is. **App settings** has the look, where RLBot is, whether this PC [stays
awake](overnight.md) while a bot trains, and an About block with the version and the licences of what comes
with NitroLearn. **Help** holds this handbook, a **Copy a report for Discord** button, and where to ask for
help, report a bug or suggest an idea (the NitroLearn Discord server). Nothing in the dashboard listens on a
network port.

**What can my PC do?** On the same page, **Test my PC** trains throwaway 1v1 bots of each brain size for about a
minute and keeps nothing of them. It then says how many steps a day a bot trains here, which brain suits this PC, how
much of the graphics card's memory each takes, and the one change that would help most. Every number says how it is
known: **Measured** (timed on your PC just now), **Calculated** (worked out from what was timed) or **Guess**. Test
again after a change: the last result stays beside the new one.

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

The console warns in plain words when one of these goes wrong, and the [coach](coach.md) reads them for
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
