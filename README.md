# NitroLearn

A fast Rocket League bot training framework for Windows (and Linux), built to train bots quickly and to run
them in RLBot v5. Training works, and a trained bot plays real matches in RLBot v5. More features are coming
in later versions.

Website and downloads: <https://nitrolearn.net>

**New here?** Read the quick start below, then the [handbook](docs/guide/README.md): one page per topic, in
plain words. The same pages open inside the dashboard under **Help**.

## Fair play: NitroLearn is not a cheating tool

NitroLearn trains bots for **offline play only**: [RLBot](https://rlbot.org) matches, private matches against
your own bots, bot tournaments, and research into how bots learn.

- **Never use a NitroLearn bot, or anything made with NitroLearn, in online matches against real players.**
  That includes ranked, casual, tournaments and any other online playlist. It is cheating, it ruins the game
  for other people, and it breaks Rocket League's terms of service.
- NitroLearn has no feature for joining online games, hiding from anti-cheat, or controlling the game for you
  online, and none will be added. Requests for such features will be refused.
- Bots made with NitroLearn are meant to run through RLBot, which starts local matches on your own PC.

If you see someone using a bot online, report them in the game.

## Psyonix and Epic Games

NitroLearn is a fan project. It is not affiliated with, endorsed by or sponsored by Psyonix or Epic Games.
Rocket League is a trademark of Psyonix LLC.

If Psyonix or Epic Games has any concerns about NitroLearn, please join this Discord server,
<https://discord.gg/heFPmxNzz8>, and mention **@gamingshorts** in it (rather than sending a friend request).
We will work with you to fix any problem.

## License

NitroLearn is free to use, change and share for **non-commercial** purposes. Selling NitroLearn, or a changed
copy of it, is not allowed. Bots you train with it are yours to do with as you like, as long as you never
use them to cheat online. See [LICENSE](LICENSE) and [BOTS-LICENSE.md](BOTS-LICENSE.md) for the exact terms.

## Help and support

Questions, bugs, or a bot to share: NitroLearn is supported in the NitroLearn Discord server,
<https://discord.gg/MNGn6vKPMC>. The dashboard's **Help** page (in its top band) has the link too.
When you ask, paste the report from the Help page's **Copy a report for Discord** button: it holds
NitroLearn's version, what Check this PC found, the end of the bot's console and its settings, with your
user name and folder names taken out. Look it over before you post it.

## What's new in 1.0.11
- **Bots brought over from RLGym-PPO** no longer play nonsense as another bot's opponent or as a specialist. Their own
  training was right. A specialist made from one before has to be made again, and says so. Other bots: no change.

## What's new in 1.0.10
- **Your bots against each other, the ladder (new):** press **Ladder** in the dashboard's top band, then
  **Play everyone**. Each bot's newest save plays every other bot of its game size and a scripted player, in
  the simulator on your PC, and a table ranks them all on one scale, with how sure each rating is. Every
  match counts and is kept, so you can stop at any time and play more later. See
  [Measuring your bot](docs/guide/measuring.md#your-bots-against-each-other-the-ladder).
- **A ready-trained bot (new):** NitroLearn comes with a 1v1 starter bot that is already trained. Press **Add the
  ready-trained bot…** on the Bots page (**Add a bot that is already trained** if you have none yet) to play
  against it in RLBot right away, or to train it further. See
  [No time to wait?](docs/guide/first-bot.md#no-time-to-wait).
- **Every bot has its own emblem (new):** a sharp two-colour sign instead of a number and a car, so you can
  tell your bots apart at a glance. The bot that trains shows it painted on an arena floor in its colour. It is
  picked once and stays; click it on the bot's page to choose another emblem or other colours. Colours you
  chose before are kept, and nothing about your bots' training or saves changes. See
  [A bot's emblem](docs/guide/dashboard.md#a-bots-emblem).
- **Plainer words in the dashboard:** the first page is now called **Bots** and lists **Your bots**. A bot says
  **Training** or **Idle**, its page counts four steps, and its graphs are under **Charts**.
- **A new look:** the logo and the colours of nitrolearn.net, in the dark and the light look.
- **When training stops, the bot's page says why:** a full disk, a full graphics card, a damaged save or a
  setting that is not allowed, in plain words, with what to do about it.
- **Charts that show more:** a dashed line marks each settings change, two new ranges (the last day, since your
  last change), and a click opens a chart large, where you can zoom in or compare two bots.
- **Keep this PC awake while a bot trains (new, off until you say yes):** on a PC that goes to sleep by itself,
  NitroLearn asks once a bot starts training. See
  [Training overnight or on a laptop](docs/guide/overnight.md).
- **Safer changes:** Apply shows each old and new value, unusual values get a warning, and a removed reward can
  be put back with Undo.
- **Easier to find things:** the search box also reads the handbook, a long list of bots can be searched and
  sorted, and each tab but the Overview has more room.
- **No typing, ever:** everything is a button in NitroLearn's window, setup included. A message says what
  happened, whether anything was lost and what to press, with the technical words behind **Show details** and in
  the report for Discord. New buttons get missing files, repair NitroLearn, bring an RLGym-PPO bot over, make a
  specialist and log in to W&B. The commands are all on one page of the handbook for people who like them.
- **Safer new bots:** a new bot is only made when its settings and arena files are fine. New bots' names use
  letters, digits, `-`, `_` and `.`; bots with other names keep working. The skill check, the report card and
  the import reports are in plain words.
- **Bots with different rules for which actions are allowed no longer play each other** (a bot brought over
  from another program and one made here): one of the two played by the other's rules. NitroLearn now says so.
- **New bots start with a bigger brain:** the 1v1, 2v2 and 3v3 starters now have 3 layers of 512 for the policy
  and the value network instead of 3 of 256, more than 3 times the parameters. Training is slower for it: about
  197,000 steps a second on our test machine instead of 376,000, in a 2v2 set-up. Bots you already have keep
  their own size, and Small in the new-bot wizard is still the old one: the better choice on a PC without a
  graphics card. To go on from a bot you already have, use its **New bot from this one** button, which keeps
  its size: its networks do not fit a new bot made from today's starters.
- **New bots train faster on RTX cards:** a new bot from a starter now uses half precision (FP16) when this PC has
  an NVIDIA RTX card: about 1.2 to 1.5 times as fast on the two cards measured, with no difference seen in what
  it learned. Bots you already have, brought over or copied keep what they have.

## What's new in 1.0.9
- **Training against other bots (new, off by default):** a share of your bot's games can be against another
  bot. **An RLBot bot**: pick any RLBot v5 bot's folder (Nexto, Element, an exported NitroLearn bot) and a
  number of games; NitroLearn runs the bot's own program as RLBot would, inside its simulated games, with no
  Rocket League. **Your own bots**: tick your other bots and a share of games; they play on the graphics
  card at full speed. Both work with self-play, your bot learns only from its own cars, and the new **Other
  bots** charts show the games, the goal share and how often the RLBot bot answered late. How much it helps
  is not measured. In the dashboard: Settings, **Other bots**. See
  [Training against other bots](docs/guide/other-bots.md).
- **More rewards to choose from:** team-play rewards (last man back, double commits, kickoff roles,
  completed passes, team spacing, a penalty for bumping a teammate), the community GigaLearn bots' rewards
  (air dribbles, flip resets and reset shots, dribbles, flicks, kickoff rewards and more), speed gained
  without boost, a simple flick, multi-reset musty goals, and carrying the ball past an opponent with its own
  start. Each has its See more text in the Rewards tab; see [Rewards](docs/rewards.md).
- **Car design for your RLBot bot:** Make RLBot bot has a Car design part: pick the car's body, wheels,
  boost, trail, goal explosion, paints and colours by name, for blue and orange.

The changes in 1.0.8 and earlier are in [What was new in earlier versions](docs/guide/whats-new.md).

## What you need
- Windows 10 or 11 (64-bit), or Linux on a 64-bit Intel or AMD computer.
- An NVIDIA graphics card with 6 GB or more is strongly recommended. Without one, NitroLearn still works, but
  training runs on the processor, many times slower.
- About 10 GB of free disk space (about 2 GB without an NVIDIA card) to install, plus room for your bots'
  saves, and an internet connection while installing.
- To play your bots: Rocket League (from Epic Games or Steam) and RLBot v5, which the installer can get for
  you.

That is all. The installer brings its own Python and everything else NitroLearn needs, and it downloads the
arena shapes (the "collision meshes") for you, so you do not need Rocket League's files to train.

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

The [handbook](docs/guide/README.md) explains each part in more detail.

## Install
**Windows:** download
**[NitroLearn-Setup.exe](https://github.com/AverageCoderx/NitroLearn/releases/latest/download/NitroLearn-Setup.exe)**
and double-click it. **From the zip:** download **Source code (zip)** from the [latest
release](https://github.com/AverageCoderx/NitroLearn/releases/latest), extract it to a short path (like
`C:\NitroLearn`), and double-click `Install NitroLearn.cmd`. **On Linux:** see [Installing on
Linux](docs/guide/commands.md#installing-on-linux).

Everything goes inside NitroLearn's own folder: its own Python, PyTorch and the arena files, with no
system-wide changes. In total about 3.5 GB to download and 10 GB on disk with an NVIDIA card. The parts to
choose, updating, uninstalling and what the installer downloads are in
[Getting started](docs/guide/getting-started.md).

## The handbook
- [Getting started](docs/guide/getting-started.md): what you need, installing, updating, uninstalling.
- [Your first bot](docs/guide/first-bot.md): make a bot, train it, stop it and carry on.
- [Reading the dashboard](docs/guide/dashboard.md) and [the training coach](docs/guide/coach.md).
- [Rewards](docs/guide/rewards.md), [learning from replays](docs/guide/replays.md),
  [exploiters](docs/guide/exploiters.md), [ball prediction](docs/guide/ball-prediction.md),
  [measuring your bot](docs/guide/measuring.md), [multi-model bots](docs/guide/multi-model.md) and
  [more settings](docs/guide/more-settings.md).
- [Playing your bot in RLBot](docs/guide/rlbot.md), [sharing bots](docs/guide/sharing.md),
  [bringing a GigaLearn bot over](docs/guide/gigalearn.md) and
  [bringing an RLGym-PPO bot over](docs/guide/rlgym.md).
- [Troubleshooting](docs/guide/troubleshooting.md), [FAQ](docs/guide/faq.md),
  [glossary](docs/guide/glossary.md) and [all commands](docs/guide/commands.md).
- [What was new in earlier versions](docs/guide/whats-new.md).

## For developers
`& ".\Install NitroLearn.cmd" -Dev` in PowerShell (Linux: `bash install.sh --dev`) builds NitroLearn from
its code with the test tools, Rust in `.tools` included (on Windows it also needs Microsoft's C++ build
tools, see [What it does not install](docs/guide/getting-started.md#what-it-does-not-install)). `powershell -ExecutionPolicy Bypass -File tools\check.ps1` (Linux: `bash tools/check.sh`)
runs every code check and test. How the parts fit together: `ARCHITECTURE.md`; benchmarks: `benchmarks/`.

Without a graphics card, training runs on the processor (many times slower) with `device = "cpu"` or
`"auto"` in `[run]`.
The collision meshes are Rocket League assets and never travel with the repository: `nitro fetch-meshes` puts
the copy from the official RLGym package (PyPI) in `collision_meshes/` (checked by hash; git ignores it).
Without them every test that simulates a game skips itself, and the check scripts print how many did.

The release's ready-made files come from `.github/workflows/release.yml` on a version tag (`v<version>`):
the core as an abi3 wheel per platform and the programs (`nitro_bot`, `nitro-replicar`, `replicar`) with a
`prebuilt.json` that records the code each was built from. The installer uses them only while that matches
the folder's code; otherwise it builds from the code.
