# NitroLearn

Train your own Rocket League bot, watch it learn, and play against it. For Windows and Linux.

You press **Make your first bot**, give it a name, and it starts to learn. After a minute you can watch it, badly driving
around like every new bot. With a good graphics card it plays after a day or more. You never type a command and never write
code, unless you want to.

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

## What's new in 1.0.13
- **Your first bot needs only a name.** You can watch it after about a minute, and its page says what it can do by now. A
  trained bot to look at comes with NitroLearn.
- **Is it getting better?** **Measure it** plays a bot against its earlier saves and gives a straight answer: yes, no, or no
  clear change. The bot's page also says what changed since you last looked.
- **Play against it** with one press: NitroLearn starts RLBot, RLBot starts Rocket League, and you are on the field.
- **Teach it something:** pick aerials, flicks, dribbles or another goal, and the rewards and the practice for it are added.
  **Show me a play** shows in a real game when a reward pays. Rocket League training packs work as practice too.
- **Undo nearly everything:** settings you changed, a save you want back, a bot you deleted.
- **Its best plays** are found for you. Save a clip as a video, or send a whole game as one page.
- **Teach a bot with replays** looks through your replays first and leaves out the broken ones.
- **Bring a bot over** from GigaLearn or RLGym by choosing its folder, with the rewards you wrote yourself.
- **What can my PC do?** says how much a bot can train here in a day, and what would help most.
- **What do you want?** in the settings: say what bothers you, and see the few settings that change it.
- **Many bots?** Sort them into folders, and move or delete several at once.
- **After a power cut,** one press starts every bot again that was training. An update goes in all at once or not at all.

Your bots train on as before. The smaller things, and 1.0.12 and earlier, are in
[What was new in earlier versions](docs/guide/whats-new.md).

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
2. **See one play (optional):** press **Watch a bot play**. A 1v1 bot that comes with NitroLearn, already trained,
   plays live in the 3D viewer. Close it with Esc.
3. **Make your own:** press **Make your first bot**, give it a name and press **Make it and start training**. The
   brain that suits your PC is chosen for you. After about a minute it has its first save, and **Watch it play**
   shows it live: it drives at random, like every new bot. Training goes on when you close the window; open
   NitroLearn again to see how it is doing, and press **Stop and save** to stop it.
4. **How long?** A new 1v1 bot usually goes for the ball after 2 to 4 million steps: a few minutes, also on a PC
   without an NVIDIA card (measured on one with 4 processor cores and the Small brain; an old laptop takes
   longer). Its page says what it does by now and what comes next. Before it is fun to play against it needs many
   hours: a day or more with an NVIDIA card, many times longer without one.
5. **Play against it:** on the bot's page, press **Play against it**, then **Play**. NitroLearn starts RLBot, RLBot opens
   Rocket League (from Epic Games or Steam; it must be installed), and you are on the field with your bot. If RLBot is
   not on this PC yet, the window offers to set it up.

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
