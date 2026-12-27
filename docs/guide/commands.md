# All commands

**You never need this page.** NitroLearn's window does everything on it. The commands are here for people who
like to type, for scripts, and for computers without a screen. This is the only page of the handbook with
commands, and it has all of them.

**How to type them:** on Windows, open PowerShell in NitroLearn's folder and type the commands as shown. On
Linux, type `./nitro.sh` instead of `.\nitro`. `NAME` is a bot's name, `SETTINGS` a settings file. Add
`--help` to any command for its options with their defaults.

## The whole list

| Command | What it does | In the window |
|---|---|---|
| `.\nitro dashboard` | Opens NitroLearn's window. | The Start menu's NitroLearn |
| `.\nitro doctor` | Checks this PC: Python, PyTorch, the graphics card and its driver, NitroLearn's core, the arena files, room on the disk and more, and how to fix what is wrong. | Check this PC |
| `.\nitro pc-test` | Trains throwaway bots of each brain size for about a minute and keeps how many steps a day this PC trains. | Check this PC, Test my PC |
| `.\nitro update` | Updates NitroLearn; your bots, settings, replays and saves stay. | App settings, Update now |
| `.\nitro rebuild` | Builds NitroLearn again with your own Rust rewards. | Resources, Build |
| `.\nitro install-rlbot` | Windows: downloads RLBot v5's own installer and opens it. | Install RLBot v5 |
| `.\nitro fetch-meshes` | Downloads the arena files. | Check this PC, Get the arena files |
| `.\nitro fetch-recordings` | Downloads the five real-game recordings RocketSim ships (119 MB). | By itself, the first time they are needed |
| `.\nitro check-settings SETTINGS` | Checks a settings file and lists every mistake with its line number. | Tools, Check a settings file |
| `.\nitro new SETTINGS --name NAME` | Makes a bot without starting it. | + New bot |
| `.\nitro train SETTINGS --name NAME` | Makes a bot and starts training it. | + New bot, then Start training |
| `.\nitro resume NAME` | Trains on from the bot's last save. | Carry on training |
| `.\nitro carry-on` | Starts every bot again that a crash or a restart of the PC stopped, when its settings ask for that. | Start again by itself after a crash or restart (Settings) |
| `.\nitro copy-save NAME` | Saves a bot's unfinished copy of replays as its save. | By itself |
| `.\nitro reward-check NAME` | Plays the bot, learning nothing, and says what each reward would pay it. | Rewards, Try these rewards |
| `.\nitro reward-play NAME --rewards FILE` | Finds the moments a reward pays most in real games, or in a game the bot plays (`--own`). | Rewards, Show me a play |
| `.\nitro get-replays` | Downloads ranked replays by SSL players and converts them. | Resources, Download replays |
| `.\nitro convert-replays FOLDERS` | Converts replays ahead of a later copy. | Resources, Converted replays |
| `.\nitro pretrain SETTINGS RECORDINGS` | Teaches a new bot to copy recorded games. | + New bot, Learn from my replays first |
| `.\nitro wandb NAME` | Sends a bot's numbers to Weights & Biases. | Settings, Send what is missing |
| `.\nitro watch NAME` | A game of the bot's newest save in the 3D viewer. | Watch it play |
| `.\nitro score-replay NAME GAME` | Pays every player of a real game with the bot's rewards. | Watch it play, More |
| `.\nitro practice NAME FILE` | Adds a moment to the bot's training starts. | The viewer's Practice this moment |
| `.\nitro eval NAME` | Plays the newest save against an older one or another bot. | Tools, Test it against another |
| `.\nitro skills NAME` | Scores the newest save on nine short drills. | Tools, Skill check |
| `.\nitro measure NAME` | Plays the newest save against its earlier ones and four scripted players, and runs nine drills. | Overview, Measure it |
| `.\nitro gauntlet NAME` | Plays the newest save against four scripted players. | Tools, Report card |
| `.\nitro ladder` | Rates your bots by matches against each other. | Ladder |
| `.\nitro strength NAME` | Prints the bot's ratings against its anchor saves. | Overview, the Strength chart |
| `.\nitro paused NAME skills NAME` | Runs a command on a bot that trains: it saves and stops for it, then carries on (`--hold STEPS`: a save the command needs). | Tools, on a bot that trains |
| `.\nitro surgery NAME --widen 2` | Makes `NAME-x2`, the same bot with wider networks. | Tools, Change the network's size |
| `.\nitro ab A.toml B.toml` | Compares two settings files. | Tools, Compare two settings |
| `.\nitro export NAME` | Makes the bot's RLBot folder, `bots\NAME`. | Make RLBot bot |
| `.\nitro play-match NAME` | Plays a match in Rocket League against the bot, offline (`--versus itself`, `--minutes 0` and more: `--help`). | Play against it |
| `.\nitro pack NAME` | Puts a bot in one file for another computer. | Tools, Pack into one file |
| `.\nitro unpack FILE` | Adds a packed bot. | Bots, Add a packed bot… |
| `.\nitro import-gigalearn` | Brings a GigaLearn bot over. | + New bot, Bring a bot over |
| `.\nitro import-rlgym` | Brings an RLGym-PPO bot over; `--fresh` makes a new bot with the rewards of one whose networks cannot come. | + New bot, Bring a bot over |
| `.\nitro specialist` | Makes, checks and adds specialists for lessons. | A bot's Lessons tab |

Most commands take `--runs FOLDER` when your bots are not in NitroLearn's `runs` folder. A mistyped bot, file
or command gets a suggestion.

## Training

```powershell
.\nitro train configs\presets\1v1_starter.toml --name my-first-bot
.\nitro resume my-first-bot
```

The presets are in `configs\presets`. The console shows a progress line every 10 seconds (or a report, with
`console = "report"` under `[run]`). **Press Ctrl+C once** to stop: the bot finishes its update, saves and
stops. Press it twice to quit at once without saving.

| Option | What it does |
|---|---|
| `--steps N` | Stops and saves once the bot has this many agent steps in all. |
| `--from BOT` | Starts from another bot's trained networks (transfer learning). It writes that bot's layer sizes into the new bot's settings and says so. `[start_from]` in the settings picks which parts. |
| `--from-at STEPS` | That bot's save at these steps, not its newest. |
| `--then-train` | For a bot that copies replays first: trains straight after the copy instead of stopping once it is saved. |

To change a setting, stop the bot, edit `runs\NAME\settings.toml`, check it with `.\nitro check-settings
runs\NAME\settings.toml`, and resume.

## Watching

```powershell
.\nitro watch my-first-bot
.\nitro watch my-first-bot --live --follow
.\nitro watch my-first-bot --kickoffs --against my-first-bot@50000000
.\nitro watch my-first-bot --kickoffs --vs-bot C:\bots\Nexto
.\nitro best-plays my-first-bot --minutes 20
.\nitro score-replay my-first-bot "D:\Replays\some game.replay"
```

| Option of `watch` | What it does |
|---|---|
| `--at STEPS` | An older save (the step counts are the folder names in `runs\NAME\checkpoints`). |
| `--seconds N` | How long the game is (60). |
| `--seed N` | Another game. |
| `--fps N` | Pictures a second, up to 120 (every physics tick). |
| `--team-size 1` to `4` | Another game size, for bots that can play it. |
| `--follow` | Every new save plays a new game, and the open page shows it from its next game on. |
| `--against NAME` or `NAME@STEPS` | Another of your bots, or a save of one, drives Orange. |
| `--kickoffs` | A match from kick-offs instead of the bot's training starts. |
| `--live` | Plays on and on in a window of its own until you close it. Nothing is served on a port. |
| `--rewards` | A chart of what each reward paid, under the game. |
| `--moments` | Keeps every car's exact state, so the page can save a moment to practise. |
| `--no-open` | Does not open the page. |

`score-replay` takes `--seconds`, `--fps`, `--no-open` and `--rewards FILE` (the rewards of a reward set or a
settings file in place of the bot's own). `best-plays` plays many minutes at full speed and keeps the best moments
as `best_plays.nlrec` in the bot's folder; Watch it play shows them.

**Moments to practise:** the page saves a small file in your Downloads folder. This adds it, or a moment
straight from the last recording:

```powershell
.\nitro practice my-first-bot practice-20250101120000.csv --weight 0.2
.\nitro practice my-first-bot --at 12.5 --car 0
```

`--recording FILE` takes the moment from another recording, and `--group LABEL` names it. The moments go into
`practice_starts.csv` in the bot's folder and count from its next start.

## Measuring

**Against an older save or another bot:**

```powershell
.\nitro eval my-first-bot                       # against its oldest save
.\nitro eval my-first-bot --vs-at 50000000      # against its save at 50M agent steps
.\nitro eval my-first-bot --vs other-bot        # against another bot's newest save
```

| Option of `eval` | What it does |
|---|---|
| `--at STEPS` | This bot's save at these steps, not its newest. |
| `--games N` | Points to play (512). |
| `--both-ways` | Plays the points as Blue, then as many as Orange from the same starts. The starts can favour one colour, so use it for a number to keep. |
| `--log` | With `--both-ways`: adds the result to `runs\NAME\evals.csv`. |
| `--as-bot` | Both sides always take their likeliest move, as the RLBot bot does. |
| `--blue-temperature T`, `--orange-temperature T` | How random each side is: 1 as in training, 0 its likeliest move. |
| `--team-size N` | Another game size, when both bots can play it. |
| `--max-seconds N` | Ends a point without a goal after this long. A bot whose games have no time limit needs it. |
| `--seed N` | The same seed plays the same games. |

**The skill check:** `.\nitro skills my-first-bot`. `--weak` also prints where the bot does worst (kept in
`weakness.json`), `--at STEPS` checks an older save, `--tasks shot save` only some drills, `--games N` sets the
situations a drill (512), and `--seed N` picks others. `--temperature 0` scores the bot taking its likeliest
move; those rows go to `skills_likeliest.csv`, so `skills.csv` stays one series.

**Is it getting better?** `.\nitro measure my-first-bot` plays its newest save against its earlier saves and the
scripted players, then the drills, and keeps every result in `measured.jsonl` in the bot's folder. `--points N` sets
the points a match (200), `--situations N` the situations a drill (256).

**The report card:** `.\nitro gauntlet my-first-bot`, with `--at STEPS`, `--opponents chaser goalie` (only some;
`idle` is a player that does nothing), `--games N` (points against each, 200) and `--seed N`.

**The ladder:**

```powershell
.\nitro ladder play --everyone
.\nitro ladder show
.\nitro ladder add my-first-bot@50000000
.\nitro ladder add --scripted goalie
.\nitro ladder remove my-first-bot@50000000
```

`play` without `--everyone` plays the pairs whose result tells the most; `--matches N` says how many (10), and
`--add NAME` puts that bot on the ladder first. With `--everyone`, `--without NAME` leaves a bot out and
`--team-size N` plays one game size only. `--games N` is the points a match (100). `ladder add --name TEXT`
gives an entry its own name.

**The strength chart's numbers:** `.\nitro strength my-first-bot`.

## Comparing two settings

```powershell
.\nitro ab a.toml b.toml --task ball_touch     # learning, on a short practice task (30 min to 2 h)
.\nitro ab a.toml b.toml --speed               # training speed (a few minutes; leave the PC alone)
```

The tasks: `ball_touch`, `recovery` (land on the wheels), `boost_pickup`, `kickoff`, `shot` (empty net),
`save`, `aerial_touch`, `touch_mix` (half ground touches, half aerial ones), `kickoff_duel`, `fifty_fifty` and
`wall_read`. If it stops, run the same command again to carry on.

| Option | What it does |
|---|---|
| `--seeds N` | Bots trained for each file (10). |
| `--with-rewards` | The two files' rewards replace the task's, to compare two reward designs. |
| `--also-likeliest` | Also scores each bot taking its likeliest move, as the RLBot bot plays; the sampled score still decides. |
| `--likeliest-decides` | Makes that score decide, written into the plan before the first run. Use one of these two for settings that change how random a bot is. |
| `--checkpoints K` | Also scores each bot at K points of its training, to see which learns faster. |
| `--decide auc --auc-smallest X` | The learning curve decides, with X the smallest difference that matters. |
| `--steps N` | Agent steps a run trains. |
| `--repeats N` | With `--speed`: runs for each file (6). |
| `--name TEXT`, `--folder FOLDER` | The comparison's name, and where results go (`ab`). |

## Bigger networks

`.\nitro surgery my-first-bot --widen 2` makes `my-first-bot-x2`; carry on with
`.\nitro resume my-first-bot-x2`. `--widen 3` makes them three times as wide, `--as NAME` names the new bot,
and `--at STEPS` widens an older save.

## Replays and recordings

| Command | What it does |
|---|---|
| `.\nitro get-replays --size 1v1 --count 1000` | Downloads the 1,000 best replays you do not have yet and converts them. `--list` only shows what there is, `--no-convert` only downloads, `--from LIST` takes another list. `--converted` gets the same games already converted (a bigger download, nothing left to convert); with `--list` it shows how big. `--carry-on` brings only what the last download of the same kind still lacked. |
| `.\nitro convert-replays FOLDERS` | Converts these folders (without any: the game's own). `--limit N` takes the newest N, `--workers N` converts N at once, and `--no-fit-timing` leaves out the timing fit. |
| `.\nitro convert-replays --reconvert` | Also converts those kept without the timing fit again (hours for a big collection). |
| `.\nitro reward-check NAME` | `--rewards FILE` tries other rewards, `--steps N` plays longer, and `--out FILE` says where the result goes. |
| `.\nitro reward-play NAME --rewards FILE` | `--own` plays the bot instead of looking through real games; `--label NAME` is then the reward asked about. |

**Copying recorded games by hand:** this teaches a new bot what the players in recorded games chose, then a
normal bot starts from it (with `parts = "policy"` under `[start_from]`):

```powershell
.\nitro pretrain my-settings.toml recordings\ --name cloned
.\nitro train my-settings.toml --from cloned
```

Recordings are RocketSim's format: replays converted ahead of time with
`.\.venv\Scripts\python -I tools\replays.py` (into `replays\1v1` and so on), or `--rocketsim` for the five
real-game recordings RocketSim ships (about 25 minutes, 1v1 to 3v3; use `obs_team_size = 3` to learn from all of
them). Converted replays and RocketSim's own recordings place the controls one row apart: inside `replays\`
conversions are read as such by themselves; for conversions kept anywhere else add `--rows replicar`. The
command says how many it read each way. `--epochs`, `--batch`, `--lr`, `--softness` and `--held-out` set how it
learns. You can watch and export a copied bot like any other.

## RLBot

```powershell
.\nitro export my-first-bot --bot-name "Nitro One"
```

`--out FOLDER` writes it somewhere else, `--loadout my-car.toml` uses a car design file of your own (RLBot's
format: `[blue_loadout]`, `[orange_loadout]` and their `.paint` tables), and `--no-build` leaves the bot's
program out. The bot takes its most likely move; `--sample` in the folder's `bot.toml` makes it pick at random
in proportion to its confidence, as in training.

`.\nitro install-rlbot --status` only says whether RLBot is installed, and where.

## Bots from other programs

```powershell
.\nitro import-gigalearn D:\MyGigaLearnBot\checkpoints --source D:\MyGigaLearnBot --into my-ggl-bot
.\nitro import-rlgym D:\MyRlgymBot\data\checkpoints --source D:\MyRlgymBot --into my-rlgym-bot
```

The first path is the bot's checkpoints folder or one save in it. `--source` is the project: the folder with
the main `.cpp` file, or the one with the `.py` file that makes your `Learner`. `--keep-action-delay` keeps
the bot's own delay instead of the lowest one. For a GigaLearn bot without its project,
`--activation relu`, `leaky_relu` or `tanh` says what its networks use.

`.\nitro play-match NAME` plays a match in Rocket League against the bot's newest save, offline, through RLBot v5:

- `--versus you` (the default), `itself`, `psyonix:Beginner`, `Rookie`, `Pro` or `AllStar` (Rocket League's own bot),
  `bot:OTHER` (another of your bots) or the folder of any RLBot v5 bot.
- `--size 2` for 2v2, `--team orange` for your side, `--minutes 10` (5, 10, 20, or 0 for no end), `--map cs_p` for another
  arena (its file name), `--launcher Steam` or `Epic` when NitroLearn does not find where your Rocket League is from.
- `--bot-folder`, `--server` and `--port` are for an RLBot bot or an RLBot server in a place of your own.

## Specialists for lessons

| Command | What it does |
|---|---|
| `.\nitro specialist list` | Every specialist, and whether it is checked. |
| `.\nitro specialist package BOT NAME --success REWARD` | Makes the specialist NAME from the bot BOT. |
| `.\nitro specialist check NAME` | Plays it from each stage and makes automatic stages. Only a checked one can teach. `--games N` a stage (200), `--arenas N` at once. |
| `.\nitro specialist import FOLDER` | Adds one someone else made. |

For the Mawkzy flick, from training to checked:

```powershell
.\nitro train configs\presets\mawkzy_specialist.toml --name mawkzy-specialist
.\nitro specialist package mawkzy-specialist mawkzy --title "Mawkzy flick" --success '{ name = "mawkzy_flick", jump_setup_bonus = 0, setup_shape_bonus = 0, pose_shaping_weight = 0, reset_grants_possession = true }' --min-pay 0.25 --max-seconds 6
.\nitro specialist check mawkzy
```

`--min-pay` is what the reward must pay in a game to count as a success, `--max-seconds` a lesson game's time
limit. `--about` and `--made-by` describe it, `--at STEPS` takes an older save, and `--replace` replaces one of
that name (the old one is kept).

## Packing, and training on a rented computer

`.\nitro pack NAME` writes `NAME-<date>-<time>.nitropack.zip`; `--to FILE` names it, `--all-saves` packs every
save, and `--include-meshes` adds the arena files (Rocket League's own: for your own computers only, never to
share). `--for-others` leaves your notes out. `.\nitro unpack FILE` adds it: `--name NAME` under another name, `--replace` in place of a bot of that
name (which is kept in `runs\.replaced`).

A rented Linux machine with an NVIDIA card has no window. Pack the bot at home, put NitroLearn's folder and the
pack on the machine, and there:

```bash
bash tools/cloud_setup.sh my-bot.nitropack.zip
./nitro.sh resume my-bot
./nitro.sh pack my-bot
```

The first line sets NitroLearn up and adds the bot. Back home, **Add a packed bot…** on the Bots page brings it
back. Weights & Biases' own files stay where they are.

## Weights & Biases

`.\.venv\Scripts\wandb login` logs in once on this PC (Linux: `.venv/bin/wandb login`). `.\nitro wandb NAME`
sends what was kept offline, and what the bot did before the charts were on; use it while that bot is not
training.

## Updating and checking

`.\nitro update --check` only says whether a new version is out, and `--yes` does not ask first.
`.\nitro doctor SETTINGS` checks the paths of that settings file too, and `--json` prints the checks for a
program. `.\nitro fetch-meshes --archive FILE` takes the arena files from a downloaded copy of RLGym's package,
and `--dest FOLDER` puts them elsewhere (as it does for `fetch-recordings`). `.\nitro rebuild --files FILES`
builds with these reward files in place of the list.

## Installing on Linux

Download **Source code (zip)** from the [latest
release](https://github.com/AverageCoderx/NitroLearn/releases/latest), extract it, open a terminal in the
folder and type:

```bash
bash install.sh
./nitro.sh dashboard
```

The first line installs NitroLearn into its own folder (it shows the parts to choose first: PyTorch for the
graphics card, Rust, the developer tools and RocketSim's recordings), the second opens it. After that the
window does everything, as on Windows. Without a screen, `./nitro.sh` takes every command on this page. Your
own Rust rewards also need your system's build tools (on Ubuntu or Debian: `sudo apt install
build-essential`). RLBot v5's installer is for Windows; <https://rlbot.org> says what there is for Linux. To
update: App settings, or `./nitro.sh update`. To uninstall, delete the folder.

## The installer's switches

NitroLearn-Setup and the installer's own list choose the parts; these set them without asking, from a PowerShell
window in NitroLearn's folder:

```powershell
& ".\Install NitroLearn.cmd" -Desktop -Recordings
```

| Windows | Linux (`bash install.sh ...`) | What it does |
|---|---|---|
| `-CPU` | `--cpu` | PyTorch for the processor, not the graphics card. |
| `-Torch cu130` | `--torch cu130` | One PyTorch build: `cpu`, `cu126`, `cu130` or `cu132`. The choice is remembered. |
| `-RLBot`, `-NoRLBot` | | RLBot v5, or not. |
| `-Desktop`, `-NoShortcuts` | | Start menu and desktop shortcuts, or none. |
| `-Rust` | `--rust` | The tools to build your own Rust rewards. |
| `-Dev` | `--dev` | A developer install: tests and code checkers, built from the code. |
| `-FromSource` | `--from-source` | Builds NitroLearn from its code even when ready-made files exist. |
| `-Recordings` | `--recordings` | RocketSim's game recordings now. |
| `-Parts gpu,start_menu` | `--parts gpu` | Exactly these parts and no others (`none` for none). |
| `-Bundles FOLDER` | `--bundles FOLDER` | Installs from a folder of the release's files, without downloading them. |
| `-NoLaunch` | `--no-launch` | Does not open NitroLearn at the end. |

Without a window to answer in (`Install NitroLearn.cmd < nul`), nothing is asked: the parts stay as they are,
and a first install makes no shortcuts and installs no RLBot unless a switch says so.

## The Shortcuts folder

NitroLearn's folder has a `Shortcuts` folder from before the window did everything. Each file asks a question or
two in a console window. **Open the dashboard** opens NitroLearn itself.

| Double-click | What it does |
|---|---|
| `Open the dashboard` | NitroLearn's window. |
| `New settings file` | Copies a preset into `my-settings\` under a name you choose and opens it in Notepad; it is checked when you close Notepad. |
| `Edit a settings file` | Opens one of your `my-settings` files, or a bot's own settings (`bot: NAME`), then checks it. |
| `Train a new bot` | Pick the settings and a name, and it starts; its progress page opens after a few minutes. |
| `Resume a run` | Pick a bot and it carries on from its last save. |
| `Show training progress` | Opens a bot's progress page. |
| `Watch a bot play` | A game of a bot's newest save in your browser. |
| `Export a bot for RLBot` | Makes the bot's RLBot folder and opens it. |
| `Check this PC` | Is everything installed and found? |
