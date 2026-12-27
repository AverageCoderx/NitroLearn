# What was new in earlier versions

The newest version's main changes are at the top of NitroLearn's README.

## Smaller things in 1.0.13
The big ones are in [NitroLearn's README](../../README.md).
- **Settings:** every setting has a short plain line, amounts can be typed as 2k, 1.5M or 500 million, a setting that
  needs another one offers to set both, and settings that belong to something that is off are folded away. Search
  shows the ten best matches first.
- **A bot's page** has seven tabs instead of ten: Starts, Lessons and Replays share **Practice**. Saves stand beside
  the charts: keep one with your own words, watch it, or test the newest one against it.
- **Tests pause a training bot:** a test, a skill check, a report card or a match, and it carries on by itself.
- **Start** with changes waiting applies them and starts. Pressing it twice starts one trainer, not two.
- **Rewards** say what they pay for and how much that is in a minute. 0,5 is read as 0.5. A new start begins with a
  tenth of the games.
- **Add reward, From code:** paste a reward written for RLGym or GigaLearn, or choose its file.
- **Check this PC** also looks at your bots and their folder. What needs you comes first, each with its button.
- **Recorded games:** ten stay, **Keep** holds one, and **Send** makes a page of it that plays in any browser.
- **When training stops by itself,** the bot's page says why instead of showing its last numbers. A new bot whose
  older bot has replaced the save it starts from takes the next one, and says so.
- **On a PC without an NVIDIA card,** two bots training at once no longer hold each other up.
- **Charts of play** no longer jump after every start and save, and the Console shows what happened first.
- **Packs** ask who they are for. They name none of your folders, take the bot's earlier settings along, and leave your notes
  out when they are for someone else.
- **Another brain** can be chosen until a bot's first save, also while it trains: it then begins again with it.
- **Stop** works while a bot is still starting. **Setup** can be cancelled and carried on later.
- **Every page** fits a small window.

## What's new in 1.0.12
- **Quicker everywhere:** the window opens sooner, pages show at once, a bot with a very long history opens
  much faster after its first time, and Start, Stop and the tools say they are done as soon as they are. A
  minimized window and a paused match leave the PC to your training.
- **Take an Apply back:** after Apply on a bot that is not training, **Undo** in the message puts its settings
  back exactly as they were.
- **The Coach notices a bot that got worse:** when a bot touches the ball half as often as it once did, the
  Coach says so and names the last change before that.
- **The Ladder is easier to fill:** Tick all and Untick all, bots that cannot play yet folded away, and a word
  when a round can take many hours. While matches play, the Bots page says so, with a button to stop them.
- **A full disk is said:** when training ends because the disk is full, the bot's page says why, and how much of
  the training was not saved.
- **Copying a bot's folder is safe while it trains:** the copy no longer shows as training, so it can be
  started, renamed or put away.
- **Editing the settings file by hand:** a decimal comma, curly quotes or a missing quote get a plain answer.
  Rewards or starts changed in the file while changes wait in the window are no longer mixed up with them.
- **Test against older saves** offers only bots that can play the match, and says why the others cannot.
  Comparing two bots goes by the rewards they trained with, not by a change you have not trained with yet.
- **Repair NitroLearn** is in App settings too. Times are written as Windows shows them, 12 or 24 hours.
- **Smaller things:** text selected in the Console stays selected, a tool still running is known after the window
  was closed and opened again, and more messages about a missing internet connection have a Try again button.
- **Setup** ends by naming what really opens NitroLearn. A second NitroLearn in another folder gets its own line
  in Windows' Apps list.

## What's new in 1.0.11
- **Bots brought over from RLGym-PPO** no longer play nonsense as another bot's opponent or as a specialist. Their own
  training was right. A specialist made from one before has to be made again, and says so. Other bots: no change.

## What's new in 1.0.10
- **Your bots against each other, the ladder (new):** press **Ladder** in the dashboard's top band, then
  **Play everyone**. Each bot's newest save plays every other bot of its game size and a scripted player, in
  the simulator on your PC, and a table ranks them all on one scale, with how sure each rating is. Every
  match counts and is kept, so you can stop at any time and play more later. See
  [Measuring your bot](measuring.md#your-bots-against-each-other-the-ladder).
- **A ready-trained bot (new):** NitroLearn comes with a 1v1 starter bot that is already trained. Press **Add the
  ready-trained bot…** on the Bots page (**Add a bot that is already trained** if you have none yet) to play
  against it in RLBot right away. See
  [A bot that is already trained](first-bot.md#a-bot-that-is-already-trained).
- **Every bot has its own emblem (new):** a sharp two-colour sign instead of a number and a car, so you can
  tell your bots apart at a glance. The bot that trains shows it painted on an arena floor in its colour. It is
  picked once and stays; click it on the bot's page to choose another emblem or other colours. Colours you
  chose before are kept, and nothing about your bots' training or saves changes. See
  [A bot's emblem](dashboard.md#a-bots-emblem).
- **Plainer words in the dashboard:** the first page is now called **Bots** and lists **Your bots**. A bot says
  **Training** or **Idle**, its page counts four steps, and its graphs are under **Charts**.
- **A new look:** the logo and the colours of nitrolearn.net, in the dark and the light look.
- **When training stops, the bot's page says why:** a full disk, a full graphics card, a damaged save or a
  setting that is not allowed, in plain words, with what to do about it.
- **Charts that show more:** a dashed line marks each settings change, two new ranges (the last day, since your
  last change), and a click opens a chart large, where you can zoom in or compare two bots.
- **Keep this PC awake while a bot trains (new, off until you say yes):** on a PC that goes to sleep by itself,
  NitroLearn asks once a bot starts training. See
  [Training overnight or on a laptop](overnight.md).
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
  [Training against other bots](other-bots.md).
- **More rewards to choose from:** team-play rewards (last man back, double commits, kickoff roles,
  completed passes, team spacing, a penalty for bumping a teammate), the community GigaLearn bots' rewards
  (air dribbles, flip resets and reset shots, dribbles, flicks, kickoff rewards and more), speed gained
  without boost, a simple flick, multi-reset musty goals, and carrying the ball past an opponent with its own
  start. Each has its See more text in the Rewards tab; see [Rewards](../rewards.md).
- **Car design for your RLBot bot:** Make RLBot bot has a Car design part: pick the car's body, wheels,
  boost, trail, goal explosion, paints and colours by name, for blue and orange.

## What's new in 1.0.8
- **Lessons (new, off by default):** teach your bot a move from a specialist, a small bot trained for that one
  move. A share of your bot's games start where the specialist practised; one of your cars plays them and is
  pulled a little toward what the specialist would do, and the starts move back from the move stage by stage
  as your bot gets it. The pull is capped so it cannot overwrite your bot's other skills. How much a lesson
  helps is not measured and results vary from bot to bot: compare your bot with and without it. Your bot
  must already have the move's reward (such as `mawkzy_flick`) among its own rewards, and should already
  dribble; the settings check warns when the reward is missing. In the dashboard: a bot's **Lessons** tab.
  See [Lessons from a specialist](lessons.md).
- **The Mawkzy flick specialist (new preset):** trains a small bot, one car alone, that practises only the
  Mawkzy flick (a reverse diagonal flick off a hood dribble), starting from moments recorded part-way into the
  move. Package it and use it in a lesson, or as a model of a multi-model bot. In the dashboard: + New bot,
  then Mawkzy flick specialist. How many steps it needs to land the flick reliably is not measured yet.
- **A new practice start, `mawkzy`** (under `[[state_setters]]`): starts games part-way into the flick or from
  a hood dribble, for any bot of your own.

## What's new in 1.0.7
- **Multi-model bots (new, off by default):** make one bot out of several of your bots. A selector learns
  which of them should drive, moment by moment. How well it plays is not measured yet: compare it with your
  best single bot. In the dashboard: + New bot, then A multi-model bot from my bots. See
  [Multi-model bots](multi-model.md).
- **A faster dashboard:** a bot's page opens much faster and uses far less memory when its training run is
  long, because the dashboard no longer reads the bot's whole numbers file each time.

## What's new in 1.0.6
- **Rewards without code (new):** in a bot's Rewards tab, **Add reward**, **Build your own (no code)** puts a
  reward together from ready-made pieces: conditions such as "in the air" or "ball above 300", measures such
  as "speed toward the ball" or "a goal", and weights. Nothing to install or compile.
- **Formulas and memory, for when the pieces are not enough:** a reward can pay a formula you write, such as
  "the ball's speed towards their net while I'm touching it", and remember things from one moment to the
  next: how long the car has been in the air, how many touches in a row, or "a flip reset, then a shot within
  2 seconds". **Start from a template** gives ready-made rewards to begin from.
- **Checked before you train:** NitroLearn checks every built reward before training starts and names any
  mistake with its place; numbers too big for the game's maths and formulas long enough to crash it are
  refused with a plain message. **Test this reward on a recorded game** shows what it would have paid in a
  real game. See [Building a reward without code](../reward_builder.md).

## What's new in 1.0.5
- **Bring an RLGym-PPO bot over (new):** like a GigaLearn bot, a bot trained with RLGym-PPO can keep training
  here as the same bot. See [Bringing an RLGym-PPO bot over](rlgym.md).
- **See what each reward paid (new):** Watch it play shows under the game what every reward paid, step by
  step. Pause on a moment the bot got wrong and press Practice this moment to add it to the bot's training
  starts. Score a real game pays the players of a real game with your bot's rewards, so you can see what your
  rewards make of good play.
- **Download replays (new):** Resources, Download replays downloads ranked 1v1 or 2v2 games in which every player
  was Supersonic Legend, the best first and only as many as you ask for, and converts them, to teach a bot with.
- **Measuring your bot (new, off by default):** a report card from games against scripted players; a strength
  chart follows it against fixed opponents as it trains; skill checks can run every so often during training,
  with a list of its weak spots and practice drills for them. See [Measuring your bot](measuring.md).
- **Training carries on by itself (new, off by default):** with **Start again by itself after a crash or
  restart** on (Settings, Saving), training starts again from its newest save after a crash or after the computer restarts. Two new limits keep long runs tidy:
  how much disk the saves may take, and how big the run's numbers file may grow.
- **A handbook:** the README's long explanations are now a handbook in `docs/guide`, one topic a page, which
  also opens in the dashboard's Help page. The Help page can copy a report for asking on Discord, with your
  user name and folder names taken out. A training coach in the bot's page gives a plan and hints when
  training goes wrong.

## What's new in 1.0.4
- **Bring a GigaLearn bot over (new):** a bot you trained with GigaLearn can keep training here as the same
  bot: its networks, what it sees, its actions, rewards and learning settings, from the step it had reached.
  In the dashboard: New bot, then From a GigaLearn bot. NitroLearn first checks that the new bot chooses
  exactly as the GigaLearn one does, and says what you have to port by hand. See [Bringing a GigaLearn bot over](gigalearn.md).
- **More accurate replay conversion (on for new bots):** after re-simulating a replay, NitroLearn now works
  out on which tick each jump, each update from the game's server and each throttle, steering, powerslide and
  boost change took effect. In a check on 200 high-level games, the simulated cars ended up less than half as
  far from where the replay shows them. Converting takes about 2.5 to 3 times as long.
- **Your existing bots and replays are left as they are:** bots made before 1.0.4 carry on with the replays
  they already use, and replays converted with and without the new timing are kept apart. Nothing is converted
  again unless you ask, with the tick box on the Converted replays card. For a big collection that takes hours
  (roughly 12 hours for 40,000 replays on a fast PC).
- **Fixes:** updating from the dashboard now adds everything the installer prints, the clean-up summary
  included, to install-log.txt in NitroLearn's folder, so you can read it after the window closes. A Start
  menu or desktop shortcut called NitroLearn that you changed to open something else is no longer replaced by
  installing or updating, nor deleted by uninstalling. The warning that exploiters.max_steps is not shorter
  than exploiters.every_steps now appears once when training starts, not again at every exploiter phase.

## What's new in 1.0.3
- **Exploiters (new, off by default):** every so often NitroLearn trains a separate bot whose only job is to
  beat yours, then mixes games against it into your bot's training, so your bot learns to fix its weak spots.
  Each exploiter stops being played once your bot clearly beats it (a share of goals you choose). See
  [Exploiters](exploiters.md) and the Exploiters settings group.
- **Updates clean up after themselves:** an update now removes what the new version no longer needs (old
  packages, older Python copies, leftover downloads and caches), skips steps that are already done, and
  finishes with one click. Your bots, saves, settings and replays, and Python packages you added yourself,
  are never touched. (The update to 1.0.3 itself still runs the older version's updater, so it can still ask
  for one more click and list files as changed; those are only backups. The new behaviour starts with the
  next update.)
- **Fixes:** updates no longer list every NitroLearn file as one you changed (from the next update on); the update notice shows plain
  text; resuming a bot that trains against its past versions now carries on exactly as if it had not stopped.

## What's new in 1.0.2
- **NitroLearn tells you when an update is out.** When the dashboard opens (at most once a day) it asks GitHub
  for the newest version; when there is one, the Bots page says so, with what is new and an **Update now**
  button. Nothing about you or your PC is sent. You can turn the check off in App settings.
- **Ball prediction (new setting, off by default):** a bot can see where the ball will be a moment ahead, as
  Rocket League's own prediction shows it. Turn it on for a new bot under Settings, Games (advanced). It costs some
  training speed (about 15% on one test PC); whether it makes a better bot is not measured yet.
- **Two letters for a bot, too:** the sign a bot is known by could show letters as well as digits, in the
  colours you pick. Emblems have since taken its place.

## What's new in 1.0.1
- **RTX 50 cards install again.** 1.0.0 asked PyTorch's site for a CUDA 12.8 build of PyTorch 2.14.1, which
  does not exist, so setup stopped. RTX 50 cards now get the CUDA 13.0 build.
- **The installer finds the graphics card more reliably:** it finds NVIDIA's `nvidia-smi` even when it is not
  on the PATH, reads every card and the driver's CUDA version, and says plainly when the driver is missing or
  too old instead of quietly installing PyTorch for the processor.
- **PyTorch's download is sturdier:** a download that is cut off or stalls is tried again (what was downloaded
  in full is kept), and a build PyTorch's site does not have is skipped for the next one that fits.
- **Clearer messages when setup stops:** the setup says the real reason (for example "the connection was cut
  off while downloading torch" or "there is no torch==... to download") with advice that fits it.
