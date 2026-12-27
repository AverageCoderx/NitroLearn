# Troubleshooting

Find what you see, then follow what it says. If nothing here fits, press **Check this PC** at the top of the
window first (it checks everything and has a button for most fixes), then ask in the NitroLearn Discord server
(<https://discord.gg/MNGn6vKPMC>) and paste a report: the **Help** page's **Copy a report for Discord** button
puts NitroLearn's version, what Check this PC found, the end of the bot's console and its settings on the
clipboard, with your user name and folder names taken out. Look it over before you post it.

For whoever helps you: the technical words of an error are behind **Show details**, in the bot's **Console** tab
and in the report. Faults of the window itself are also written, with the time and the bot, to
`problems-log.txt` in the `.dashboard` folder where your bots are.

## Installing

- **"Windows protected your PC"** when you open NitroLearn-Setup or `Install NitroLearn.cmd`: NitroLearn is
  not signed with a certificate yet. Click **More info**, then **Run anyway**.
- **The browser holds back the download** ("not commonly downloaded" or similar): open the browser's
  downloads list and choose **Keep** (in Edge, under **...**; in Chrome, **Keep** or **Download unverified
  file**).
- **A download fails or stalls:** check the internet connection, then press **Retry** (or run NitroLearn-Setup
  again into the same folder). What was already downloaded is kept. An antivirus or a work or school network can
  also block downloads like these: allow NitroLearn's folder in your antivirus.
- **"Not enough disk space":** the installer checks before it downloads and says how much room it needs.
  Free up space, or install on another drive.
- **Setup stops with a message about PyTorch or the NVIDIA driver:** update the NVIDIA driver (the NVIDIA app
  or <https://www.nvidia.com/drivers>) and run NitroLearn-Setup again into the same folder. Your bots stay.
- **"The arena files could not be downloaded":** open NitroLearn, press **Check this PC**, then **Get the arena
  files**. Bots cannot train without them.
- **Setup stopped and you want to ask for help:** after you press Cancel, setup offers to show its log,
  `install-log.txt`. Send that file.
- **Finding NitroLearn's folder:** **App settings** has **Open the code folder**. When NitroLearn does not open,
  press the Windows key and R together, paste `%LOCALAPPDATA%\Programs\NitroLearn` and press Enter (Windows
  hides that folder in its file windows).

## Opening the dashboard

- **The window stays empty or does not open:** the window needs Microsoft Edge WebView2, a free part of
  Windows. Windows 11 has it. When it is missing, NitroLearn asks to open Microsoft's page: press **Yes**, press
  Download under "Evergreen Bootstrapper", open the file it saves, then open NitroLearn again.
- **"NitroLearn could not open":** your bots and saves are safe. Restart the PC and try again. If it still does
  not open, press **Yes** in the box to get NitroLearn-Setup and install it again into the same folder: that
  repairs it. The box also names a file to send when you ask for help; your user name is taken out of it, but
  look it over first.
- **"The dashboard is already open":** only one dashboard runs at a time. Starting it again brings the open
  window to the front; look for it on the taskbar.
- **Something else after installing:** press **Check this PC**. **Repair NitroLearn** closes it, puts its
  own files right and opens it again; your bots stay.

## Training

- **It trains very slowly:** press **Check this PC**, then **Test my PC**. In about a minute it says how many
  steps a day this PC trains, which brain size suits it and the one change that would help most: a laptop on its
  battery, another program that uses the processor, a graphics card that is not used. Without an NVIDIA card a
  bot trains on the processor, many times slower; that is expected.
- **The bot says "Settings problem" and will not start:** its settings file has a mistake. Its page shows
  what and why, with buttons that put it right: the usual or the nearest allowed value, taking a line out, or
  going back to the settings of its last save. A copy of the file is kept. For a file that no bot uses yet:
  Tools, **Check a settings file**.
- **"The graphics card ran out of memory":** NitroLearn halves each learning step's data and carries on.
  To stop it happening, make the bot smaller or play fewer games at once (fewer arenas); the message names
  the settings. Close games and other programs that use the graphics card while training.
- **Training stopped by itself with "Training problem":** the learning went wrong (numbers that are not
  numbers, or updates that keep failing). The usual causes are a learning rate that is too high or a reward
  that is far too large. Undo your last change and start it again; it carries on from its last save.
- **It has trained for hours and still does nothing useful:** press **Check its skills** on the bot's
  Overview and read the coach's hints there ([The training coach](coach.md)). The first hours are mostly chasing the ball; a bot
  needs many hours (a day or more) before it is fun to play against.
- **It drives in circles, or keeps the ball in a corner:** it is probably farming a reward. See
  [Rewards](rewards.md#farming-paid-without-playing).
- **Its randomness falls to almost nothing and it stops improving:** see the entropy hint in
  [The training coach](coach.md).
- **I changed a setting and it says it cannot change:** some settings shape the bot's networks (team size,
  network sizes, the observation, precision) and are fixed after its first save. Make a new bot from this
  one (**New bot from this one**) to change them.
- **The PC is noisy or hot while training:** that is the graphics card working hard. Stop the bot (**Stop and
  save**) whenever you need the PC; it carries on later exactly where it stopped.

## Watching and RLBot

- **Watch it play shows nothing new:** after its first save (about a minute in), a new one arrives every 15 minutes while it trains; **Watch live**
  switches to each new save by itself.
- **My bot does not appear in RLBot:** NitroLearn's bots are RLBot v5 bots. The older RLBot v4 (RLBotGUI) does
  not run them. In RLBot v5, add the bot's folder (**Open folder** after **Make RLBot bot** shows it) as a bot
  folder; see [Playing your bot in RLBot](rlbot.md).
- **RLBot's folder picker cannot find the folder:** NitroLearn-Setup's folder is inside AppData, which
  Windows hides in file pickers. Press **Copy folder path** after **Make RLBot bot** and paste the address
  into the picker's address bar.
- **The match does not start:** press **Play against it** on the bot's page: it says at which step it stopped and why. See
  [When a match does not start](rlbot.md#when-a-match-does-not-start).
- **The bot plays worse in RLBot than in training:** in RLBot's own window, make its RLBot bot again after more
  training (the folder holds the save it was made from). **Play against it** does that by itself. An attention bot playing a team size it never trained at plays, but how well is not
  known.

## Updating

- **The update asks me to stop training first:** stop every bot (**Stop and save**), then update.
- **An update from an old version lists nearly every file as changed by me:** those files are only backup
  copies (their line endings differ). If you never edited NitroLearn's own files, ignore the list.
