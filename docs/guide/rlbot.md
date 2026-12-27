# Playing your bot in RLBot

RLBot is a free program that runs bots in real Rocket League matches on your own PC, offline. NitroLearn's
bots are RLBot v5 bots. The installer can install RLBot v5 for you (or get it from <https://rlbot.org>);
Rocket League itself (Epic Games or Steam) must be installed too.

## Play against it, with one press

1. On the bot's page, press **Play against it**.
2. Pick who plays: **You**, the bot against itself, one of Rocket League's own bots, another of your bots, or any other
   RLBot v5 bot on this PC. Pick your side and how long.
3. Press **Play**. NitroLearn takes the bot's newest save, starts RLBot, RLBot opens Rocket League, and the match
   begins. The window shows each step, then the score.

The first time takes a few minutes. With Epic Games, Rocket League can open, close and open again: that is normal.
Leave the mouse and keyboard alone until you see the field. **End the match** ends it; Rocket League stays open.

Matches played to the end are kept with the score and the save the bot had, so you can see when it starts to beat you.

In a 2v2 or 3v3 your teammates are the same bot. A bot plays the game sizes it trained for.

### When a match does not start

The window says which step it was and why, and offers a button that helps. The usual reasons:

- **Rocket League was open already.** Bots can only join a Rocket League that RLBot opened. Close it and press Try again.
- **RLBot was never opened.** RLBot gets its last parts the first time its own window opens. Open it once, then come back.
- **An antivirus took the bot's program away.** Allow NitroLearn's folder in your antivirus, then try again: the program is
  put back by itself.
- **The screen was off or locked.** Rocket League stops then, and the match with it.
- **The bot stands still.** The window says so, with what the bot's own program said. The same words are in the file
  `last_match.txt` in the bot's folder, also when you play from RLBot's own window.

## From RLBot's own window

For matches with more players, other arenas or other rules:

1. On the bot's page, open **Tools**, press **Make RLBot bot**, then **Make it**.
2. Press **Copy folder path**. (NitroLearn-Setup's folder is inside AppData, which Windows hides in its file pickers,
   so pasting the path is the easy way to reach it.)
3. Press **Open RLBot** at the top, add a bot folder there and paste the path into the address bar of the folder picker.
4. Put your bot on a team and start a match.

This folder holds the save it was made from. Make it again after more training; **Play against it** does that by itself.

## What the folder holds

The bot folder (`bots`, then the bot's name, in NitroLearn's folder) has everything RLBot v5 needs: the trained
policy as a small file, the bot program (ready-made with the install), RLBot's settings file, a README and
NOTICES.md (the licence notices that go with the bot: keep it in the folder when you share the bot). The bot
needs no Python and no graphics card. It builds the exact observation it saw in training and takes its most
likely action.

## The car's look

**Make RLBot bot** has a **Car design** part: pick the car body, decal, wheels, boost, antenna, topper, paint
finishes, engine sound, supersonic trail and goal explosion by name (type in a box to search), each item's
paint colour, and the car's main and accent colours, for the blue car and the orange car (**Copy to the orange
car** gives both the same design). **Start from a ready-made look** offers a few. The look changes nothing
about how the bot plays. Leave the design untouched and the bot keeps the one it has.

## Is it better than before?

Open the bot's **Tools** and press **Test it against another**. Pick an earlier save (or another bot), then
**Play the match**.

The two play each other in many games at once under the bot's own settings, each way round from the same starts,
because the start states can favour one colour. You get your bot's share of the goals with a 95% interval, in
plain words: clearly better, clearly worse, or no clear difference with this many points. The interval is there
so that the luck of a few hundred points is never mistaken for progress; more **Points** narrow it. A match in
the real game is the real test; this is the quick one for between sessions.

Both bots pick their moves as in training, at random in proportion to their confidence. The RLBot bot always
takes its likeliest move instead, which scored about 10 points of goal share more on one long-trained bot. Tick
**As the RLBot bot does** to play both sides that way.
