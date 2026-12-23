# Playing your bot in RLBot

RLBot is a free program that runs bots in real Rocket League matches on your own PC, offline. NitroLearn's
bots are RLBot v5 bots. The installer can install RLBot v5 for you (or get it from <https://rlbot.org>);
Rocket League itself (Epic Games or Steam) must be installed too.

## Step by step

1. On the bot's page, press **Make RLBot bot**, then **Make it**. When it says the bot is ready, press
   **Open folder**.
2. Press **Copy folder path** (or, in the folder window, click the address bar at the top and copy it with
   Ctrl+C). NitroLearn-Setup's folder is inside AppData, which Windows hides in its file pickers, so pasting
   the address is the easy way to reach it.
3. Open RLBot v5 (the **Open RLBot** button in NitroLearn's top band starts it), add a bot folder and paste
   the address into the folder picker's address bar.
4. Put your bot on a team and start a match. RLBot starts Rocket League for you.

Make the RLBot bot again after more training: the folder holds the save it was made from, and making it
again brings in the newest.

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

Open the bot's **Tools** and press **Test against older saves**. Pick an earlier save (or another bot), then
**Play the match**.

The two play each other in many games at once under the bot's own settings, each way round from the same starts,
because the start states can favour one colour. You get your bot's share of the goals with a 95% interval, in
plain words: clearly better, clearly worse, or no clear difference with this many points. The interval is there
so that the luck of a few hundred points is never mistaken for progress; more **Points** narrow it. A match in
the real game is the real test; this is the quick one for between sessions.

Both bots pick their moves as in training, at random in proportion to their confidence. The RLBot bot always
takes its likeliest move instead, which scored about 10 points of goal share more on one long-trained bot. Tick
**As the RLBot bot does** to play both sides that way.
