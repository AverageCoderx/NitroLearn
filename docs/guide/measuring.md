# Measuring your bot

These tools tell you how good your bot is getting, apart from its reward. They are for your own reading of
a run: a bot that does better on them is not proof that one setting beats another.

## Your bots against each other: the ladder

Which of your bots is the best? Press **Ladder** at the top of the window, then **Play everyone**. The
newest save of every bot plays a short match against every other bot of its game size, and against the
scripted chaser, in the simulator on your PC (nothing goes online). The table then ranks them:

- **Rating:** the scripted chaser is 0, and 400 points more means ten times the goals. Each game size (1v1,
  2v2, 3v3) has its own table.
- **±** is how far a rating can be off when you compare your bots with each other, in 95 of 100 cases. It
  covers luck only. Two bots that are not clearly apart yet are listed under "Too close to call": more matches
  settle it.
- **"At least 480 ahead" or "behind"** stands there instead when one side hardly scored a goal. A new bot
  beside a strong one is like that: the matches show a big gap, but not how big. With several bots on both
  sides, a line across the table says it, and a ± then compares a bot only with those on its side of the line.

Every match counts and is kept. So you can press **Stop** at any time, and
Play everyone goes on with the pairs that have played least. A match is 100 points from kickoff. How long a
round takes depends on your bots and your PC: 6 bots play 21 matches, 10 bots play 55, and the page says about
how long is left. The matches use the graphics card, so nothing can train while they play.

When a bot trains on, its new save plays in the next round and gets a row of its own; tick **Show older saves
in the table** to see how the bot got better. Untick a bot under **Who plays** to leave it out.

Bots that see the game differently (one you brought over from another program and one made here, or two with
another action delay) cannot share a match. The page says which, and still rates them through the chaser.

## The report card

Open the bot's **Tools** and press **Report card**, then **Play the matches**. Your bot's newest save plays from
kickoffs against four scripted players that come with NitroLearn and never learn, each driving every car of the
other team:

- **chaser**: drives at the ball, lined up to hit it toward your goal, boosts and dodges into it.
- **goalie**: stays between the ball and its own goal, facing the ball; clears a ball that comes near.
- **kickoff**: rushes every kickoff with a dodge into the ball, then plays as the chaser.
- **aerial**: the chaser, plus a jump and a boost at a ball in the air in front of it.

It gives a line for each, such as `beats chaser: scored 97 of 100 goals (97%, likely between 92% and 99%)`:
your bot's share of the goals, and the range it is 95% sure to lie in. "Beats" means even the low end
of the range is above half; "loses to" means even the high end is below; "even with" means the range holds
half. The newest card shows on the bot's **Overview**.

## The strength chart

In the bot's **Settings** tab, open **Strength chart** and set **Anchors to rate against** to 4, then press
**Apply**. A few of your bot's saves then become **anchors**: the first save, then one every billion steps
(**A new anchor every**, under Show advanced). Anchors are kept for good (never deleted with old saves) and your
bot never trains against them. After each save, the bot plays a short match from kickoffs against every anchor
(100 points each) and gets a rating on a fixed scale: the first anchor is 0, and 400 more means about ten goals
for every one against. An anchor keeps the rating it had when it was pinned, so the scale never drifts.

The rating is charted as **Strength against the pinned anchors** in the Self-play folder of the Overview's
charts. Training waits while the matches play; set **Rate every (saves)** to 2 to spend less time on them. The
bot needs opponents.

## The skill check: skills, weak spots and drills

Open the bot's **Tools** and press **Skill check**, then **Run the drills**. It scores the save on the
practice skills (touching the ball, landing, boost, a shot, a save, an aerial touch) and three drills: a
**kickoff duel** (kickoffs against the scripted kickoff rusher), a **50/50** (a ball between your bot and the
scripted chaser, both the same distance away) and a **wall read** (alone: a ball rolled off a side wall). The
two drills against a scripted player are left out for a bot that trains without opponents. Each skill has a
bar; the drills' bars are what a scripted player reaches in the same situations. Every check is kept, and the
[Coach](coach.md) reads them.

**To run it by itself while the bot trains,** find **Score the skills every (saves)** in the Settings tab (the
search box finds it) and set it to 5, for every fifth save. Training waits while the drills play, and the
Console tab says how long that took.

## Is it better than before?

Tools, **Test against older saves** plays the newest save against an earlier one, or against another bot, many
short games at once, and says who took more goals and whether that could be luck. See
[Playing your bot in RLBot](rlbot.md#is-it-better-than-before) for how to read it.
