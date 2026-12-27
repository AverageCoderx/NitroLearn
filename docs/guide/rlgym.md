# Bringing a bot over from RLGym
If you trained a bot in Python, with RLGym-PPO or rlgym-learn, bring it over like this:

1. Press **+ New bot**, then **Bring a bot over**.
2. Choose the folder you train the bot from. NitroLearn finds its saves and its code by itself. If the folder
   holds several bots, the one trained last is taken; pick another in the list.
3. Read what comes over, then press **Next** and **Make the bot**.

Your Python files are read, never run. Your old bot stays where it is, unchanged.

## Your own rewards come with it
Rewards you wrote yourself are read line by line and turned into rewards NitroLearn can pay at full speed. There
is nothing to install or build, and you can open and change them in the bot's **Rewards** tab.

NitroLearn then checks each one: it plays a few short games and compares, at a few thousand moments, what your
code pays with what the new reward pays. The report says so for each reward ("the same pay as your code at all
2,400 moments compared"). A reward that would pay something else is left out, and the report says which.

This works for both kinds of RLGym rewards (`get_reward` and `get_rewards`), with your own helper functions and
constants, values kept from step to step on `self`, loops over the cars, and rewards built on other rewards.

Some things have no match here. The report then gives the reward, its file and its line, and the reason:
- what the players pressed (`previous_action`), and each boost pad on its own;
- Rocket League's own count of shots, saves and goals per player, and the score of a match;
- chance (random numbers), `while` loops, and one car's turn changing what another car is paid.

A bot trains without the rewards that could not come over, so read that part of the report first.

## Which bots carry on, and which start afresh
**Carries on as the same bot:** an RLGym-PPO bot on rlgym-sim that sees with `DefaultObs`, `AdvancedObs` or
`AdvancedObsPadder` and plays with `LookupAction`. Its trained networks, their learning state, its settings and
its step count come over. Before anything is written, NitroLearn plays short games and compares the new bot with
your old one. The new bot is made only if it chooses the same every time.

**Starts afresh with your rewards:** a bot made with RLGym 2, or one with its own observation builder or action
parser. Its trained networks cannot carry on here yet. NitroLearn offers a new bot instead, with your rewards,
game size, endings, how often it decides and layer sizes. It learns from zero.

## What is not quite the same
- It acts one tick after it decides, which is as fast as a real game allows. Your old bot may have been trained
  with a longer delay.
- With RLGym-PPO, a game cut off by a timer is treated as cut short, not as finished.
- RLGym 2 counts how often a car touched the ball in one step. Here it is one touch or none.

The report names every one of these that applies to your bot, and it is kept in the bot's folder as `imported.txt`.
