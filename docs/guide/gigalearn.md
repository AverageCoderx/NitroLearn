# Bringing a GigaLearn bot over
If you trained a bot with GigaLearn, NitroLearn can take it over so it keeps training here as the same bot,
not a new one copied from it:

1. Press **+ New bot**, then **Bring a bot over**.
2. Choose the folder of your GigaLearn project. NitroLearn finds its saves and its code by itself. If the folder
   holds several bots, the one trained last is taken; pick another in the list.
3. Read what comes over, then press **Next** and **Make the bot**.

Your old bot stays where it is, unchanged.

What comes over: the networks with their trained weights and Adam's running averages, what the bot sees
(GigaLearn's `AdvancedObs`, `DefaultObs`, or the community `AdvancedObsPadderGGL`), its actions and their
masks, its rewards with their weights, its learning settings and how its rewards were scaled, starting at the
step count GigaLearn had reached. It acts with the lowest action delay (1 tick), with which a bot reacts
fastest in a real game, whatever delay it was trained with. Before anything is written, NitroLearn plays a few
short games and checks that the new bot chooses exactly as the GigaLearn bot does; if it does not, nothing is
made.

## Your own rewards come with it
Rewards you wrote yourself in C++ are read line by line and turned into rewards NitroLearn can pay at full speed.
There is nothing to build, and you can open and change them in the bot's **Rewards** tab. NitroLearn checks each
one: it plays a few short games and compares, at a few thousand moments, what your code pays with what the new
reward pays. A reward that would pay something else is left out, and the report says which.

Some things have no match here. The report then gives the reward, its file and its line, and the reason: what the
players pressed (`prevAction`), each boost pad on its own, GigaLearn's shot, save, assist and pass detection,
`GetAllRewards`, `while` loops and small functions written inside a formula. The bot trains without those
rewards, so read that part of the report first.

## What cannot come over
A bot with its own observation or action parser, or with sigmoid networks, cannot be brought over: the import
says so and writes nothing. The report is kept in the bot's folder as `imported.txt`.

## Your settings under their names here
The import does all of this for you. The table is for typing your old numbers into a new bot by hand. The
second column is the setting's title in the bot's **Settings** tab, with its name in the settings file.

| GigaLearn | NitroLearn | What changes |
|---|---|---|
| `tickSkip` | Physics ticks per decision (`env.tick_skip`) | Nothing. New bots here use 4. |
| `actionDelay` | Delay before an action acts (`env.action_delay`) | Must be below the tick skip. Use 1: the bot reacts fastest in a real game. |
| `numGames` | Games played at once (`env.num_arenas`) | Nothing. |
| `tsPerItr` | Steps collected before each update (`ppo.steps_per_iteration`) | Nothing. |
| `epochs` | Passes over each round of games (`ppo.epochs`) | Nothing. |
| `batchSize` | Learning steps per pass (`ppo.minibatches`) | A count, not a size: `tsPerItr` divided by `batchSize`. |
| `miniBatchSize` | Learning steps worked out in parts (`ppo.microbatch`) | Only saves memory; leave it out unless the graphics card runs out. |
| `policyLR`, `criticLR` | Learning rate (`ppo.policy_lr`), Value network's learning rate (`ppo.value_lr`) | Nothing. |
| `gaeGamma` | How far ahead rewards count (`ppo.discount_half_life`) | Seconds instead of a factor. At tick skip 8, 0.99 is 4.6 seconds and 0.995 is 9.2; at tick skip 4 the same factor is half as many seconds. |
| `gaeLambda` | GAE lambda (`ppo.gae_lambda`) | Nothing. |
| `clipRange` | How far one update may move the policy (`ppo.clip_range`) | Nothing. |
| `entropyScale` | Exploration bonus (`ppo.entropy`) | Nothing. |

**Reward weights:** here every-step rewards (air, facing the ball, speed towards the ball, ball speed towards the
goal, saving boost) are paid by the time that passes, not by the decision. If your GigaLearn bot used tick skip 8,
type its weights as they are. If it used tick skip 4, double them: 3 becomes 6. For any other, multiply by 8 and
divide by the tick skip it used. Goals and touches stay as they are.
