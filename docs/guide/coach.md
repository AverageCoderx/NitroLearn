# The training coach

The coach looks at the bot's skills and numbers and tells you two things on its **Overview**: how far the bot is, and what looks wrong.
It only suggests. It never changes anything by itself.

## The plan: four stages

A bot learns Rocket League in about this order:

1. **Basics:** touching the ball, landing on its wheels, collecting boost.
2. **Shooting:** scoring in an open net, saving a shot.
3. **Air play:** touching a ball in the air.
4. **Duels and reads:** kickoffs, 50/50s, a ball off the wall.

Press **Measure it** (Is it getting better?) to see where yours is. A stage is done when every skill in it is over its bar: the score that a bot trained for
that one thing reaches, or a simple scripted player. Over the bar means the skill is there, not that the bot is good at it. After stage
four there is still a lot to learn.

## The hints

They stand above the charts, each with what it means and a button. No hint does not prove that all is well.

- **It touches the ball much less than it did:** half as often as at its best. The hint names your last change before that. Watch it play
  first; right after a change this can be normal.
- **Training looks flat:** its reward and touches have hardly changed for a while. That often ends by itself, and a bot whose opponent
  gets better too can look flat while it improves. Measure it. If nothing gets better for a day, teach it something new, or raise the
  **Exploration bonus** a little.
- **One reward makes up most of its pay,** or **It is paid more while it touches the ball less:** it may collect a reward
  without playing. Watch it, then lower that reward's weight. See [Farming](rewards.md#farming-paid-without-playing).
- **Playing on is worth more to it than a goal:** a goal ends the game, and with it all the pay for playing on. Lower the rewards that pay
  all the time, or raise the goal's.
- **It has become almost certain of every choice:** it hardly tries anything new. If it has also stopped getting better, raise the
  **Exploration bonus** a little.
- **Each update tries to change it too much:** lower the **Learning rate**. **Its updates barely move it any more:** it may be stuck where
  it is; a higher **Learning rate** or something new to learn can help.

In a bot's first 200 million steps, and for one that was just measured to get better, the coach says nothing about a
flat stretch or about goals: a new bot is best left to train. When playing on is worth clearly more to it than a goal, that stands as a
plain line under its skills from 20 million steps on.

These are rules of thumb. Change one thing, give it a few hours, then look again. Changing five things at once tells you nothing.
