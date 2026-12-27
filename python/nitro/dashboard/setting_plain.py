"""The line under each setting's name in the Settings tab: what it does in plain words and, where it has an up
and a down, which way does what. The full help text (nitro.config.schema) stands under More.
`layout.PLAIN` holds the ones the new-bot form shows too; tests/test_dashboard_setting_help.py checks that
every setting has one line and that it stays short."""

from __future__ import annotations

_SPEED = "Speed only, the bot learns the same. "

PLAIN: dict[str, str] = {
    # ---- games, most changed ----
    "env.team_size": "How many players a team has: 1 = 1v1, 2 = 2v2, 3 = 3v3.",
    "env.num_arenas": (
        "How many games it plays at the same time. More uses more of the processor and memory."
    ),
    "terminals.no_touch_seconds": (
        "Starts a new game when nobody touched the ball for this many seconds. 0 = never."
    ),
    "paths.collision_meshes": (
        "The folder with the shape of the arena. Setup put it there; leave it unless you moved it."
    ),
    # ---- learning ----
    "ppo.gae_lambda": (
        "How much the bot trusts what really happened over its judge's guess when it scores a "
        "move. 0.95 suits nearly every bot."
    ),
    "ppo.clip_range": (
        "How far one update may change what the bot does. Smaller is steadier and slower. 0.2 is usual."
    ),
    "ppo.encoder_lr_scale": (
        "Learning rate of the attention part, against the rest of its network. Below 1 it learns more gently."
    ),
    "ppo.entropy_normalization": (
        "How the randomness of its choices is counted: among the actions allowed at that moment, "
        "or among all of them. Leave it unless you copy another trainer's settings."
    ),
    "ppo.entropy_target": (
        "Holds the bot's randomness at this level by moving the exploration bonus by itself. 0 = "
        "off, 0.5 is a middle value, 1 would be fully random."
    ),
    "ppo.entropy_target_rate": (
        "How quickly the bonus moves to hold that level. Higher reacts faster, but can swing."
    ),
    "ppo.entropy_target_min": (
        "How low the bonus may fall, as a share of the exploration bonus. 1 = it only ever rises."
    ),
    "ppo.advantage_keep": (
        "Learn only from the moments that say most: 0.5 = the half that went most unlike "
        "expected. 1 = all of them. Not proven."
    ),
    "ppo.advantage_keep_rest": (
        "Of the moments left out, how many the judge still learns from. Lower is faster."
    ),
    "ppo.value_share": "Of all moments, how many the judge learns from. Lower is faster, 1 = all of them.",
    "ppo.goal_critic_weight": (
        "A second judge that looks much further ahead has a say: 0.25 = a quarter. 0 = off. Not proven."
    ),
    "ppo.goal_critic_half_life": (
        "How far ahead that second judge looks: a reward this many seconds away counts half."
    ),
    "ppo.vdag_beta": (
        "Two hopeful judges that ask what the bot could reach from here have a say. Higher "
        "listens to them more. 0 = off. Not proven."
    ),
    "ppo.vdag_expectile": "How hopeful they are: 0.5 = the average outcome, near 1 = the best ones.",
    "ppo.vdag_reinit_steps": (
        "Starts them afresh every this many steps, so they do not stay too hopeful. 0 = never."
    ),
    "ppo.head_loss_scale": (
        "How loudly the extra judges speak while the shared layers learn. 'raw' is as always."
    ),
    "ppo.goal_ends": (
        "Whether the game after a goal counts for what came before it. 'terminal' = no, as always."
    ),
    "ppo.optimizer": (
        "The method that turns what was learned into new weights. 'adam' is the proven one; "
        "'muon' moves large networks differently."
    ),
    "ppo.muon_lr_scale": "How fast Muon's part learns, against the rest. 1 = as always, lower is gentler.",
    "ppo.weight_decay": (
        "Pulls all weights a little toward 0, which keeps them small over long runs. Higher pulls"
        " harder. 0 = off."
    ),
    "ppo.adam_eps": "A very small number inside the learning method. Leave it.",
    "ppo.max_grad_norm": (
        "The largest single learning step. Lower protects against one odd batch, but slows learning."
    ),
    "ppo.reward_clip": (
        "Cuts a reward that is far larger than usual, so one lucky moment does not swamp the "
        "rest. 0 = never cut."
    ),
    "ppo.normalize_advantages": (
        "Keeps the learning steps the same size however large your rewards are. Leave it on: off "
        "learned clearly slower."
    ),
    "ppo.popart": "Lets the judge cope with rewards that grow or shrink over time. Leave it on.",
    # ---- games ----
    "env.action_delay": (
        "How long the car waits before it does what the bot chose, in ticks (120 a second). 1 is "
        "the quickest a real match allows."
    ),
    "env.team_sizes": (
        "Trains 1v1, 2v2 and 3v3 in one run: write 1, 2, 3. Needs room for the largest. Empty = one size."
    ),
    "env.team_size_shares": "How the games are shared out between those sizes. Empty = equally.",
    "env.shuffle_slots": (
        "Swaps the places of the other cars in what the bot sees, so it does not mind who is who."
    ),
    "env.opponents": (
        "Off = it plays alone on the field. Only for practising one thing, such as reaching the ball."
    ),
    "env.action_masks": (
        "Which buttons it may press when. Leave it at 'standard' unless the bot came from another trainer."
    ),
    # ---- game endings ----
    "terminals.max_episode_seconds": (
        "Starts a new game after this many seconds, whatever happens. Shorter gives more fresh "
        "starts. 0 = never."
    ),
    "terminals.end_on_touch": "Ends the game at the first touch. Only for practising to reach the ball.",
    "terminals.end_on_landing": (
        "Ends the game once every car stands on its wheels. Only for practising to land."
    ),
    "terminals.truncate_on_ball_landing": (
        "How often a game is cut when the ball comes down: 0.1 = one time in ten. More games then"
        " start from the starts you chose. 0 = never."
    ),
    # ---- network ----
    "model.value_heads": (
        "How many judges the bot has, by name. 'main' is the usual one; the others belong to the "
        "goal critic and the hopeful judges."
    ),
    "model.residual": (
        "Lets each layer only add a change to what came before. Makes deep networks easier to train."
    ),
    "model.layer_norm": "Keeps the numbers inside the network at a steady size. Leave it on.",
    "model.input_map": (
        "Belongs to a bot brought over from another trainer: how it reads the game. Leave it."
    ),
    "model.init": "How a new brain's numbers are drawn at the start. No difference was measured.",
    "model.activation": "What happens between two layers. 'leaky_relu' is right for new bots.",
    "model.attention_skip": (
        "With attention: the other layers also see the ball, the own car and the pads directly."
    ),
    "model.transformer_pads": (
        "With a transformer: it looks at each boost pad as it looks at a car. Slower."
    ),
    "model.transformer_readout": (
        "With a transformer: whether the last layers read the own car, or a summary of all."
    ),
    # ---- self-play, exploiters ----
    "selfplay.enabled": (
        "Some of its games are against older versions of itself, so it does not forget how to "
        "beat them. Not measured yet."
    ),
    "selfplay.past_share": (
        "How many of its games are against older versions: 0.2 = one in five. More forgets less, "
        "but learns less against its newest self."
    ),
    "selfplay.active_opponents": (
        "How many different older versions play at a time. More variety, slower training."
    ),
    "selfplay.snapshot_steps": (
        "Keeps an older version every this many steps. Larger numbers make them differ more."
    ),
    "selfplay.pool_size": "How many older versions are kept. The ones most alike go first.",
    "selfplay.pool_disk_mb": "How much disk space they may use, in MB.",
    "selfplay.matchmaking": (
        "Which older versions it meets: 'variance' picks close matches, 'uniform' all alike."
    ),
    "selfplay.flat_rating_steps": "Warns when its rating has not gone up for this many steps. 0 = never.",
    "exploiters.every_steps": (
        "Steps between two such phases. Fewer finds weak spots more often and costs more time."
    ),
    "exploiters.every_multiple": (
        "Waits this many times as long as the last copy trained. 0 = a fixed distance."
    ),
    "exploiters.min_steps": "The least a copy trains before it may stop.",
    "exploiters.max_steps": (
        "The most a copy trains. More finds harder weak spots and holds the bot up longer."
    ),
    "exploiters.target_share": "The copy is done once it scores this share of the goals: 0.6 = six in ten.",
    "exploiters.min_share": "Below this share of the goals a copy found nothing and is thrown away.",
    "exploiters.window_games": "Over how many games that share is measured. More is surer.",
    "exploiters.retire_share": (
        "A copy stops playing once the bot scores this share against it. 0 = it stays."
    ),
    "exploiters.share": "How many of the bot's games are against these copies: 0.15 = about one in seven.",
    "exploiters.keep": "How many of the newest copies stay as opponents.",
    "exploiters.reward": "What a copy is paid for: the same as the bot, or goals alone.",
    "exploiters.policy_lr": "How fast a copy learns. Higher finds a weak spot sooner. 0 = like the bot.",
    "exploiters.value_lr": "How fast a copy's judge learns. 0 = like the bot.",
    # ---- strength ----
    "strength.anchor_every_steps": "Steps between two of these fixed saves.",
    "strength.points": (
        "Rounds played against each at every rating, from a kickoff to a goal. More is surer and "
        "takes longer."
    ),
    "strength.rate_every": "Rates every save (1), every second one (2) and so on. Higher saves time.",
    # ---- start from another bot ----
    "start_from.enabled": (
        "On: it begins with another bot's brain, not from nothing. Only counts at its first start."
    ),
    "start_from.run": "The bot it begins from.",
    "start_from.at": "Which of that bot's saves. 0 = the newest.",
    # ---- replays first ----
    "pretrain.replays": "The folders with your replays. Empty = the ones Rocket League saves itself.",
    "pretrain.limit": "The most replays it copies, newest first. More copies better and takes longer.",
    "pretrain.passes": (
        "How often it goes through each replay. More copies closer; 1 or 2 is plenty with many replays."
    ),
    "pretrain.team_sizes": "The game sizes it copies: 1, 2, 3. Empty = its own size.",
    "pretrain.batch_replays": (
        "How many replays are read at a time: any number of replays then fits in memory. 0 = all "
        "at once, for a few hundred."
    ),
    "pretrain.keep_batches": (
        "How many of these groups stay in memory and are learned from again. More needs more memory."
    ),
    "pretrain.workers": (
        "Replays read at the same time. More is faster until the PC is full. 0 = it chooses."
    ),
    "pretrain.continue_from": "Goes on from another bot's copy, by its name.",
    "pretrain.new_only": "Leaves out the replays copied before.",
    "pretrain.converter": (
        "The program that reads the replays. 'nitro' is the faster one and gives the same."
    ),
    "pretrain.fit_timing": (
        "Works out more exactly when each button was pressed. Slower to read, closer to the player."
    ),
    "pretrain.keep_converted": (
        "Keeps the replays once read, so the next bot starts sooner. Takes disk space."
    ),
    "pretrain.prev_action_dropout": (
        "How often its last move is hidden while it copies, so it watches the game and does not "
        "just repeat itself. 0 = never."
    ),
    "pretrain.lr": "How big its steps are while it copies. Large networks want less: 0.0001 to 0.0002.",
    "pretrain.lr_end_share": "How small they get toward the end: 0.1 = a tenth. 1 = the same throughout.",
    "pretrain.minibatch": (
        "Moments per learning step while it copies. More is faster on a large graphics card."
    ),
    "pretrain.measure_every": (
        "Every how many rounds it checks itself on replays it has not learned. Higher saves time."
    ),
    "pretrain.save_every": "Saves the copy every this many replays, so you can watch it already.",
    "pretrain.skill_every": (
        "Every how many rounds the copy plays its earlier self, to see if it really gets better. 0 = off."
    ),
    "pretrain.skill_points": "Goals played for in that check. More is surer and takes longer.",
    "pretrain.value_warmup_steps": (
        "For this many steps after copying only its judge learns, so its first training does not "
        "spoil the copy."
    ),
    # ---- replays in training ----
    "replay_mix.share": (
        "How many of its learning steps copy replays: 0.2 = one in five. More plays like the "
        "players, less finds its own way."
    ),
    "replay_mix.lr": "How big those steps are. Keep them well below the learning rate.",
    "replay_mix.minibatch": "Moments per such step.",
    "replay_mix.replays": "The folders with your converted replays. Empty = the ones NitroLearn keeps.",
    "replay_mix.kickoff_only_seconds": (
        "Copies only kickoffs, up to this many seconds after the first touch. 0 = all play."
    ),
    # ---- other bots, multi-model ----
    "opponents.games": ("How many of its games are against one RLBot bot of your choice. 0 = none."),
    "opponents.my_bots": ("Other bots of yours that it plays against. They do not learn from it."),
    "opponents.my_bots_share": ("How many of its games are against them, shared equally: 0.1 = one in ten."),
    "opponents.bot": "The folder of that bot, or its bot.toml.",
    "opponents.answer_ms": "How long the game waits for its answer before its car keeps going as it was.",
    "opponents.ticks_per_packet": (
        "Shows it the game every this many ticks. Higher is faster and makes it react later."
    ),
    "opponents.one_thread": (
        "Allows each of its programs one processor thread. Helps when many run at once."
    ),
    "opponents.start_seconds": "How long it may take to start before NitroLearn gives up on it.",
    "selector.specialists": "The bots inside this one. A small brain picks which of them drives.",
    "selector.min_hold_seconds": "How long a pick lasts at least. Higher changes less often.",
    "selector.switch_cost": "What every change costs in reward. Higher changes less often.",
    "selector.min_share": "The least each bot should drive, in percent.",
    "selector.share_bonus_rate": "How hard it is pushed toward that.",
    "selector.standardise_values": (
        "Shows the picker how good each bot finds the moment, compared with its usual."
    ),
    "selector.goal_heads": "Each bot also guesses whether a goal is coming, which helps the picker.",
    "selector.goal_head_seconds": "How far ahead that guess looks.",
    "selector.train_models": "The bots inside go on learning too, not only the picker.",
    "selector.model_lr": "How fast the bots inside learn. Keep it small.",
    "selector.model_pull": "How hard each one is held near how it began. Higher forgets less.",
    "selector.models_start_after": "They begin to learn after this many steps.",
    "selector.models_ramp_steps": "Their learning rate rises over this many steps.",
    "selector.train_schedule": "The picker and the bots learn together, or in turns.",
    "selector.alternate_iterations": "How many updates each turn lasts.",
    # ---- speed ----
    "run.precision": (
        "'fp16' trains large networks faster on a graphics card. 'fp32' is exact and right for small ones."
    ),
    "env.threads": (
        "How many processor threads play the games. 0 = it chooses. Fewer leaves the PC free for "
        "other things."
    ),
    "run.device": (
        "What does the learning: the graphics card or the processor. 'auto' takes the card when there is one."
    ),
    "run.cards": "How many graphics cards train this bot together.",
    "run.cards_sum_precision": "How exactly the cards tell each other what they learned. 'fp32' is exact.",
    "run.cards_graphed_steps": _SPEED + "Records the learning steps on several cards too.",
    "run.cards_pin_threads": _SPEED + "Gives each card its own part of the processor.",
    "run.cards_check_every": "How often the cards check that they still agree. Higher checks less.",
    "run.fp16_sums": (
        "Lets the card add up in half precision too: faster on GeForce cards. Not yet checked for learning."
    ),
    "run.deterministic": (
        "The same settings give exactly the same bot again. Slower; only for careful tests."
    ),
    "ppo.microbatch": (
        "Works out each learning step in parts of this size: fits large bots on a small card, a "
        "little slower. 0 = in one go."
    ),
    "ppo.graphed_steps": _SPEED + "Records the learning step so that the card runs it in one go.",
    "ppo.lean_heads_pass": _SPEED + "The extra judges look only at the cars that learn.",
    "ppo.muon_batched": _SPEED + "Muon does weights of the same shape together.",
    "model.fused_norm": (_SPEED + "Two steps of every layer become one. Worth it with large networks."),
    "model.attention_fast": _SPEED + "Attention in fewer, larger steps.",
    "model.lean_attention": _SPEED + "Attention in fewer steps.",
    "model.small_attention": _SPEED + "NitroLearn's own way to do attention over a few cars.",
    "env.groups": (
        "While one group of games plays, the network thinks for the other. 2 is right for almost everyone."
    ),
    "env.pipelined_inference": _SPEED
    + ("Gets the next group's thinking ready while the last one still runs."),
    "env.concurrent_passes": _SPEED
    + ("The card thinks for the bot, its judge and older versions at the same time."),
    "env.card_starts_games": _SPEED + "The card itself starts the next games, without waiting for Python.",
    # ---- saving and the run ----
    "run.checkpoint_minutes": (
        "How often the bot is saved while it trains. A crash loses what came after the last save."
    ),
    "run.checkpoint_steps": "Saves every this many steps, not by the clock. 0 = by the clock.",
    "run.milestone_steps": (
        "Keeps one save for good every this many steps, to compare with or play against. 0 = none."
    ),
    "run.saves_disk_gb": (
        "The most disk space its saves may take, in GB. The oldest go first. 0 = no limit."
    ),
    "run.metrics_max_mb": "The most disk space the charts' numbers may take, in MB. 0 = no limit.",
    "run.auto_restart": "Starts training again after a crash or a restart of the PC, from its newest save.",
    "run.auto_restart_limit": "Gives up after this many crashes in a row without a new save.",
    "run.on_training_problem": "When the numbers break: stop and say so, or only warn and go on.",
    "run.missing_data": (
        "When some of its replays or older versions are gone: only say so, or do not start."
    ),
    "run.seed": "Another number plays other random games. The same number and settings play the same ones.",
    "run.report_minutes": "How often the progress report is written anew.",
    "run.console_seconds": "How often the console prints its numbers.",
    "run.skills_every": (
        "Tests the bot's skills after every this many saves and keeps the results. Training waits"
        " meanwhile. 0 = off."
    ),
    "run.skills_games": "How often each skill is tried in that test. More is surer and takes longer.",
    # ---- tracking ----
    "wandb.enabled": "Sends the charts to the website Weights & Biases as well. You need an account there.",
    "wandb.project": "The project they go to there.",
    "wandb.entity": "Your user or team name there. Empty = your own.",
    "wandb.name": "The bot's name there. Empty = its name here.",
    "wandb.group": "Shows several bots together there. Empty = none.",
    "wandb.tags": "Words to find it by there.",
    "wandb.mode": "'online' sends while it trains. 'offline' keeps it here to send later.",
}
