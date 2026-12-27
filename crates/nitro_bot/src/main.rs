//! The bot program RLBot starts:
//! `nitro_bot <policy.nwt> [--sample] [--seed N] [--latency T] [--trained-size-only] [--threads N]
//! [--no-decider] [--meshes <folder>]`.
//!
//! RLBot sets the server address and the agent id in the environment (`rlbot::util::AgentEnvironment`).
//! One process drives every car RLBot hands it (`hivemind = true` in bot.toml), each on its own thread.
//! The cars share one copy of the policy and one decider thread: each packet is answered at once,
//! the network runs while the game plays the action delay, and cars deciding at the same tick share one
//! pass. `--no-decider` decides on each car's packet thread instead, answering after the decision.
//!
//! A policy trained with ball prediction asks RLBot for its ball prediction and reads it at whole decisions
//! ahead; `--meshes` (a folder of collision meshes) lets the bot predict the ball itself when RLBot sends
//! none. Without either it coasts and says so.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};

use nitro_bot::decider::Decider;
use nitro_bot::{Choice, NitroBot, controller_state};
use nitro_core::policy::Policy;
use rlbot::RLBotConnection;
use rlbot::agents::{BotAgent, run_bot_agents};
use rlbot::flat::{
    BallPrediction, ControllableInfo, FieldInfo, GamePacket, MatchConfiguration, PlayerInput,
};
use rlbot::util::{AgentEnvironment, PacketQueue};

/// Prints a line, and keeps it in the bot's folder (`nitro_bot::said`).
macro_rules! say {
    ($($text:tt)*) => {
        nitro_bot::said::say(&format!($($text)*))
    };
}

/// The same for what went wrong.
macro_rules! complain {
    ($($text:tt)*) => {
        nitro_bot::said::complain(&format!($($text)*))
    };
}

struct Settings {
    policy: PathBuf,
    choice: Choice,
    seed: u64,
    latency: u32,
    /// Coast in matches bigger than the policy trained for, even with an attention network.
    trained_size_only: bool,
    /// Threads each decision pass is split across.
    threads: usize,
    /// Decide on each car's packet thread instead of the shared decider.
    no_decider: bool,
    /// Collision meshes, to predict the ball when RLBot's prediction is missing.
    meshes: Option<PathBuf>,
}

// `BotAgent::new` takes no arguments of ours, so the command line is kept here for it.
static SETTINGS: OnceLock<Settings> = OnceLock::new();
/// The policy, loaded once for every car.
static POLICY: OnceLock<Arc<Policy>> = OnceLock::new();
/// The cars' decider (absent with `--no-decider`).
static DECIDER: OnceLock<Arc<Decider>> = OnceLock::new();
/// Whether `--meshes` loaded the collision meshes, so the bot can predict the ball itself.
static MESHES_LOADED: OnceLock<bool> = OnceLock::new();

struct Agent {
    index: u32,
    bot: Option<NitroBot>,
}

impl BotAgent for Agent {
    fn new(
        _team: u32,
        controllable: ControllableInfo,
        _match_configuration: Arc<MatchConfiguration>,
        field_info: Arc<FieldInfo>,
        _queue: &mut PacketQueue,
    ) -> Self {
        let settings = SETTINGS
            .get()
            .expect("settings are set before the agents start");
        let policy = POLICY
            .get()
            .expect("the policy is loaded before the agents start");
        let bot = NitroBot::new(
            policy.clone(),
            &field_info,
            controllable.index as usize,
            settings.choice,
            settings.seed ^ u64::from(controllable.index),
            settings.latency,
        )
        .map(|mut bot| {
            if settings.trained_size_only {
                bot.keep_to_trained_size();
            }
            bot.set_threads(settings.threads);
            if let Some(decider) = DECIDER.get() {
                bot.use_decider(decider.seat());
            }
            if MESHES_LOADED.get().copied().unwrap_or(false) {
                bot.predict_ball_itself();
            }
            bot
        });
        match &bot {
            Ok(_) => say!("nitro_bot: car {} ready.", controllable.index),
            Err(problem) => say!(
                "nitro_bot: car {} cannot play: {problem}",
                controllable.index
            ),
        }
        Self {
            index: controllable.index,
            bot: bot.ok(),
        }
    }

    fn tick(&mut self, packet: &GamePacket, queue: &mut PacketQueue) {
        let Some(bot) = self.bot.as_mut() else {
            return;
        };
        let controls = bot.controls(packet);
        queue.push(PlayerInput {
            player_index: self.index,
            controller_state: controller_state(controls),
        });
    }

    fn on_ball_prediction(&mut self, prediction: &BallPrediction, _queue: &mut PacketQueue) {
        if let Some(bot) = self.bot.as_mut() {
            bot.set_ball_prediction(prediction);
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        if let Some(bot) = &self.bot {
            let stats = bot.rhythm_stats();
            say!(
                "nitro_bot: car {}: {} decisions, {} late (dropped packets), {} missed.",
                self.index,
                stats.decisions,
                stats.late,
                stats.missed
            );
            let times = bot.decision_times();
            if times.decisions > 0 {
                say!(
                    "nitro_bot: car {}: deciding took {:.1} ms on average, {:.1} ms at most; {} of {} slower \
                     than the {:.1} ms the action delay leaves (those acted late); {} packets waited for a \
                     decision; {} decisions shared a pass with another car.",
                    self.index,
                    times.total_ms / times.decisions as f64,
                    times.slowest_ms,
                    times.over_budget,
                    times.decisions,
                    times.budget_ms,
                    times.waited,
                    times.batched
                );
            }
        }
    }
}

fn parse_args() -> Result<Settings, String> {
    let mut policy = None;
    let mut choice = Choice::MostLikely;
    let mut seed = 0;
    // Ticks the game takes to apply a sent control beyond the training rhythm (`--latency`).
    let mut latency = 0;
    let mut trained_size_only = false;
    // 2 halves a large network's decision time with the same decisions (a big 2v2 transformer:
    // 11.4 ms -> 4.9 ms a car on 4 cores); more threads than cores free makes it slower. With the
    // decider the two cars of a 2v2 share one pass on these threads.
    let mut threads = 2;
    let mut no_decider = false;
    let mut meshes = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sample" => choice = Choice::Sample,
            "--seed" => {
                seed = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("--seed needs a whole number")?;
            }
            "--latency" => {
                latency = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("--latency needs a whole number of ticks")?;
            }
            "--trained-size-only" => trained_size_only = true,
            "--threads" => {
                threads = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .filter(|&n| n >= 1)
                    .ok_or("--threads needs a whole number, 1 or more")?;
            }
            "--no-decider" => no_decider = true,
            "--meshes" => {
                meshes = Some(PathBuf::from(
                    args.next().ok_or("--meshes needs a folder name")?,
                ))
            }
            "--help" | "-h" => return Err(String::new()),
            other if policy.is_none() && !other.starts_with('-') => {
                policy = Some(PathBuf::from(other))
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(Settings {
        policy: policy.ok_or("the policy file is missing")?,
        choice,
        seed,
        latency,
        trained_size_only,
        threads,
        no_decider,
        meshes,
    })
}

/// rlbot 0.6.0 panics "channel recv failed" in a bot's thread when RLBot closes the connection without a
/// disconnect signal: teardown only. Say so in one line; every other panic keeps the default report.
fn is_rlbot_teardown(message: Option<&str>, file: &str) -> bool {
    let file = file.replace('\\', "/");
    message == Some("channel recv failed")
        && (file.contains("rlbot") || file.ends_with("agents/bot.rs"))
}

fn quiet_rlbot_teardown() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info.payload();
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        let file = info.location().map_or("", |at| at.file());
        if is_rlbot_teardown(message, file) {
            complain!("nitro_bot: RLBot closed the connection; this bot stops.");
        } else {
            nitro_bot::said::note(&format!("nitro_bot: stopped by a fault: {info}"));
            default(info);
        }
    }));
}

fn main() -> ExitCode {
    if AgentEnvironment::from_env().agent_id.is_some() {
        nitro_bot::said::keep(Path::new(nitro_bot::said::FILE)); // RLBot runs it from the bot's folder
    }
    quiet_rlbot_teardown();
    let settings = match parse_args() {
        Ok(settings) => settings,
        Err(problem) => {
            if !problem.is_empty() {
                complain!("nitro_bot: {problem}");
            }
            complain!(
                "usage: nitro_bot <policy.nwt> [--sample] [--seed N] [--latency T] [--trained-size-only] \
                 [--threads N] [--no-decider] [--meshes <folder>]"
            );
            return ExitCode::FAILURE;
        }
    };
    // Load once up front so a bad file fails here, with a reason, instead of in every agent thread.
    let policy = match Policy::load(&settings.policy) {
        Ok(policy) => policy,
        Err(err) => {
            complain!("nitro_bot: {err}");
            return ExitCode::FAILURE;
        }
    };
    let header = policy.header();
    say!(
        "nitro_bot: policy from run '{}' ({} agent steps, {}v{}, tick skip {}, action delay {}; controls \
         sent {} tick(s) early for the game's input latency, see --latency).",
        header.run,
        header.agent_steps,
        header.game.team_size,
        header.game.team_size,
        header.game.tick_skip,
        header.game.action_delay,
        settings.latency
    );
    if policy.reads_any_cars() {
        say!(
            "nitro_bot: an attention network: it plays any number of cars a side (its skill is measured \
             only at the sizes it trained at)."
        );
    }
    if policy.is_selector() {
        say!(
            "nitro_bot: a multi-model bot over {}.",
            policy.specialists().join(", ")
        );
    }
    // The policy or any of its models' views (a multi-model bot) may read the prediction.
    let wants_prediction = nitro_bot::wants_ball_prediction(&policy);
    if wants_prediction {
        if header.game.ball_prediction.is_empty() {
            say!(
                "nitro_bot: a model was trained with ball prediction: reading RLBot's prediction."
            );
        } else {
            say!(
                "nitro_bot: trained with ball prediction: reading RLBot's prediction at {:?} s.",
                header.game.ball_prediction
            );
        }
    }
    let mut meshes_loaded = false;
    if let Some(folder) = &settings.meshes {
        match nitro_core::meshes::load(folder) {
            Ok(report) if report.is_complete() => {
                meshes_loaded = true;
                if wants_prediction {
                    say!(
                        "nitro_bot: collision meshes loaded: the bot predicts the ball itself when RLBot's \
                         prediction is missing."
                    );
                }
            }
            Ok(report) => say!(
                "nitro_bot: only {}/{} soccar collision meshes in {}; not predicting the ball itself.",
                report.soccar_recognized,
                nitro_core::meshes::SOCCAR_MESH_COUNT,
                folder.display()
            ),
            Err(err) => say!("nitro_bot: --meshes: {err}; not predicting the ball itself."),
        }
    }
    MESHES_LOADED.set(meshes_loaded).expect("set once");
    let policy = Arc::new(policy);
    // A multi-model bot decides on the packet's thread: its selector state lives with the car.
    if !settings.no_decider && !policy.is_selector() {
        DECIDER
            .set(Decider::start(policy.clone(), settings.threads))
            .ok()
            .expect("set once");
    }
    POLICY.set(policy).expect("set once");
    SETTINGS.set(settings).ok().expect("set once");

    let AgentEnvironment {
        server_addr,
        agent_id,
    } = AgentEnvironment::from_env();
    let agent_id = agent_id.unwrap_or_else(|| "nitrolearn/nitro-bot".into());
    let connection = match RLBotConnection::new(&server_addr) {
        Ok(connection) => connection,
        Err(err) => {
            complain!("nitro_bot: cannot connect to RLBot at {server_addr}: {err}");
            return ExitCode::FAILURE;
        }
    };
    say!("nitro_bot: connected to RLBot at {server_addr} as '{agent_id}'.");
    let outcome = run_bot_agents::<Agent>(agent_id, wants_prediction, false, connection);
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            complain!("nitro_bot: stopped with an error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_rlbot_teardown;

    #[test]
    fn only_rlbots_channel_closed_panic_is_quieted() {
        let unix = "/root/.cargo/registry/src/index.crates.io-x/rlbot-0.6.0/src/agents/bot.rs";
        let windows = r"D:\cargo\registry\src\index.crates.io-x\rlbot-0.6.0\src\agents\bot.rs";
        assert!(is_rlbot_teardown(Some("channel recv failed"), unix));
        assert!(is_rlbot_teardown(Some("channel recv failed"), windows));
        assert!(is_rlbot_teardown(
            Some("channel recv failed"),
            "src/agents/bot.rs"
        ));
        assert!(!is_rlbot_teardown(Some("Couldn't send outgoing"), unix));
        assert!(!is_rlbot_teardown(None, unix));
        assert!(!is_rlbot_teardown(
            Some("channel recv failed"),
            "crates/nitro_bot/src/main.rs"
        ));
    }
}
