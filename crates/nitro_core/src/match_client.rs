//! Starting a match through RLBot v5's server and following it: the side of its protocol that asks for a match,
//! where `rlbot_client` is a bot's side. NitroLearn only connects to RLBot's own server on this PC; it opens no port.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use rlbot_flat::flat::{
    ConnectionSettings, CoreMessage, CorePacket, CorePacketRef, CustomBot, ExistingMatchBehavior,
    GamePacket, Human, InitComplete, InterfaceMessage, InterfacePacket, Launcher, LoadoutPaint,
    MatchConfiguration, MatchLengthMutator, MatchPhase, MutatorSettings, PlayerClass,
    PlayerConfiguration, PlayerLoadout, PsyonixBot, PsyonixSkill, StopCommand,
};
use rlbot_flat::planus::{self, ReadAsRoot};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A car of the match as the caller names it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Car {
    /// "human", "bot" or "psyonix".
    kind: String,
    team: u32,
    #[serde(default)]
    name: String,
    /// A bot's folder, where RLBot runs `run_command`.
    #[serde(default)]
    root_dir: String,
    #[serde(default)]
    run_command: String,
    #[serde(default)]
    agent_id: String,
    #[serde(default)]
    hivemind: bool,
    /// Rocket League's own bot: "Beginner", "Rookie", "Pro" or "AllStar".
    skill: Option<PsyonixSkill>,
    /// The car's look: a loadout.toml's table, with its `paint` table.
    #[serde(default)]
    loadout: Map<String, Value>,
}

/// The match as the caller names it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wanted {
    launcher: Launcher,
    #[serde(default)]
    launcher_arg: String,
    map: String,
    length: MatchLengthMutator,
    cars: Vec<Car>,
    #[serde(default)]
    skip_replays: bool,
    /// Whether bots may ask for another game speed.
    #[serde(default)]
    state_setting: bool,
}

/// `T`'s default with the fields `given` names in their place; a name `T` does not have changes nothing.
fn over_default<T: Default + Serialize + DeserializeOwned>(
    given: &Map<String, Value>,
) -> Result<T, String> {
    let mut whole = serde_json::to_value(T::default()).map_err(|e| e.to_string())?;
    if let Some(fields) = whole.as_object_mut() {
        for (key, value) in given {
            if let Some(field) = fields.get_mut(key) {
                *field = value.clone();
            }
        }
    }
    serde_json::from_value(whole).map_err(|e| e.to_string())
}

fn loadout(given: &Map<String, Value>) -> Result<Option<Box<PlayerLoadout>>, String> {
    if given.is_empty() {
        return Ok(None);
    }
    let mut look: PlayerLoadout =
        over_default(given).map_err(|e| format!("the car's look: {e}"))?;
    if let Some(Value::Object(paint)) = given.get("paint") {
        let paint: LoadoutPaint =
            over_default(paint).map_err(|e| format!("the car's paint: {e}"))?;
        look.loadout_paint = Some(Box::new(paint));
    }
    Ok(Some(Box::new(look)))
}

fn player(car: Car) -> Result<PlayerConfiguration, String> {
    let variety = match car.kind.as_str() {
        "human" => PlayerClass::Human(Box::new(Human {})),
        "bot" => PlayerClass::CustomBot(Box::new(CustomBot {
            loadout: loadout(&car.loadout)?,
            name: car.name,
            root_dir: car.root_dir,
            run_command: car.run_command,
            agent_id: car.agent_id,
            hivemind: car.hivemind,
            environment: None,
        })),
        "psyonix" => PlayerClass::PsyonixBot(Box::new(PsyonixBot {
            loadout: loadout(&car.loadout)?,
            name: car.name,
            bot_skill: car.skill.unwrap_or(PsyonixSkill::AllStar),
        })),
        other => return Err(format!("no such player: '{other}'")),
    };
    Ok(PlayerConfiguration {
        variety,
        team: car.team,
        player_id: 0, // the server gives them out
    })
}

/// The match `text` (JSON: `Wanted`) asks for, as RLBot takes it.
pub fn configuration(text: &str) -> Result<MatchConfiguration, String> {
    let wanted: Wanted = serde_json::from_str(text).map_err(|e| e.to_string())?;
    Ok(MatchConfiguration {
        launcher: wanted.launcher,
        launcher_arg: wanted.launcher_arg,
        auto_start_agents: true,
        wait_for_agents: true,
        game_map_upk: wanted.map,
        player_configurations: wanted
            .cars
            .into_iter()
            .map(player)
            .collect::<Result<_, _>>()?,
        skip_replays: wanted.skip_replays,
        mutators: Some(Box::new(MutatorSettings {
            match_length: wanted.length,
            ..Default::default()
        })),
        existing_match_behavior: ExistingMatchBehavior::Restart,
        enable_state_setting: wanted.state_setting,
        ..Default::default()
    })
}

/// What a game packet says about the match.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Seen {
    /// The phase's name as RLBot writes it: "Inactive", "Countdown", "Active", "Ended", ...
    pub phase: String,
    pub frame: u32,
    pub time_remaining: f32,
    pub overtime: bool,
    pub unlimited: bool,
    /// Goals of Blue and Orange.
    pub score: [u32; 2],
    pub cars: Vec<SeenCar>,
}

impl Seen {
    pub fn json(&self) -> String {
        serde_json::to_string(self).expect("numbers and names")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SeenCar {
    pub name: String,
    pub team: u32,
    pub is_bot: bool,
    /// Whether the game last had a control from it other than all zeros.
    pub acting: bool,
    pub goals: u32,
}

fn seen(packet: &GamePacket) -> Seen {
    let info = &packet.match_info;
    let score = |team: u32| {
        packet
            .teams
            .iter()
            .find(|t| t.team_index == team)
            .map_or(0, |t| t.score)
    };
    Seen {
        phase: format!("{:?}", info.match_phase),
        frame: info.frame_num,
        time_remaining: info.game_time_remaining,
        overtime: info.is_overtime,
        unlimited: info.is_unlimited_time,
        score: [score(0), score(1)],
        cars: packet
            .players
            .iter()
            .map(|p| SeenCar {
                name: p.name.clone(),
                team: p.team,
                is_bot: p.is_bot,
                acting: p.last_input != Default::default(),
                goals: p.score_info.goals,
            })
            .collect(),
    }
}

/// What `MatchClient::follow` came back with.
#[derive(Debug, PartialEq)]
pub enum Followed {
    /// The newest state of the match, or None when nothing came in the time given.
    Match(Option<Seen>),
    /// RLBot's server ended the connection.
    Closed,
}

pub struct MatchClient {
    stream: TcpStream,
    builder: planus::Builder,
    /// Bytes read that are not a whole message yet.
    pending: Vec<u8>,
}

fn broken(e: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::new(ErrorKind::InvalidData, e.to_string())
}

impl MatchClient {
    /// Connects to RLBot's server on this PC, waiting up to `patience` for it to answer.
    pub fn connect(port: u16, patience: Duration) -> std::io::Result<Self> {
        let at = SocketAddr::from(([127, 0, 0, 1], port));
        let stream = TcpStream::connect_timeout(&at, patience)?;
        stream.set_nodelay(true)?;
        let mut client = Self {
            stream,
            builder: planus::Builder::new(),
            pending: Vec::new(),
        };
        client.send(InterfaceMessage::ConnectionSettings(Box::new(
            ConnectionSettings {
                agent_id: String::new(),
                wants_ball_predictions: false,
                wants_comms: false,
                close_between_matches: false,
            },
        )))?;
        Ok(client)
    }

    /// Asks for the match; its packets follow (`follow`).
    pub fn start(&mut self, wanted: MatchConfiguration) -> std::io::Result<()> {
        self.send(InterfaceMessage::MatchConfiguration(Box::new(wanted)))?;
        self.send(InterfaceMessage::InitComplete(Box::new(InitComplete {})))
    }

    /// Ends the match; with `server`, RLBot's server closes too.
    pub fn stop(&mut self, server: bool) -> std::io::Result<()> {
        self.send(InterfaceMessage::StopCommand(Box::new(StopCommand {
            shutdown_server: server,
        })))
    }

    fn send(&mut self, message: InterfaceMessage) -> std::io::Result<()> {
        self.builder.clear();
        let packet: InterfacePacket = message.into();
        let bytes = self.builder.finish(packet, None);
        let len = u16::try_from(bytes.len()).map_err(broken)?;
        let mut frame = Vec::with_capacity(bytes.len() + 2);
        frame.extend_from_slice(&len.to_be_bytes());
        frame.extend_from_slice(bytes);
        self.stream.write_all(&frame)
    }

    /// Reads what the server sends for `time` (game packets come up to 240 times a second) and gives the last
    /// packet's match. The end of a match (`MatchPhase::Ended`) comes back at once, so it is never missed.
    pub fn follow(&mut self, time: Duration) -> std::io::Result<Followed> {
        let until = Instant::now() + time;
        let mut newest = None;
        let mut chunk = vec![0u8; 1 << 16];
        loop {
            while let Some(message) = self.whole_message()? {
                match message {
                    CoreMessage::GamePacket(packet) => {
                        let ended = packet.match_info.match_phase == MatchPhase::Ended;
                        newest = Some(seen(&packet));
                        if ended {
                            return Ok(Followed::Match(newest));
                        }
                    }
                    CoreMessage::DisconnectSignal(_) => return Ok(Followed::Closed),
                    _ => {}
                }
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(Followed::Match(newest));
            }
            self.stream
                .set_read_timeout(Some(left.max(Duration::from_millis(1))))?;
            match self.stream.read(&mut chunk) {
                Ok(0) => return Ok(Followed::Closed),
                Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
                Err(e) => match e.kind() {
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {}
                    ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted => {
                        return Ok(Followed::Closed);
                    }
                    _ => return Err(e),
                },
            }
        }
    }

    /// The next whole message of `pending`. One this version does not know (a newer RLBot's) is left out.
    fn whole_message(&mut self) -> std::io::Result<Option<CoreMessage>> {
        loop {
            let Some(len) = self.pending.first_chunk::<2>() else {
                return Ok(None);
            };
            let end = 2 + usize::from(u16::from_be_bytes(*len));
            if self.pending.len() < end {
                return Ok(None);
            }
            let read =
                CorePacketRef::read_as_root(&self.pending[2..end]).and_then(CorePacket::try_from);
            self.pending.drain(..end);
            if let Ok(packet) = read {
                return Ok(Some(packet.message));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlbot_flat::flat::{InterfacePacketRef, MatchInfo, TeamInfo};
    use std::net::TcpListener;

    const WANTED: &str = r#"{"launcher": "Epic", "map": "Stadium_P", "length": "FiveMinutes", "cars": [
        {"kind": "human", "team": 0},
        {"kind": "bot", "team": 1, "name": "Mine", "root_dir": "C:\\bots\\Mine", "run_command": ".\\nitro_bot.exe policy.nwt",
         "agent_id": "nitrolearn/mine", "hivemind": true, "loadout": {"car_id": 23, "unknown": 1, "paint": {"car_paint_id": 12}}},
        {"kind": "psyonix", "team": 1, "skill": "Rookie"}]}"#;

    fn frame(message: CoreMessage) -> Vec<u8> {
        let packet: CorePacket = message.into();
        let mut builder = planus::Builder::new();
        let bytes = builder.finish(packet, None);
        let mut out = u16::try_from(bytes.len()).unwrap().to_be_bytes().to_vec();
        out.extend_from_slice(bytes);
        out
    }

    fn packet(phase: MatchPhase, score: [u32; 2]) -> Vec<u8> {
        frame(CoreMessage::GamePacket(Box::new(GamePacket {
            match_info: Box::new(MatchInfo {
                match_phase: phase,
                ..Default::default()
            }),
            teams: (0..2)
                .map(|t| TeamInfo {
                    team_index: t,
                    score: score[t as usize],
                })
                .collect(),
            ..Default::default()
        })))
    }

    fn read(stream: &mut TcpStream) -> InterfaceMessage {
        let mut len = [0u8; 2];
        stream.read_exact(&mut len).unwrap();
        let mut body = vec![0u8; usize::from(u16::from_be_bytes(len))];
        stream.read_exact(&mut body).unwrap();
        rlbot_flat::flat::InterfacePacket::try_from(
            InterfacePacketRef::read_as_root(&body).unwrap(),
        )
        .unwrap()
        .message
    }

    #[test]
    fn the_match_asked_for_is_the_match_sent() {
        let made = configuration(WANTED).unwrap();
        assert_eq!(made.launcher, Launcher::Epic);
        assert!(made.wait_for_agents && made.auto_start_agents);
        assert_eq!(made.player_configurations.len(), 3);
        let PlayerClass::CustomBot(bot) = &made.player_configurations[1].variety else {
            panic!("the second car is the bot");
        };
        assert_eq!(bot.run_command, ".\\nitro_bot.exe policy.nwt");
        let look = bot.loadout.as_ref().unwrap();
        assert_eq!((look.car_id, look.team_color_id), (23, 0));
        assert_eq!(look.loadout_paint.as_ref().unwrap().car_paint_id, 12);
        let PlayerClass::PsyonixBot(own) = &made.player_configurations[2].variety else {
            panic!("the third car is Rocket League's");
        };
        assert_eq!(own.bot_skill, PsyonixSkill::Rookie);
        assert!(configuration(&WANTED.replace("human", "alien")).is_err());
        assert!(configuration(&WANTED.replace("\"map\"", "\"mapp\"")).is_err());
    }

    #[test]
    fn a_match_is_started_followed_and_stopped() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            assert!(matches!(
                read(&mut stream),
                InterfaceMessage::ConnectionSettings(_)
            ));
            let InterfaceMessage::MatchConfiguration(game) = read(&mut stream) else {
                panic!("a match is asked for");
            };
            assert_eq!(*game, configuration(WANTED).unwrap());
            assert!(matches!(
                read(&mut stream),
                InterfaceMessage::InitComplete(_)
            ));
            // In pieces, with a message nobody knows between two packets.
            let mut bytes = packet(MatchPhase::Active, [0, 0]);
            bytes.extend_from_slice(&[0, 4, 9, 9, 9, 9]);
            bytes.extend_from_slice(&packet(MatchPhase::Active, [1, 2]));
            for piece in bytes.chunks(7) {
                stream.write_all(piece).unwrap();
            }
            stream
                .write_all(&packet(MatchPhase::Ended, [1, 3]))
                .unwrap();
            stream
                .write_all(&packet(MatchPhase::Inactive, [0, 0]))
                .unwrap();
            let InterfaceMessage::StopCommand(stop) = read(&mut stream) else {
                panic!("the match is stopped");
            };
            assert!(stop.shutdown_server);
        });
        let mut client = MatchClient::connect(port, Duration::from_secs(5)).unwrap();
        client.start(configuration(WANTED).unwrap()).unwrap();
        let Followed::Match(Some(end)) = client.follow(Duration::from_secs(5)).unwrap() else {
            panic!("the end comes back");
        };
        assert_eq!((end.phase.as_str(), end.score), ("Ended", [1, 3]));
        client.stop(true).unwrap();
        server.join().unwrap();
        while client.follow(Duration::from_secs(5)).unwrap() != Followed::Closed {}
    }
}
