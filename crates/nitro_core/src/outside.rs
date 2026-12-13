//! Training against outside RLBot v5 bots. NitroLearn stands in for RLBot's server for the bot
//! programs it starts itself: one listener on 127.0.0.1 with a port the system picks (no other machine can
//! reach it, and it cannot take RLBot's own port), one connection per bot program: one per arena for a
//! hivemind bot, else one per car, as RLBot starts them. Every physics tick (or every few) the bot is
//! sent RLBot's game packet, built from the arena, and answers with its cars' controls. The messages are
//! RLBot's own flatbuffers (`rlbot_flat`, MIT), framed as RLBot frames them: a two-byte big-endian length,
//! then the packet.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use rlbot_flat::flat::{
    AirState, BallInfo, BallPrediction, BoostPad, BoostPadState, BoxShape, CollisionShape,
    ConnectionSettings, ControllableInfo, ControllableTeamInfo, ControllerState, CoreMessage,
    CorePacket, CustomBot, FieldInfo, GameMode, GamePacket, GoalInfo, InterfaceMessage,
    InterfacePacket, InterfacePacketRef, MatchConfiguration, MatchInfo, MatchPhase, Physics,
    PlayerClass, PlayerConfiguration, PlayerInfo, PredictionSlice, Rotator, ScoreInfo, SphereShape,
    TeamInfo, Vector2, Vector3,
};
use rlbot_flat::planus::{self, ReadAsRoot};
use rocketsim::{Mat3A, Vec3A};

use crate::ball_prediction::{BallPath, Tolerance};
use crate::sim::Sim;
use crate::snapshot::{Body, CarSnapshot, Controls, GameSnapshot, Team};

const BALL_DIAMETER: f32 = 182.5;
const GOAL_Y: f32 = 5120.0;
/// A big pad comes back after 10 s, a small one after 4 s; RLBot's pad `timer` counts up since the pickup.
const BIG_PAD_RESPAWN: f32 = 10.0;
const SMALL_PAD_RESPAWN: f32 = 4.0;
const TICK_SECONDS: f32 = 1.0 / 120.0;
/// RLBot's ball prediction covers the next 6 seconds, a slice per tick.
const PREDICTION_TICKS: usize = 720;
/// How long a closing connection waits for the outside bot to close its side.
const CLOSE_WAIT: Duration = Duration::from_millis(500);
/// A packet still unanswered after this many ticks of waiting is given up and a new one is sent (a bot
/// that fails on a packet never answers it).
const GIVE_UP_TICKS: u32 = 2;

/// The local listener the bot programs connect to.
pub struct Listener {
    listener: TcpListener,
}

impl Listener {
    pub fn bind() -> std::io::Result<Self> {
        Ok(Self {
            listener: TcpListener::bind(("127.0.0.1", 0))?,
        })
    }

    pub fn port(&self) -> u16 {
        self.listener.local_addr().map_or(0, |a| a.port())
    }

    /// Accepts connections until every id in `wanted` has sent its `ConnectionSettings`, or `timeout`
    /// passes. A connection with an id nobody asked for is closed.
    pub fn accept(
        &self,
        wanted: &[String],
        timeout: Duration,
    ) -> Result<HashMap<String, Pending>, String> {
        let deadline = Instant::now() + timeout;
        let mut found = HashMap::new();
        self.listener
            .set_nonblocking(true)
            .map_err(|e| e.to_string())?;
        while found.len() < wanted.len() {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    let mut wire = Wire::new(stream).map_err(|e| e.to_string())?;
                    let settings = loop {
                        match wire.read(deadline).map_err(|e| e.to_string())? {
                            Some(InterfaceMessage::ConnectionSettings(s)) => break Some(*s),
                            Some(_) => {}
                            None => break None,
                        }
                    };
                    match settings {
                        Some(s) if wanted.contains(&s.agent_id) => {
                            found.insert(s.agent_id.clone(), Pending { wire, settings: s });
                        }
                        _ => wire.close(),
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        let missing: Vec<&str> = wanted
                            .iter()
                            .filter(|id| !found.contains_key(*id))
                            .map(String::as_str)
                            .collect();
                        return Err(format!(
                            "{} of the outside bots did not connect within {} s ({})",
                            missing.len(),
                            timeout.as_secs(),
                            missing.join(", ")
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(found)
    }
}

/// A connection with its hello received, waiting for its arena to start the match.
pub struct Pending {
    wire: Wire,
    settings: ConnectionSettings,
}

impl Pending {
    pub fn agent_id(&self) -> &str {
        &self.settings.agent_id
    }
}

/// One arena's link to its bot: shared so that the arena rebuilt at every save keeps the same connection.
pub type SharedLink = Arc<Mutex<LinkState>>;

pub enum LinkState {
    Waiting(Pending),
    Playing(BotLink),
    /// The bot left or broke the protocol; its cars get no input from then on.
    Gone(String),
}

/// What a match looks like to a bot: the cars (in arena order), which of them it drives, its name.
#[derive(Clone, Debug)]
pub struct MatchSetup {
    pub teams: Vec<Team>,
    /// All the bot's cars, over all its programs.
    pub driven: Vec<usize>,
    pub bot_name: String,
    /// Boost pads as `Sim::pad_layout` gives them: x, y, z and 1 for a big pad.
    pub pads: Vec<[f32; 4]>,
}

pub struct BotLink {
    wire: Wire,
    wants_ball_prediction: bool,
    /// The cars this program drives: all the bot's cars for a hivemind bot, else one.
    driven: Vec<usize>,
    controls: Vec<Controls>,
    /// Per car: answers still expected to the packet in flight (2 when the one before it was given up and
    /// its answer may still come first). A new packet goes only once each car has answered (or the packet
    /// was given up), so every answer belongs to a known packet, also with bots that skip all but the
    /// newest of the packets waiting for them, as RLBot's Python bots do.
    owed: Vec<u8>,
    /// Per car: answered the packet in flight at least once.
    answered: Vec<bool>,
    /// Per car: the answer to a given-up packet may still come.
    stale: Vec<bool>,
    /// Ticks the packet in flight has gone unanswered.
    waited: u32,
    answer_timeout: Duration,
    /// Ticks on which the bot had not answered in time (its previous controls were kept).
    pub late_ticks: u64,
    pub ticks: u64,
    pub packets: u64,
}

impl BotLink {
    /// Sends the field, the match and the program's cars (`cars`, of the bot's `setup.driven`), then
    /// waits for the bot's `InitComplete`.
    pub fn start(
        pending: Pending,
        setup: &MatchSetup,
        cars: &[usize],
        answer_timeout: Duration,
        start_timeout: Duration,
    ) -> Result<Self, String> {
        let mut wire = pending.wire;
        let deadline = Instant::now() + start_timeout;
        let team = setup.teams[cars[0]];
        for message in [
            CoreMessage::FieldInfo(Box::new(field_info(&setup.pads))),
            CoreMessage::MatchConfiguration(Box::new(match_configuration(setup))),
            CoreMessage::ControllableTeamInfo(Box::new(ControllableTeamInfo {
                team: team.index() as u32,
                controllables: cars
                    .iter()
                    .map(|&car| ControllableInfo {
                        index: car as u32,
                        identifier: player_id(car),
                    })
                    .collect(),
            })),
        ] {
            wire.send(message).map_err(|e| e.to_string())?;
        }
        loop {
            match wire.read(deadline).map_err(|e| e.to_string())? {
                Some(InterfaceMessage::InitComplete(_)) => break,
                Some(_) => {}
                None => {
                    return Err(format!(
                        "the outside bot did not finish starting within {} s",
                        start_timeout.as_secs()
                    ));
                }
            }
        }
        Ok(Self {
            wire,
            wants_ball_prediction: pending.settings.wants_ball_predictions,
            driven: cars.to_vec(),
            controls: vec![Controls::default(); cars.len()],
            owed: vec![0; cars.len()],
            answered: vec![false; cars.len()],
            stale: vec![false; cars.len()],
            waited: 0,
            answer_timeout,
            late_ticks: 0,
            ticks: 0,
            packets: 0,
        })
    }

    pub fn wants_ball_prediction(&self) -> bool {
        self.wants_ball_prediction
    }

    /// Whether a car still owes an answer to the last packet.
    pub fn owes(&self) -> bool {
        self.owed.iter().any(|&n| n > 0)
    }

    /// Sends one packet (already framed: the game packet, then the ball prediction if the bot wants one).
    /// Answers that came in since the last wait were for earlier packets: they are taken first, so they
    /// cannot pass for answers to this one.
    pub fn send(&mut self, frames: &[u8]) -> Result<(), String> {
        self.wire.poll().map_err(|e| e.to_string())?;
        while let Some(message) = self.wire.parse().map_err(|e| e.to_string())? {
            self.take(message)?;
        }
        self.wire.send_frames(frames).map_err(|e| e.to_string())?;
        for k in 0..self.driven.len() {
            self.owed[k] = 1 + u8::from(self.stale[k]);
            self.answered[k] = false;
            self.stale[k] = false;
        }
        self.waited = 0;
        self.packets += 1;
        Ok(())
    }

    /// Reads answers until no car owes one, or `deadline` passes.
    pub fn wait(&mut self, deadline: Instant) -> Result<(), String> {
        while self.owes() {
            match self.wire.read(deadline).map_err(|e| e.to_string())? {
                Some(message) => self.take(message)?,
                None => break,
            }
        }
        Ok(())
    }

    /// Ends a tick: a car that has not answered the packet in flight kept its last controls (a late tick);
    /// a packet unanswered for `GIVE_UP_TICKS` ticks is given up. A car that answered but might still
    /// send a given-up packet's answer is taken as up to date (that answer never came in time).
    pub fn end_tick(&mut self) {
        self.ticks += 1;
        let late = (0..self.driven.len()).any(|k| self.owed[k] > 0 && !self.answered[k]);
        for k in 0..self.driven.len() {
            if self.answered[k] {
                self.owed[k] = 0;
            }
        }
        if late {
            self.late_ticks += 1;
            self.waited += 1;
            if self.waited >= GIVE_UP_TICKS {
                for k in 0..self.driven.len() {
                    self.stale[k] = self.owed[k] > 0;
                    self.owed[k] = 0;
                }
            }
        }
    }

    /// One tick on its own (one program in the arena): waits for answers still owed, sends the packet
    /// when none are, waits for its answers, up to the answer timeout each; a car without one keeps its
    /// last controls, as in the real game.
    pub fn exchange(
        &mut self,
        packet: GamePacket,
        prediction: Option<BallPrediction>,
    ) -> Result<(), String> {
        self.wait(Instant::now() + self.answer_timeout)?;
        if !self.owes() {
            let mut builder = planus::Builder::new();
            let mut frames = encode(&mut builder, CoreMessage::GamePacket(Box::new(packet)))
                .map_err(|e| e.to_string())?;
            if let Some(prediction) = prediction {
                frames.extend(
                    encode(
                        &mut builder,
                        CoreMessage::BallPrediction(Box::new(prediction)),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            self.send(&frames)?;
            self.wait(Instant::now() + self.answer_timeout)?;
        }
        self.end_tick();
        Ok(())
    }

    fn take(&mut self, message: InterfaceMessage) -> Result<(), String> {
        match message {
            InterfaceMessage::PlayerInput(input) => {
                if let Some(k) = self
                    .driven
                    .iter()
                    .position(|&car| car as u32 == input.player_index)
                {
                    self.controls[k] = controls_of(&input.controller_state);
                    if self.owed[k] > 0 {
                        self.owed[k] -= 1;
                        self.answered[k] = true;
                    } else {
                        self.stale[k] = false; // the given-up packet's answer, or one too many
                    }
                }
                Ok(())
            }
            InterfaceMessage::DisconnectSignal(_) => Err("the outside bot disconnected".to_owned()),
            _ => Ok(()),
        }
    }

    /// The cars this program drives, and the controls it last sent for each, in that order.
    pub fn driven(&self) -> &[usize] {
        &self.driven
    }

    pub fn controls(&self) -> &[Controls] {
        &self.controls
    }

    pub fn close(&mut self) {
        let _ = self
            .wire
            .send(CoreMessage::DisconnectSignal(Box::default()));
        self.wire.close();
    }
}

/// One arena's side of its outside bot, owned by the arena (`Env`): before every physics tick the bot is
/// shown the arena and its answers drive the cars it was given (all the Orange cars).
pub struct Driver {
    /// Each program's link and the cars it drives.
    links: Vec<(SharedLink, Vec<usize>)>,
    setup: MatchSetup,
    answer_timeout: Duration,
    start_timeout: Duration,
    /// A packet every this many ticks (1: every tick, as RLBot does).
    ticks_per_packet: u64,
    scratch: GameSnapshot,
    /// Made when a program asks for the ball prediction.
    predictor: Option<Predictor>,
    builder: planus::Builder,
}

impl Driver {
    /// `links`: one program for all the Orange cars (a hivemind bot), or one per Orange car, in order.
    pub fn new(
        links: Vec<SharedLink>,
        teams: Vec<Team>,
        pads: Vec<[f32; 4]>,
        bot_name: String,
        answer_timeout: Duration,
        start_timeout: Duration,
        ticks_per_packet: u32,
    ) -> Result<Self, String> {
        let driven: Vec<usize> = (0..teams.len())
            .filter(|&car| teams[car] == Team::Orange)
            .collect();
        if driven.is_empty() {
            return Err(
                "an outside bot needs Orange cars to drive (env.opponents = true)".to_owned(),
            );
        }
        let links = match links.len() {
            n if n == driven.len() => links
                .into_iter()
                .zip(driven.iter().map(|&car| vec![car]))
                .collect(),
            1 => vec![(links[0].clone(), driven.clone())],
            n => {
                return Err(format!(
                    "{n} outside bot programs for {} Orange cars: one for all of them (hivemind) or one each",
                    driven.len()
                ));
            }
        };
        Ok(Self {
            links,
            setup: MatchSetup {
                teams,
                driven,
                bot_name,
                pads,
            },
            answer_timeout,
            start_timeout,
            ticks_per_packet: u64::from(ticks_per_packet.max(1)),
            scratch: GameSnapshot::default(),
            predictor: None,
            builder: planus::Builder::with_capacity(64 * 1024),
        })
    }

    pub fn drives(&self, car: usize) -> bool {
        self.setup.driven.contains(&car)
    }

    /// Why a program left or broke the protocol, when one did (its cars get no input from then on).
    pub fn gone(&self) -> Option<String> {
        self.links.iter().find_map(|(link, _)| {
            match &*link
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                LinkState::Gone(reason) => Some(reason.clone()),
                _ => None,
            }
        })
    }

    /// Ticks no program answered in time, over all programs.
    pub fn late_ticks(&self) -> u64 {
        self.links
            .iter()
            .map(|(link, _)| {
                match &*link
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    LinkState::Playing(bot) => bot.late_ticks,
                    _ => 0,
                }
            })
            .sum()
    }

    /// Shows the bot the arena as it is now and sets its cars' controls for the next tick (`last` gets
    /// them too, so the packets and observations show what was applied). All programs get the packet
    /// before any answer is waited for, so they think at the same time.
    pub fn before_tick(&mut self, sim: &mut Sim, last: &mut [Controls]) {
        let Self {
            links,
            setup,
            answer_timeout,
            start_timeout,
            ticks_per_packet,
            scratch,
            predictor,
            builder,
        } = self;
        let mut states: Vec<MutexGuard<'_, LinkState>> = links
            .iter()
            .map(|(link, _)| {
                link.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            })
            .collect();
        for (state, (_, cars)) in states.iter_mut().zip(links.iter()) {
            if matches!(**state, LinkState::Waiting(_)) {
                let LinkState::Waiting(pending) =
                    std::mem::replace(&mut **state, LinkState::Gone(String::new()))
                else {
                    unreachable!()
                };
                **state =
                    match BotLink::start(pending, setup, cars, *answer_timeout, *start_timeout) {
                        Ok(link) => LinkState::Playing(link),
                        Err(e) => LinkState::Gone(e),
                    };
            }
        }
        // Counted by the connections, so the games rebuilt at a save carry on from the same tick number.
        let tick = states.iter().find_map(|state| match &**state {
            LinkState::Playing(link) => Some(link.ticks),
            _ => None,
        });
        if let Some(tick) = tick {
            // Answers still owed to an earlier packet first: until they come, that program gets no new one.
            let deadline = Instant::now() + *answer_timeout;
            for state in &mut states {
                let result = match &mut **state {
                    LinkState::Playing(link) if link.owes() => link.wait(deadline),
                    _ => Ok(()),
                };
                if let Err(e) = result {
                    **state = LinkState::Gone(e);
                }
            }
            let ready: Vec<bool> = states
                .iter()
                .map(|state| matches!(&**state, LinkState::Playing(link) if !link.owes()))
                .collect();
            if tick % *ticks_per_packet == 0 && ready.contains(&true) {
                let wants = states.iter().zip(&ready).any(|(state, &ready)| {
                    ready && matches!(&**state, LinkState::Playing(link) if link.wants_ball_prediction())
                });
                sim.read(scratch);
                let frame = tick as u32;
                let packet = game_packet(setup, scratch, last, frame);
                let frames =
                    encode(builder, CoreMessage::GamePacket(Box::new(packet))).and_then(|packet| {
                        let with_prediction = if wants {
                            let path = predictor
                                .get_or_insert_with(Predictor::new)
                                .path(scratch.ball, tick);
                            let prediction = ball_prediction(path, frame);
                            let mut both = packet.clone();
                            both.extend(encode(
                                builder,
                                CoreMessage::BallPrediction(Box::new(prediction)),
                            )?);
                            both
                        } else {
                            Vec::new()
                        };
                        Ok((packet, with_prediction))
                    });
                for (state, &ready) in states.iter_mut().zip(&ready) {
                    let result = match (&mut **state, &frames) {
                        (LinkState::Playing(link), Ok((packet, both))) if ready => {
                            link.send(if link.wants_ball_prediction() {
                                both
                            } else {
                                packet
                            })
                        }
                        (_, Err(e)) if ready => Err(e.to_string()),
                        _ => Ok(()),
                    };
                    if let Err(e) = result {
                        **state = LinkState::Gone(e);
                    }
                }
                let deadline = Instant::now() + *answer_timeout;
                for (state, &ready) in states.iter_mut().zip(&ready) {
                    let result = match &mut **state {
                        LinkState::Playing(link) if ready => link.wait(deadline),
                        _ => Ok(()),
                    };
                    if let Err(e) = result {
                        **state = LinkState::Gone(e);
                    }
                }
            }
        }
        for (state, (_, cars)) in states.iter_mut().zip(links.iter()) {
            match &mut **state {
                LinkState::Playing(link) => {
                    link.end_tick();
                    for (&car, &controls) in link.driven().iter().zip(link.controls()) {
                        sim.set_controls(car, controls);
                        last[car] = controls;
                    }
                }
                _ => {
                    for &car in cars {
                        sim.set_controls(car, Controls::default());
                        last[car] = Controls::default();
                    }
                }
            }
        }
    }
}

/// The ball's path over the next 6 s for RLBot's ball prediction, from a ball-only arena. While the ball
/// is where the last path put it, that path carries on (its first slices dropped, as many simulated at
/// its end), so a flying or rolling ball costs a tick of simulation, not 720; a touch or a reset
/// predicts it afresh.
struct Predictor {
    path: BallPath,
    /// The tick the path was predicted at: `path[k]` is the ball at tick `from + k + 1`.
    from: u64,
}

impl Predictor {
    fn new() -> Self {
        Self {
            path: BallPath::new(1, PREDICTION_TICKS, Tolerance::EXACT),
            from: 0,
        }
    }

    fn path(&mut self, ball: Body, tick: u64) -> &[Body] {
        let ahead = tick.saturating_sub(self.from) as usize;
        self.from = tick;
        self.path.update(ball, ahead)
    }
}

/// RLBot's framing of one message: a two-byte big-endian length, then the packet.
fn encode(builder: &mut planus::Builder, message: CoreMessage) -> std::io::Result<Vec<u8>> {
    builder.clear();
    let packet: CorePacket = message.into();
    let bytes = builder.finish(packet, None);
    let len = u16::try_from(bytes.len())
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidData, "packet too large"))?;
    let mut frame = Vec::with_capacity(bytes.len() + 2);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(bytes);
    Ok(frame)
}

/// RLBot's framing over one TCP connection.
struct Wire {
    stream: TcpStream,
    inbox: Vec<u8>,
    builder: planus::Builder,
}

impl Wire {
    fn new(stream: TcpStream) -> std::io::Result<Self> {
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            inbox: Vec::with_capacity(4096),
            builder: planus::Builder::with_capacity(4096),
        })
    }

    fn send(&mut self, message: CoreMessage) -> std::io::Result<()> {
        let frame = encode(&mut self.builder, message)?;
        self.stream.write_all(&frame)
    }

    fn send_frames(&mut self, frames: &[u8]) -> std::io::Result<()> {
        self.stream.write_all(frames)
    }

    /// Reads whatever has arrived, without waiting.
    fn poll(&mut self) -> std::io::Result<()> {
        self.stream.set_nonblocking(true)?;
        let mut chunk = [0u8; 8192];
        let result = loop {
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    break Err(std::io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "the outside bot closed the connection",
                    ));
                }
                Ok(n) => self.inbox.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => break Ok(()),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        self.stream.set_nonblocking(false)?;
        result
    }

    /// A whole message already in the inbox, if there is one.
    fn parse(&mut self) -> std::io::Result<Option<InterfaceMessage>> {
        if self.inbox.len() < 2 {
            return Ok(None);
        }
        let len = usize::from(u16::from_be_bytes([self.inbox[0], self.inbox[1]]));
        if self.inbox.len() < 2 + len {
            return Ok(None);
        }
        let packet = InterfacePacketRef::read_as_root(&self.inbox[2..2 + len])
            .and_then(InterfacePacket::try_from)
            .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
        self.inbox.drain(..2 + len);
        Ok(Some(packet.message))
    }

    /// The next message, or `None` once `deadline` passes without a whole one.
    fn read(&mut self, deadline: Instant) -> std::io::Result<Option<InterfaceMessage>> {
        loop {
            if let Some(message) = self.parse()? {
                return Ok(Some(message));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            self.stream.set_read_timeout(Some(deadline - now))?;
            let mut chunk = [0u8; 8192];
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "the outside bot closed the connection",
                    ));
                }
                Ok(n) => self.inbox.extend_from_slice(&chunk[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// A gentle close: our side stops writing, so what was sent (the disconnect signal) arrives before
    /// the end of the stream, and the bot's last messages are read and dropped until it closes its side
    /// (at most `CLOSE_WAIT`). Closing with unread data in the inbox lets Windows reset the connection,
    /// which can discard the disconnect signal and make RLBot's client panic as it shuts down.
    fn close(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Write);
        let deadline = Instant::now() + CLOSE_WAIT;
        let mut chunk = [0u8; 8192];
        while let Some(left) = deadline.checked_duration_since(Instant::now()) {
            if self
                .stream
                .set_read_timeout(Some(left.max(Duration::from_millis(1))))
                .is_err()
            {
                break;
            }
            match self.stream.read(&mut chunk) {
                Ok(n) if n > 0 => {}
                _ => break,
            }
        }
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

// --- RLBot's messages from Nitro's state ----------------------------------------------------------

fn vector(v: Vec3A) -> Vector3 {
    Vector3 {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

/// RLBot's rotator of a rotation matrix whose columns are forward, right and up (the inverse of
/// `nitro_bot::angles::rotation_matrix`).
pub fn rotator(rot: &Mat3A) -> Rotator {
    let (forward, right, up) = (rot.x_axis, rot.y_axis, rot.z_axis);
    Rotator {
        pitch: forward.z.clamp(-1.0, 1.0).asin(),
        yaw: forward.y.atan2(forward.x),
        roll: (-right.z).atan2(up.z),
    }
}

fn physics(body: &Body) -> Physics {
    Physics {
        location: vector(body.pos),
        rotation: rotator(&body.rot),
        velocity: vector(body.vel),
        angular_velocity: vector(body.ang_vel),
    }
}

fn player_id(car: usize) -> i32 {
    1000 + car as i32
}

pub(crate) fn controls_of(state: &ControllerState) -> Controls {
    let clamp = |v: f32| {
        if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };
    Controls {
        throttle: clamp(state.throttle),
        steer: clamp(state.steer),
        pitch: clamp(state.pitch),
        yaw: clamp(state.yaw),
        roll: clamp(state.roll),
        jump: state.jump,
        boost: state.boost,
        handbrake: state.handbrake,
    }
}

fn controller_state(c: &Controls) -> ControllerState {
    ControllerState {
        throttle: c.throttle,
        steer: c.steer,
        pitch: c.pitch,
        yaw: c.yaw,
        roll: c.roll,
        jump: c.jump,
        boost: c.boost,
        handbrake: c.handbrake,
        use_item: false,
    }
}

pub fn field_info(pads: &[[f32; 4]]) -> FieldInfo {
    let goal = |team: i32, y: f32| GoalInfo {
        team_num: team,
        location: Vector3 {
            x: 0.0,
            y,
            z: 321.3875,
        },
        direction: Vector3 {
            x: 0.0,
            y: -y.signum(),
            z: 0.0,
        },
        width: 892.755,
        height: 642.775,
    };
    FieldInfo {
        boost_pads: pads
            .iter()
            .map(|p| BoostPad {
                location: Vector3 {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                },
                is_full_boost: p[3] > 0.5,
            })
            .collect(),
        goals: vec![goal(0, -GOAL_Y), goal(1, GOAL_Y)],
        tiles: Vec::new(),
    }
}

fn name(setup: &MatchSetup, car: usize) -> String {
    if setup.driven.contains(&car) {
        setup.bot_name.clone()
    } else {
        format!("Nitro {car}")
    }
}

pub fn match_configuration(setup: &MatchSetup) -> MatchConfiguration {
    MatchConfiguration {
        player_configurations: setup
            .teams
            .iter()
            .enumerate()
            .map(|(car, team)| PlayerConfiguration {
                variety: PlayerClass::CustomBot(Box::new(CustomBot {
                    name: name(setup, car),
                    ..Default::default()
                })),
                team: team.index() as u32,
                player_id: player_id(car),
            })
            .collect(),
        game_mode: GameMode::Soccar,
        ..Default::default()
    }
}

fn air_state(car: &CarSnapshot) -> AirState {
    if car.on_ground {
        AirState::OnGround
    } else if car.has_flipped {
        AirState::Dodging
    } else if car.has_double_jumped {
        AirState::DoubleJumping
    } else if car.has_jumped {
        AirState::Jumping
    } else {
        AirState::InAir
    }
}

fn player_info(setup: &MatchSetup, car: usize, snap: &CarSnapshot, last: &Controls) -> PlayerInfo {
    // Every training car is an Octane.
    let body = rocketsim::CarBodyConfig::OCTANE;
    PlayerInfo {
        physics: physics(&snap.body),
        score_info: ScoreInfo::default(),
        // RocketSim's Octane hitbox, as RLBot reports it (120.507 x 86.6994 x 38.6591).
        hitbox: Box::new(BoxShape {
            length: body.hitbox_size.x,
            width: body.hitbox_size.y,
            height: body.hitbox_size.z,
        }),
        hitbox_offset: Vector3 {
            x: body.hitbox_pos_offset.x,
            y: body.hitbox_pos_offset.y,
            z: body.hitbox_pos_offset.z,
        },
        latest_touch: None,
        air_state: air_state(snap),
        // RLBot: the dodge window's time left while a first jump has it running, else -1.
        dodge_timeout: if snap.can_flip && !snap.on_ground && snap.has_jumped {
            snap.flip_time_left
        } else {
            -1.0
        },
        demolished_timeout: if snap.is_demoed {
            snap.demo_timer
        } else {
            -1.0
        },
        is_supersonic: snap.is_supersonic,
        is_bot: true,
        name: name(setup, car),
        team: snap.team.index() as u32,
        boost: snap.boost,
        player_id: player_id(car),
        accolades: Vec::new(),
        last_input: controller_state(last),
        has_jumped: snap.has_jumped,
        has_double_jumped: snap.has_double_jumped,
        has_dodged: snap.has_flipped,
        dodge_elapsed: 0.0,
        dodge_dir: Vector2::default(),
        rumble_item: None,
        time_until_next_item: 0.0,
        max_time_until_next_item: 0.0,
    }
}

/// The game packet of `frame` (ticks since the link started), built from the arena's state.
pub fn game_packet(
    setup: &MatchSetup,
    snap: &GameSnapshot,
    last: &[Controls],
    frame: u32,
) -> GamePacket {
    let ball = &snap.ball;
    let kickoff = ball.pos.x.abs() < 1.0
        && ball.pos.y.abs() < 1.0
        && ball.vel.length() < 1.0
        && ball.pos.z < 100.0;
    GamePacket {
        players: snap
            .cars
            .iter()
            .enumerate()
            .map(|(car, c)| player_info(setup, car, c, &last[car]))
            .collect(),
        boost_pads: snap
            .pads
            .iter()
            .zip(&setup.pads)
            .map(|(pad, layout)| {
                let respawn = if layout[3] > 0.5 {
                    BIG_PAD_RESPAWN
                } else {
                    SMALL_PAD_RESPAWN
                };
                BoostPadState {
                    is_active: pad.active,
                    timer: if pad.active {
                        0.0
                    } else {
                        (respawn - pad.cooldown).max(0.0)
                    },
                }
            })
            .collect(),
        balls: vec![BallInfo {
            physics: physics(ball),
            shape: CollisionShape::SphereShape(Box::new(SphereShape {
                diameter: BALL_DIAMETER,
            })),
            charge_level: 0,
            target_speed: 0.0,
        }],
        match_info: Box::new(MatchInfo {
            seconds_elapsed: frame as f32 * TICK_SECONDS,
            game_time_remaining: 300.0,
            is_overtime: false,
            is_unlimited_time: true,
            match_phase: if kickoff {
                MatchPhase::Kickoff
            } else {
                MatchPhase::Active
            },
            world_gravity_z: -650.0,
            game_speed: 1.0,
            last_spectated: 0,
            frame_num: frame,
        }),
        teams: vec![
            TeamInfo {
                team_index: 0,
                score: 0,
            },
            TeamInfo {
                team_index: 1,
                score: 0,
            },
        ],
        tiles: Vec::new(),
    }
}

/// RLBot's ball prediction from the ball's predicted path at `frame` (a body per tick, from the next): its
/// first slice a tick after the packet's time, as a real RLBot v5 match shows it.
pub fn ball_prediction(path: &[Body], frame: u32) -> BallPrediction {
    BallPrediction {
        slices: path
            .iter()
            .enumerate()
            .map(|(k, body)| PredictionSlice {
                game_seconds: (frame as usize + k + 1) as f32 * TICK_SECONDS,
                physics: physics(body),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{NUM_BOOST_PADS, PadSnapshot, StepEvents};
    use rlbot::RLBotConnection;
    use rlbot::flat::{ConnectionSettings as Hello, InitComplete, PlayerInput};
    use rlbot_flat::flat::InterfacePacket;

    fn setup() -> MatchSetup {
        MatchSetup {
            teams: vec![Team::Blue, Team::Orange],
            driven: vec![1],
            bot_name: "Outside".to_owned(),
            pads: (0..NUM_BOOST_PADS)
                .map(|i| {
                    [
                        i as f32 * 10.0,
                        i as f32 * 100.0 - 1700.0,
                        70.0,
                        (i % 5 == 0) as u8 as f32,
                    ]
                })
                .collect(),
        }
    }

    fn snapshot() -> GameSnapshot {
        let mut snap = GameSnapshot::default();
        snap.ball.pos = Vec3A::new(100.0, -200.0, 300.0);
        for (team, x) in [(Team::Blue, -2048.0), (Team::Orange, 2048.0)] {
            let mut car = CarSnapshot {
                team,
                boost: 42.0,
                on_ground: false,
                has_jumped: true,
                can_flip: true,
                flip_time_left: 0.7,
                ..Default::default()
            };
            car.body.pos = Vec3A::new(x, 0.0, 300.0);
            car.body.rot = Mat3A::from_rotation_z(0.6)
                * Mat3A::from_rotation_y(-0.3)
                * Mat3A::from_rotation_x(0.2);
            snap.cars.push(car);
        }
        snap.pads[3] = PadSnapshot {
            active: false,
            cooldown: 1.5,
        };
        snap
    }

    #[test]
    fn a_car_reports_the_octanes_hitbox() {
        let p = player_info(&setup(), 0, &CarSnapshot::default(), &Controls::default());
        // RocketSim's sizes, as RLBot reports them.
        assert_eq!(
            [p.hitbox.length, p.hitbox.width, p.hitbox.height],
            [120.507, 86.6994, 38.6591]
        );
        assert_eq!(
            [p.hitbox_offset.x, p.hitbox_offset.y, p.hitbox_offset.z],
            [13.8757, 0.0, 20.755]
        );
    }

    #[test]
    fn the_rotator_turns_back_into_the_same_matrix() {
        for (p, y, r) in [
            (0.3f32, -2.0f32, 0.9f32),
            (-1.2, 3.0, -2.5),
            (0.0, 0.0, 0.0),
        ] {
            let rot =
                Mat3A::from_rotation_z(y) * Mat3A::from_rotation_y(-p) * Mat3A::from_rotation_x(-r);
            let back = rotator(&rot);
            for (a, b) in [(back.pitch, p), (back.yaw, y), (back.roll, r)] {
                let d = (a - b).rem_euclid(std::f32::consts::TAU);
                assert!(d.min(std::f32::consts::TAU - d) < 1e-4, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn the_packet_carries_the_state_a_bot_reads() {
        let setup = setup();
        let snap = snapshot();
        let last = [
            Controls::default(),
            Controls {
                throttle: 1.0,
                ..Default::default()
            },
        ];
        let packet = game_packet(&setup, &snap, &last, 240);
        assert_eq!(packet.players.len(), 2);
        let orange = &packet.players[1];
        assert_eq!(
            (orange.team, orange.name.as_str(), orange.boost),
            (1, "Outside", 42.0)
        );
        assert_eq!(orange.air_state, AirState::Jumping);
        assert!((orange.dodge_timeout - 0.7).abs() < 1e-6 && orange.demolished_timeout == -1.0);
        assert_eq!(orange.last_input.throttle, 1.0);
        assert_eq!(packet.balls[0].physics.location.y, -200.0);
        assert_eq!(packet.boost_pads.len(), NUM_BOOST_PADS);
        assert!(!packet.boost_pads[3].is_active && (packet.boost_pads[3].timer - 2.5).abs() < 1e-6);
        assert_eq!(
            (packet.match_info.frame_num, packet.match_info.match_phase),
            (240, MatchPhase::Active)
        );
        assert!((packet.match_info.seconds_elapsed - 2.0).abs() < 1e-6);
        let field = field_info(&setup.pads);
        assert_eq!(field.boost_pads.len(), NUM_BOOST_PADS);
        assert!(field.boost_pads[0].is_full_boost && !field.boost_pads[1].is_full_boost);
        assert_eq!(field.goals[0].direction.y, 1.0);
    }

    /// A bot as the official `rlbot` crate connects, against the listener: hello, the match, and one
    /// input per tick for the car it was given. Returns the frames it saw, ending in `u32::MAX` if the
    /// connection ended without the disconnect signal (RLBot's own client panics then).
    fn fake_bot(port: u16, agent_id: &str, answer: bool) -> std::thread::JoinHandle<Vec<u32>> {
        let agent_id = agent_id.to_owned();
        std::thread::spawn(move || {
            let mut connection = RLBotConnection::new(&format!("127.0.0.1:{port}")).unwrap();
            connection
                .send_packet(Hello {
                    agent_id,
                    wants_ball_predictions: true,
                    wants_comms: false,
                    close_between_matches: true,
                })
                .unwrap();
            let info = connection.get_starting_info().unwrap();
            let index = info.controllable_team_info.controllables[0].index;
            assert_eq!(info.controllable_team_info.team, 1);
            assert_eq!(info.field_info.boost_pads.len(), NUM_BOOST_PADS);
            connection.send_packet(InitComplete {}).unwrap();
            let mut frames = Vec::new();
            loop {
                match connection.recv_packet() {
                    Ok(rlbot::flat::CoreMessage::GamePacket(packet)) => {
                        frames.push(packet.match_info.frame_num);
                        if answer {
                            let state = ControllerState {
                                steer: -1.0,
                                jump: packet.match_info.frame_num % 2 == 0,
                                ..Default::default()
                            };
                            connection
                                .send_packet(PlayerInput {
                                    player_index: index,
                                    controller_state: state,
                                })
                                .unwrap();
                        }
                    }
                    Ok(rlbot::flat::CoreMessage::BallPrediction(p)) => {
                        assert_eq!(p.slices.len(), 2)
                    }
                    Ok(rlbot::flat::CoreMessage::DisconnectSignal(_)) => return frames,
                    Err(_) => {
                        frames.push(u32::MAX);
                        return frames;
                    }
                    Ok(_) => {}
                }
            }
        })
    }

    #[test]
    fn a_bot_connects_starts_and_answers_every_tick() {
        let listener = Listener::bind().unwrap();
        let bot = fake_bot(listener.port(), "nitro-outside-0", true);
        let mut pending = listener
            .accept(&["nitro-outside-0".to_owned()], Duration::from_secs(10))
            .unwrap();
        let pending = pending.remove("nitro-outside-0").unwrap();
        let mut link = BotLink::start(
            pending,
            &setup(),
            &[1],
            Duration::from_secs(2),
            Duration::from_secs(10),
        )
        .unwrap();
        assert!(link.wants_ball_prediction());
        let snap = snapshot();
        let path = [Body::RESTING; 2];
        for frame in 0..5 {
            let packet = game_packet(&setup(), &snap, &[Controls::default(); 2], frame);
            link.exchange(packet, Some(ball_prediction(&path, frame)))
                .unwrap();
            assert_eq!(link.controls()[0].steer, -1.0);
            assert_eq!(link.controls()[0].jump, frame % 2 == 0);
        }
        assert_eq!((link.ticks, link.late_ticks), (5, 0));
        link.close();
        assert_eq!(bot.join().unwrap(), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn after_one_late_answer_the_newest_answer_counts_again() {
        let listener = Listener::bind().unwrap();
        let port = listener.port();
        let bot = std::thread::spawn(move || {
            let mut connection = RLBotConnection::new(&format!("127.0.0.1:{port}")).unwrap();
            connection
                .send_packet(Hello {
                    agent_id: "slow".to_owned(),
                    wants_ball_predictions: false,
                    wants_comms: false,
                    close_between_matches: true,
                })
                .unwrap();
            let info = connection.get_starting_info().unwrap();
            let index = info.controllable_team_info.controllables[0].index;
            connection.send_packet(InitComplete {}).unwrap();
            loop {
                match connection.recv_packet() {
                    Ok(rlbot::flat::CoreMessage::GamePacket(packet)) => {
                        let frame = packet.match_info.frame_num;
                        if frame == 1 {
                            std::thread::sleep(Duration::from_millis(80)); // too slow for this tick
                        }
                        // The throttle says which tick it answers.
                        let state = ControllerState {
                            throttle: frame as f32 / 10.0,
                            ..Default::default()
                        };
                        connection
                            .send_packet(PlayerInput {
                                player_index: index,
                                controller_state: state,
                            })
                            .unwrap();
                    }
                    Ok(rlbot::flat::CoreMessage::DisconnectSignal(_)) | Err(_) => return,
                    Ok(_) => {}
                }
            }
        });
        let mut pending = listener
            .accept(&["slow".to_owned()], Duration::from_secs(10))
            .unwrap();
        let pending = pending.remove("slow").unwrap();
        let mut link = BotLink::start(
            pending,
            &setup(),
            &[1],
            Duration::from_millis(30),
            Duration::from_secs(10),
        )
        .unwrap();
        let mut seen = Vec::new();
        for frame in 0..5 {
            let packet = game_packet(&setup(), &snapshot(), &[Controls::default(); 2], frame);
            link.exchange(packet, None).unwrap();
            seen.push((link.controls()[0].throttle * 10.0).round() as u32);
            std::thread::sleep(Duration::from_millis(if frame == 1 { 100 } else { 0 }));
        }
        assert_eq!(link.late_ticks, 1);
        assert_eq!(seen[0], 0);
        assert_eq!(
            seen[1], 0,
            "tick 1's answer came too late: the last controls stay"
        );
        assert_eq!(
            &seen[2..],
            &[2, 3, 4],
            "and from the next tick on the answers are current again"
        );
        link.close();
        bot.join().unwrap();
    }

    #[test]
    fn a_silent_bot_keeps_its_last_controls() {
        let listener = Listener::bind().unwrap();
        let quiet = fake_bot(listener.port(), "nitro-outside-1", false);
        let mut pending = listener
            .accept(&["nitro-outside-1".to_owned()], Duration::from_secs(10))
            .unwrap();
        let pending = pending.remove("nitro-outside-1").unwrap();
        let mut link = BotLink::start(
            pending,
            &setup(),
            &[1],
            Duration::from_millis(20),
            Duration::from_secs(10),
        )
        .unwrap();
        let packet = game_packet(&setup(), &snapshot(), &[Controls::default(); 2], 0);
        link.exchange(packet, None).unwrap();
        assert_eq!(
            (link.late_ticks, link.controls()[0]),
            (1, Controls::default())
        );
        link.close();
        assert_eq!(quiet.join().unwrap(), vec![0]);
    }

    /// RLBot's client side by hand, so a test bot can see what is waiting for it.
    struct RawBot {
        stream: TcpStream,
        builder: planus::Builder,
    }

    impl RawBot {
        fn connect(port: u16, agent_id: &str) -> Self {
            let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream.set_nodelay(true).unwrap();
            let mut bot = Self {
                stream,
                builder: planus::Builder::new(),
            };
            bot.send(InterfaceMessage::ConnectionSettings(Box::new(Hello {
                agent_id: agent_id.to_owned(),
                wants_ball_predictions: false,
                wants_comms: false,
                close_between_matches: true,
            })));
            bot
        }

        fn send(&mut self, message: InterfaceMessage) {
            self.builder.clear();
            let packet: InterfacePacket = message.into();
            let bytes = self.builder.finish(packet, None);
            let mut frame = (bytes.len() as u16).to_be_bytes().to_vec();
            frame.extend_from_slice(bytes);
            self.stream.write_all(&frame).unwrap();
        }

        fn recv(&mut self) -> Option<CoreMessage> {
            let mut len = [0u8; 2];
            self.stream.read_exact(&mut len).ok()?;
            let mut body = vec![0u8; usize::from(u16::from_be_bytes(len))];
            self.stream.read_exact(&mut body).ok()?;
            let packet = rlbot_flat::flat::CorePacketRef::read_as_root(&body).unwrap();
            Some(CorePacket::try_from(packet).unwrap().message)
        }

        fn waiting(&self) -> bool {
            self.stream.set_nonblocking(true).unwrap();
            let mut byte = [0u8; 1];
            let more = matches!(self.stream.peek(&mut byte), Ok(n) if n > 0);
            self.stream.set_nonblocking(false).unwrap();
            more
        }

        /// Waits for its cars, says it has started, then plays as RLBot's Python bots do: reads every
        /// message waiting, then answers only the newest packet among them, once, after `think(frame)`.
        /// The throttle says which frame it answers (frame / 100).
        fn play(mut self, think: impl Fn(u32) -> Duration) {
            let index = loop {
                if let Some(CoreMessage::ControllableTeamInfo(info)) = self.recv() {
                    break info.controllables[0].index;
                }
            };
            self.send(InterfaceMessage::InitComplete(Box::default()));
            loop {
                let mut newest = None;
                loop {
                    match self.recv() {
                        Some(CoreMessage::GamePacket(packet)) => {
                            newest = Some(packet.match_info.frame_num)
                        }
                        Some(CoreMessage::DisconnectSignal(_)) | None => return,
                        Some(_) => {}
                    }
                    if !self.waiting() {
                        break;
                    }
                }
                if let Some(frame) = newest {
                    std::thread::sleep(think(frame));
                    let state = ControllerState {
                        throttle: frame as f32 / 100.0,
                        ..Default::default()
                    };
                    self.send(InterfaceMessage::PlayerInput(Box::new(PlayerInput {
                        player_index: index,
                        controller_state: state,
                    })));
                }
            }
        }
    }

    /// A bot that answers only the newest of the packets waiting for it, after one slow answer,
    /// is not waited for on every later tick (it was before: the answers it skipped were waited for).
    #[test]
    fn a_bot_that_skips_old_packets_is_current_again_soon_after_a_slow_answer() {
        let listener = Listener::bind().unwrap();
        let bot = RawBot::connect(listener.port(), "skipping");
        let bot = std::thread::spawn(move || {
            bot.play(|frame| Duration::from_millis(if frame == 1 { 100 } else { 0 }))
        });
        let mut pending = listener
            .accept(&["skipping".to_owned()], Duration::from_secs(10))
            .unwrap();
        let mut link = BotLink::start(
            pending.remove("skipping").unwrap(),
            &setup(),
            &[1],
            Duration::from_millis(30),
            Duration::from_secs(10),
        )
        .unwrap();
        let mut seen = Vec::new();
        let mut late_at_10 = 0;
        for frame in 0..40 {
            let packet = game_packet(&setup(), &snapshot(), &[Controls::default(); 2], frame);
            link.exchange(packet, None).unwrap();
            seen.push((link.controls()[0].throttle * 100.0).round() as u32);
            if frame == 10 {
                late_at_10 = link.late_ticks;
            }
        }
        assert!(
            (1..=4).contains(&late_at_10),
            "the slow answer made a few ticks late ({late_at_10})"
        );
        assert_eq!(
            link.late_ticks, late_at_10,
            "and no tick after the bot caught up"
        );
        assert_eq!(
            &seen[11..],
            &(11..40).collect::<Vec<_>>()[..],
            "every answer is the one to its own tick again"
        );
        link.close();
        bot.join().unwrap();
    }

    /// One programme's view of the match: its cars, the frames it was sent, how many predictions.
    fn car_bot(
        port: u16,
        agent_id: &str,
        steer: f32,
    ) -> std::thread::JoinHandle<(Vec<u32>, Vec<u32>, usize)> {
        let agent_id = agent_id.to_owned();
        std::thread::spawn(move || {
            let mut connection = RLBotConnection::new(&format!("127.0.0.1:{port}")).unwrap();
            connection
                .send_packet(Hello {
                    agent_id,
                    wants_ball_predictions: true,
                    wants_comms: false,
                    close_between_matches: true,
                })
                .unwrap();
            let info = connection.get_starting_info().unwrap();
            let cars: Vec<u32> = info
                .controllable_team_info
                .controllables
                .iter()
                .map(|c| c.index)
                .collect();
            connection.send_packet(InitComplete {}).unwrap();
            let (mut frames, mut predictions) = (Vec::new(), 0);
            loop {
                match connection.recv_packet() {
                    Ok(rlbot::flat::CoreMessage::GamePacket(packet)) => {
                        frames.push(packet.match_info.frame_num);
                        connection
                            .send_packet(PlayerInput {
                                player_index: cars[0],
                                controller_state: ControllerState {
                                    steer,
                                    ..Default::default()
                                },
                            })
                            .unwrap();
                    }
                    Ok(rlbot::flat::CoreMessage::BallPrediction(p)) => {
                        assert_eq!(p.slices.len(), PREDICTION_TICKS);
                        predictions += 1;
                    }
                    Ok(rlbot::flat::CoreMessage::DisconnectSignal(_)) | Err(_) => {
                        return (cars, frames, predictions);
                    }
                    Ok(_) => {}
                }
            }
        })
    }

    /// A bot that is not a hivemind runs one program per car, as RLBot starts it, each told of its
    /// own car only; with `ticks_per_packet` they are sent a packet every few ticks.
    #[test]
    fn one_program_per_car_and_a_packet_every_few_ticks() {
        if !crate::testing::meshes_loaded() {
            return;
        }
        let listener = Listener::bind().unwrap();
        let bots = [
            car_bot(listener.port(), "p0", 1.0),
            car_bot(listener.port(), "p1", -1.0),
        ];
        let mut pending = listener
            .accept(&["p0".to_owned(), "p1".to_owned()], Duration::from_secs(10))
            .unwrap();
        let links: Vec<SharedLink> = ["p0", "p1"]
            .iter()
            .map(|id| Arc::new(Mutex::new(LinkState::Waiting(pending.remove(*id).unwrap()))))
            .collect();
        let mut sim = Sim::new(2, true, 3);
        let mut snap = GameSnapshot::default();
        sim.read(&mut snap);
        let teams: Vec<Team> = snap.cars.iter().map(|c| c.team).collect();
        assert!(
            Driver::new(
                vec![links[0].clone(); 3],
                teams.clone(),
                sim.pad_layout(),
                "Outside".to_owned(),
                Duration::from_secs(2),
                Duration::from_secs(10),
                4,
            )
            .is_err(),
            "three programs for two cars"
        );
        let mut driver = Driver::new(
            links.clone(),
            teams,
            sim.pad_layout(),
            "Outside".to_owned(),
            Duration::from_secs(2),
            Duration::from_secs(10),
            4,
        )
        .unwrap();
        let mut last = vec![Controls::default(); 4];
        let mut events = StepEvents::default();
        for _ in 0..12 {
            driver.before_tick(&mut sim, &mut last);
            events.clear(4);
            sim.step(1, &mut events);
        }
        assert_eq!((last[1].steer, last[3].steer), (1.0, -1.0));
        for link in &links {
            match &mut *link.lock().unwrap() {
                LinkState::Playing(bot) => {
                    assert_eq!((bot.ticks, bot.packets, bot.late_ticks), (12, 3, 0));
                    bot.close();
                }
                _ => panic!("both programs should be playing"),
            }
        }
        let [p0, p1] = bots.map(|b| b.join().unwrap());
        assert_eq!(
            (p0.0, p1.0),
            (vec![1], vec![3]),
            "each program drives its own car"
        );
        assert_eq!((&p0.1[..], p0.2), (&[0, 4, 8][..], 3));
        assert_eq!((&p1.1[..], p1.2), (&[0, 4, 8][..], 3));
    }

    /// The ball prediction carried on from tick to tick is the one predicted afresh, while nothing
    /// but the arena moves the ball; a ball moved otherwise is predicted afresh.
    #[test]
    fn a_carried_on_ball_prediction_matches_a_fresh_one() {
        if !crate::testing::meshes_loaded() {
            return;
        }
        let mut sim = Sim::new(1, true, 3);
        let mut ball = Body::RESTING;
        ball.pos = Vec3A::new(-1500.0, 2000.0, 900.0);
        ball.vel = Vec3A::new(2200.0, -1600.0, 300.0);
        ball.ang_vel = Vec3A::new(1.0, -2.0, 3.0);
        sim.place(ball, &[]);
        let (mut snap, mut events) = (GameSnapshot::default(), StepEvents::default());
        let mut carried = Predictor::new();
        let mut worst = 0.0f32;
        for tick in 0..400u64 {
            if tick == 200 {
                let mut moved = Body::RESTING;
                moved.pos = Vec3A::new(0.0, 0.0, 1500.0);
                sim.place(moved, &[]);
            }
            sim.read(&mut snap);
            let path = carried.path(snap.ball, tick).to_vec();
            if tick % 10 == 0 || tick == 200 {
                let fresh = Predictor::new().path(snap.ball, tick).to_vec();
                for (a, b) in path.iter().zip(&fresh) {
                    worst = worst.max(a.pos.distance(b.pos));
                }
            }
            events.clear(2);
            sim.step(1, &mut events);
        }
        assert!(
            carried.path.fresh <= 6,
            "carried on nearly always ({} fresh paths in 400 ticks)",
            carried.path.fresh
        );
        assert!(
            carried.path.fresh >= 2,
            "the moved ball was predicted afresh"
        );
        // Measured 0 here: a ball the cars do not touch moves exactly as in the ball-only arena.
        assert!(worst < 0.01, "the whole 6 s agree within {worst} uu");
    }

    #[test]
    fn a_stranger_is_turned_away_and_a_missing_bot_is_named() {
        let listener = Listener::bind().unwrap();
        let stranger = fake_bot(listener.port(), "someone-else", true);
        let err = listener
            .accept(&["nitro-outside-1".to_owned()], Duration::from_millis(500))
            .err()
            .unwrap();
        assert!(
            err.contains("did not connect") && err.contains("nitro-outside-1"),
            "{err}"
        );
        drop(listener); // a stranger that connected late is refused too, so it cannot wait forever
        assert!(
            stranger.join().is_err(),
            "its connection was closed before any match"
        );
    }
}
