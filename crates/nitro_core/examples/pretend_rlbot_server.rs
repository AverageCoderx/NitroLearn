//! A stand-in for RLBot's server and Rocket League, to run `nitro play-match` where neither is: it takes the match a
//! client asks for, starts the bots' programs as RLBot does, and plays the match in the simulator, printing the lines
//! RLBot's server prints. Checks only; it listens on this computer alone.
//!
//!     PRETEND_MESHES=collision_meshes PRETEND_SECONDS=30 pretend_rlbot_server [port]
//!
//! PRETEND_SPEED: how much faster than a real match (default 1). PRETEND_FAIL: "game" (Rocket League never opens),
//! "silent" (it opens and sends nothing), "quiet" (it stops in the middle of the match), "crash" (the server ends).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::{Duration, Instant};

use nitro_core::outside::{MatchSetup, field_info, game_packet};
use nitro_core::sim::Sim;
use nitro_core::snapshot::Controls;
use nitro_core::snapshot::{GameSnapshot, StepEvents};
use rlbot_flat::flat::{
    ControllableInfo, ControllableTeamInfo, CoreMessage, CorePacket, DisconnectSignal,
    InterfaceMessage, InterfacePacket, InterfacePacketRef, MatchConfiguration, MatchPhase,
    PlayerClass,
};
use rlbot_flat::planus::{Builder, ReadAsRoot};

const GOAL: f32 = 5215.0;

fn setting(name: &str) -> String {
    std::env::var(format!("PRETEND_{name}")).unwrap_or_default()
}

fn number(name: &str, other: f32) -> f32 {
    setting(name).parse().unwrap_or(other)
}

fn send(stream: &mut TcpStream, message: CoreMessage) -> std::io::Result<()> {
    let packet: CorePacket = message.into();
    let mut builder = Builder::new();
    let bytes = builder.finish(packet, None);
    let mut frame = u16::try_from(bytes.len())
        .expect("short")
        .to_be_bytes()
        .to_vec();
    frame.extend_from_slice(bytes);
    stream.write_all(&frame)
}

fn read(stream: &mut TcpStream) -> Option<InterfaceMessage> {
    let mut len = [0u8; 2];
    stream.read_exact(&mut len).ok()?;
    let mut body = vec![0u8; usize::from(u16::from_be_bytes(len))];
    stream.read_exact(&mut body).ok()?;
    let packet = InterfacePacketRef::read_as_root(&body).ok()?;
    Some(InterfacePacket::try_from(packet).ok()?.message)
}

enum News {
    Joined(TcpStream),
    Said(usize, InterfaceMessage),
}

/// One client, read on its own thread.
fn listen(id: usize, mut stream: TcpStream, tell: Sender<News>) {
    thread::spawn(move || {
        while let Some(message) = read(&mut stream) {
            if tell.send(News::Said(id, message)).is_err() {
                return;
            }
        }
    });
}

struct Client {
    stream: TcpStream,
    agent: String,
    ready: bool,
}

fn say(level: &str, part: &str, text: &str) {
    println!("12:00:00 {level:>5} RLBotServer {part:>18}: {text}");
}

fn main() {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|p| p.parse().ok())
        .unwrap_or(23234);
    let meshes = setting("MESHES");
    nitro_core::meshes::load(meshes.as_ref()).expect("PRETEND_MESHES: the arena files");
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("the port is free");
    say("INFO", "Main", "Waiting for connections...");
    let (tell, news) = channel();
    let joins = tell.clone();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if joins.send(News::Joined(stream)).is_err() {
                return;
            }
        }
    });
    let mut clients: Vec<Client> = Vec::new();
    while let Some(wanted) = wait_for_match(&news, &tell, &mut clients) {
        if !play(&wanted, &news, &tell, &mut clients) {
            break;
        }
    }
    for client in &mut clients {
        let _ = send(
            &mut client.stream,
            CoreMessage::DisconnectSignal(Box::new(DisconnectSignal {})),
        );
    }
    say("INFO", "Main", "Server shut down successfully.");
}

/// Takes in what clients do; Some(message) for what the caller has to see.
fn take(
    news: News,
    tell: &Sender<News>,
    clients: &mut Vec<Client>,
) -> Option<(usize, InterfaceMessage)> {
    match news {
        News::Joined(stream) => {
            listen(
                clients.len(),
                stream.try_clone().expect("a socket"),
                tell.clone(),
            );
            clients.push(Client {
                stream,
                agent: String::new(),
                ready: false,
            });
            None
        }
        News::Said(id, InterfaceMessage::ConnectionSettings(settings)) => {
            clients[id].agent.clone_from(&settings.agent_id);
            Some((id, InterfaceMessage::ConnectionSettings(settings)))
        }
        News::Said(id, message) => Some((id, message)),
    }
}

fn wait_for_match(
    news: &Receiver<News>,
    tell: &Sender<News>,
    clients: &mut Vec<Client>,
) -> Option<MatchConfiguration> {
    loop {
        match take(news.recv().ok()?, tell, clients) {
            Some((_, InterfaceMessage::MatchConfiguration(wanted))) => return Some(*wanted),
            Some((_, InterfaceMessage::StopCommand(stop))) if stop.shutdown_server => return None,
            _ => {}
        }
    }
}

/// Plays the match; false when the server is to close.
fn play(
    wanted: &MatchConfiguration,
    news: &Receiver<News>,
    tell: &Sender<News>,
    clients: &mut Vec<Client>,
) -> bool {
    let fail = setting("FAIL");
    say(
        "INFO",
        "LaunchManager",
        "Launching Rocket League via Epic: \"RocketLeague.exe -rlbot\"...",
    );
    thread::sleep(Duration::from_secs_f32(number("OPENS", 1.0)));
    if fail == "game" {
        return wait_for_match(news, tell, clients).is_some();
    }
    say("INFO", "BridgeHandler", "Connected to Rocket League");
    let cars = &wanted.player_configurations;
    // One program for a hivemind's cars on a team, else one a car.
    let mut programs: Vec<(String, u32, Vec<usize>)> = Vec::new();
    for (car, config) in cars.iter().enumerate() {
        let PlayerClass::CustomBot(bot) = &config.variety else {
            continue;
        };
        let known = programs
            .iter_mut()
            .find(|(id, team, _)| bot.hivemind && *id == bot.agent_id && *team == config.team);
        if let Some((_, _, its)) = known {
            its.push(car);
            continue;
        }
        programs.push((bot.agent_id.clone(), config.team, vec![car]));
        let (name, agent) = (bot.name.clone(), bot.agent_id.clone());
        let started = Command::new("sh")
            .args(["-c", &bot.run_command])
            .current_dir(&bot.root_dir)
            .env("RLBOT_AGENT_ID", agent)
            .env(
                "RLBOT_SERVER_PORT",
                std::env::args().nth(1).unwrap_or("23234".into()),
            )
            .spawn();
        say("INFO", "LaunchManager", &format!("Launched bot: {name}"));
        match started {
            Ok(mut child) => drop(thread::spawn(move || {
                let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
                if code != 0 {
                    let text = format!(
                        "Bot {name} exited with error code {code}. See previous logs for more information."
                    );
                    say("ERROR", "LaunchManager", &text);
                }
            })),
            Err(err) => say("ERROR", "LaunchManager", &err.to_string()),
        }
    }
    let of_team = |team| cars.iter().filter(|c| c.team == team).count();
    let side = of_team(0).max(of_team(1));
    let mut sim = Sim::new(side, true, 0);
    // The arena's car each player drives.
    let mut taken = vec![false; sim.num_cars()];
    let places: Vec<usize> = cars
        .iter()
        .map(|config| {
            let at = (0..sim.num_cars())
                .find(|&c| !taken[c] && sim.team(c).index() as u32 == config.team);
            let at = at.expect("a place");
            taken[at] = true;
            at
        })
        .collect();
    let setup = MatchSetup {
        teams: (0..sim.num_cars()).map(|c| sim.team(c)).collect(),
        driven: Vec::new(),
        bot_name: String::new(),
        pads: sim.pad_layout(),
    };
    let mut drivers: Vec<(usize, usize)> = Vec::new(); // client, program
    let ended = |frame: u32| frame as f32 / 120.0 >= number("SECONDS", 30.0);
    let (mut frame, mut score, mut waited) = (0u32, [0u32; 2], Instant::now());
    let mut last = vec![Controls::default(); sim.num_cars()];
    let mut events = StepEvents::default();
    events.clear(sim.num_cars());
    let mut snap = GameSnapshot::default();
    let mut shown_end = 0;
    sim.reset_to_kickoff(1);
    loop {
        while let Ok(one) = news.try_recv() {
            let Some((id, message)) = take(one, tell, clients) else {
                continue;
            };
            match message {
                InterfaceMessage::ConnectionSettings(_) if !clients[id].agent.is_empty() => {
                    let place = programs.iter().enumerate().position(|(p, (agent, _, _))| {
                        *agent == clients[id].agent && !drivers.iter().any(|d| d.1 == p)
                    });
                    let Some(place) = place else { continue };
                    drivers.push((id, place));
                    let (_, team, its) = &programs[place];
                    let own = ControllableTeamInfo {
                        team: *team,
                        controllables: its
                            .iter()
                            .map(|&c| ControllableInfo {
                                index: c as u32,
                                identifier: c as i32 + 1,
                            })
                            .collect(),
                    };
                    for message in [
                        CoreMessage::FieldInfo(Box::new(field_info(&setup.pads))),
                        CoreMessage::MatchConfiguration(Box::new(wanted.clone())),
                        CoreMessage::ControllableTeamInfo(Box::new(own)),
                    ] {
                        let _ = send(&mut clients[id].stream, message);
                    }
                }
                InterfaceMessage::InitComplete(_) => {
                    clients[id].ready = true;
                    if drivers.iter().any(|d| d.0 == id) {
                        let ready = drivers.iter().filter(|d| clients[d.0].ready).count();
                        say(
                            "INFO",
                            "MatchStarter",
                            &format!("Agents ready: {ready} / {}", programs.len()),
                        );
                    }
                }
                InterfaceMessage::PlayerInput(input) => {
                    let to = &input.controller_state;
                    let controls = Controls {
                        throttle: to.throttle,
                        steer: to.steer,
                        pitch: to.pitch,
                        yaw: to.yaw,
                        roll: to.roll,
                        jump: to.jump,
                        boost: to.boost,
                        handbrake: to.handbrake,
                    };
                    if let Some(&at) = places.get(input.player_index as usize) {
                        last[at] = controls;
                    }
                }
                InterfaceMessage::StopCommand(stop) => {
                    say("INFO", "MatchStarter", "Stopping the match");
                    for &(id, _) in &drivers {
                        let signal = CoreMessage::DisconnectSignal(Box::new(DisconnectSignal {}));
                        let _ = send(&mut clients[id].stream, signal);
                    }
                    thread::sleep(Duration::from_millis(300));
                    return !stop.shutdown_server;
                }
                _ => {}
            }
        }
        let all_ready =
            drivers.len() == programs.len() && drivers.iter().all(|d| clients[d.0].ready);
        if !all_ready || fail == "silent" {
            thread::sleep(Duration::from_millis(5));
            waited = Instant::now();
            continue;
        }
        let at = f64::from(frame) / 120.0 / f64::from(number("SPEED", 1.0));
        if waited.elapsed().as_secs_f64() < at {
            thread::sleep(Duration::from_millis(1));
            continue;
        }
        if fail == "crash" && frame > 240 {
            std::process::exit(1);
        }
        frame += 1;
        if fail == "quiet" && frame > 240 {
            continue;
        }
        let over = ended(frame);
        if !over {
            for (car, &controls) in last.iter().enumerate() {
                sim.set_controls(car, controls);
            }
            sim.step(1, &mut events);
        }
        sim.read(&mut snap);
        if snap.ball.pos.y.abs() > GOAL {
            score[usize::from(snap.ball.pos.y < 0.0)] += 1;
            sim.reset_to_kickoff(u64::from(frame));
        }
        let mut packet = game_packet(&setup, &snap, &last, frame);
        packet.players = places
            .iter()
            .map(|&at| packet.players[at].clone())
            .collect();
        for (player, config) in packet.players.iter_mut().zip(cars) {
            player.is_bot = !matches!(config.variety, PlayerClass::Human(_));
            player.name = match &config.variety {
                PlayerClass::CustomBot(bot) => bot.name.clone(),
                _ => "Player".into(),
            };
        }
        for (team, goals) in packet.teams.iter_mut().zip(score) {
            team.score = goals;
        }
        packet.match_info.is_unlimited_time = false;
        packet.match_info.game_time_remaining =
            (number("SECONDS", 30.0) - frame as f32 / 120.0).max(0.0);
        if over {
            packet.match_info.match_phase = MatchPhase::Ended;
            shown_end += 1;
        }
        if shown_end <= 3 {
            for client in clients.iter_mut().filter(|c| c.ready) {
                let message = CoreMessage::GamePacket(Box::new(packet.clone()));
                let _ = send(&mut client.stream, message);
            }
        }
    }
}
