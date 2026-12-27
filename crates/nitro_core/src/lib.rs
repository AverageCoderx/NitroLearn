//! Rust core of NitroLearn: simulator access, environments and rollout collection.

pub mod actions;
pub mod ball_prediction;
pub mod built;
pub mod capture;
pub mod carry_starts;
pub mod config;
pub mod csv_rows;
pub mod custom;
pub mod demos;
pub mod driver;
pub mod env;
pub mod extras;
#[cfg(test)]
mod gigalearn_rewards;
pub mod lessons;
pub mod match_client;
pub mod mawkzy_starts;
pub mod mechanics;
pub mod meshes;
pub mod obs;
pub mod outside;
pub mod policy;
pub mod pool;
pub mod replay;
pub mod replicar;
pub mod rewards;
pub mod rlpr;
pub mod score;
pub mod scripted;
pub mod setters;
pub mod sim;
pub mod snapshot;
pub mod snapshots;
pub mod team;
pub mod teamplay;
pub mod terminals;
#[cfg(test)]
mod testing;
pub mod views;

/// Which physics engine this build steps.
pub const SIMULATOR: &str = "RocketSim v3";

/// Version of the core, shared with the Python package through the workspace version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
