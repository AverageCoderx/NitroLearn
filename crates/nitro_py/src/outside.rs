//! `_core.OutsideBots`: the local listener and the connections of outside RLBot bots. It
//! lives as long as the run, so the arenas rebuilt at every save keep talking to the same bot programs.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use nitro_core::outside::{LinkState, Listener, SharedLink};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "OutsideBots")]
pub struct OutsideBots {
    listener: Listener,
    ids: Vec<String>,
    links: Vec<SharedLink>,
}

impl OutsideBots {
    pub fn link(&self, slot: usize) -> PyResult<SharedLink> {
        self.links.get(slot).cloned().ok_or_else(|| {
            PyValueError::new_err(format!(
                "no connected outside bot {slot} (connected: {}; call accept first)",
                self.links.len()
            ))
        })
    }
}

#[pymethods]
impl OutsideBots {
    /// Opens the listener on 127.0.0.1 (the system picks the port) for `count` bot programs, which are
    /// told the port and their own ids (`ids`) when they are started.
    #[new]
    fn new(count: usize) -> PyResult<Self> {
        if count == 0 {
            return Err(PyValueError::new_err("at least one outside bot"));
        }
        let listener = Listener::bind().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            listener,
            ids: (0..count).map(|k| format!("nitro-outside-{k}")).collect(),
            links: Vec::new(),
        })
    }

    #[getter]
    fn port(&self) -> u16 {
        self.listener.port()
    }

    #[getter]
    fn ids(&self) -> Vec<String> {
        self.ids.clone()
    }

    /// Waits until every bot program has connected and said who it is, or `timeout_s` passes.
    fn accept(&mut self, py: Python<'_>, timeout_s: f64) -> PyResult<()> {
        let (listener, ids) = (&self.listener, &self.ids);
        let mut found = py
            .detach(|| listener.accept(ids, Duration::from_secs_f64(timeout_s)))
            .map_err(PyRuntimeError::new_err)?;
        self.links = ids
            .iter()
            .map(|id| {
                let pending = found
                    .remove(id)
                    .expect("accept returns every id it was given");
                Arc::new(Mutex::new(LinkState::Waiting(pending)))
            })
            .collect();
        Ok(())
    }

    /// Per bot: "waiting" (connected, its match not started), "playing" or "gone: <reason>"; the ticks it
    /// played, those it did not answer in time, and the packets it was sent.
    fn status(&self) -> Vec<(String, u64, u64, u64)> {
        self.links
            .iter()
            .map(|link| {
                match &*link
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    LinkState::Waiting(_) => ("waiting".to_owned(), 0, 0, 0),
                    LinkState::Playing(bot) => {
                        ("playing".to_owned(), bot.ticks, bot.late_ticks, bot.packets)
                    }
                    LinkState::Gone(reason) => (format!("gone: {reason}"), 0, 0, 0),
                }
            })
            .collect()
    }

    /// Tells every bot the match is over and closes the connections.
    fn close(&self) {
        for link in &self.links {
            let mut state = link
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let LinkState::Playing(bot) = &mut *state {
                bot.close();
            }
            *state = LinkState::Gone("closed".to_owned());
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OutsideBots>()
}
