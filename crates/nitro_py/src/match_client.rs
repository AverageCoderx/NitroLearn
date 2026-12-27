//! `_core.RLBotMatch`: a match asked of RLBot v5's server on this PC, and followed (`nitro_core::match_client`).

use std::time::Duration;

use nitro_core::match_client::{Followed, MatchClient, configuration};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "RLBotMatch")]
pub struct RLBotMatch {
    client: MatchClient,
}

fn lost(e: std::io::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pymethods]
impl RLBotMatch {
    /// Connects to the server at `port` on this PC (ConnectionError when nothing answers there).
    #[new]
    fn new(py: Python<'_>, port: u16, patience_s: f64) -> PyResult<Self> {
        let patience = Duration::from_secs_f64(patience_s.clamp(0.01, 60.0));
        let client = py.detach(|| MatchClient::connect(port, patience))?;
        Ok(Self { client })
    }

    /// Asks for the match `wanted` (JSON) names.
    fn start(&mut self, py: Python<'_>, wanted: &str) -> PyResult<()> {
        let wanted = configuration(wanted).map_err(PyValueError::new_err)?;
        py.detach(|| self.client.start(wanted)).map_err(lost)
    }

    /// Follows the match for `seconds`: its newest state as JSON, None when no packet came, or "closed" when
    /// RLBot's server is gone.
    fn follow(&mut self, py: Python<'_>, seconds: f64) -> PyResult<Option<String>> {
        let time = Duration::from_secs_f64(seconds.clamp(0.0, 60.0));
        Ok(
            match py.detach(|| self.client.follow(time)).map_err(lost)? {
                Followed::Closed => Some("closed".to_owned()),
                Followed::Match(None) => None,
                Followed::Match(Some(seen)) => Some(seen.json()),
            },
        )
    }

    /// Ends the match; with `server`, RLBot's server closes too.
    fn stop(&mut self, py: Python<'_>, server: bool) -> PyResult<()> {
        py.detach(|| self.client.stop(server)).map_err(lost)
    }
}
