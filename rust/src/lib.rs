//! PPL / RVN verification engine (v1.0), split from the EAW benchmark.
//!
//! * [`engine`], [`scenarios`], [`stats`]: ports of `ppl/engine.py`, `ppl/scenarios.py`, `ppl/stats.py`.
//! * [`montecarlo`]: the simulation runner (Study S).
//! * [`boot`]: bootstrap CIs, AUC and summaries. [`cli`]: argument helpers.

pub mod boot;
pub mod cli;
pub mod engine;
pub mod montecarlo;
pub mod scenarios;
pub mod stats;
