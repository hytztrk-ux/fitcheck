//! fitcheck: which local AI models will run on this machine, and how fast.
//!
//! The library holds everything the `fitcheck` binary does, so it can be
//! tested without the terminal: hardware detection ([`hw`]), the model
//! catalog ([`catalog`]), the memory estimate ([`estimate`]) and the speed
//! measurement against a local runtime ([`bench`]).

pub mod bench;
pub mod catalog;
pub mod estimate;
pub mod hw;
pub mod i18n;
pub mod render;
