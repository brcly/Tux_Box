//! Compute translations with native double adds, for hosts whose shaders run doubles.
//!
//! On such a host the compiler writes `v_add_f64` as a native add where the
//! program's MODE allows (`xshader --f64-host`). That translation needs doubles,
//! so it has keys of its own: `<source>_f64` and, for 32-lane hosts,
//! `<source>_w32_f64`. A host without doubles never asks for them and keeps the
//! ordinary keys, as does every program without a double add.
use std::sync::atomic::{AtomicU8, Ordering};

const UNKNOWN: u8 = 0;
const DOUBLES: u8 = 1;
const NO_DOUBLES: u8 = 2;

/// Whether the devices of this process run doubles. One without them settles it.
static HOST: AtomicU8 = AtomicU8::new(UNKNOWN);

/// The state after a device reports `doubles`: the first answer, unless a device lacks them.
pub(super) fn joined(state: u8, doubles: bool) -> u8 {
    match (state, doubles) {
        (_, false) | (NO_DOUBLES, _) => NO_DOUBLES,
        _ => DOUBLES,
    }
}

/// Record whether a device's shaders run doubles (its host profile's `doubles`).
pub(in crate::device) fn note_host(doubles: bool) {
    // A compare-exchange loop, as `fetch_update` is deprecated and its replacement is newer than our Rust 1.95.
    let mut state = HOST.load(Ordering::Acquire);
    while let Err(seen) = HOST.compare_exchange_weak(state, joined(state, doubles), Ordering::AcqRel, Ordering::Acquire)
    {
        state = seen;
    }
}

/// Whether compute program `shader` is asked for with native double adds.
pub(super) fn wanted(shader: &[u8]) -> bool {
    HOST.load(Ordering::Acquire) == DOUBLES && tuxbox_dxbc::float64::adds_f64(shader)
}

/// The key and request kind of the ordinary translation of compute program `source`.
pub(super) fn ordinary(source: &str, doubles: bool) -> (String, &'static str) {
    if doubles { (format!("{source}_f64"), "f64") } else { (source.to_owned(), "dxbc") }
}

/// The key and request kind of its translation for a host with 32-lane waves.
pub(super) fn narrow(source: &str, doubles: bool) -> (String, &'static str) {
    if doubles { (format!("{source}_w32_f64"), "wave32f64") } else { (format!("{source}_w32"), "wave32") }
}

#[cfg(test)]
#[path = "../../tests/device/shader_cache/native_doubles.rs"]
mod tests;
