//! Decoders for the Xbox DirectStorage hardware stages. Platform-independent,
//! so they are tested on any host.
//!
//! - [`rans`]: one lane of the MDU rANS decoder (Microsoft's silicon-rans);
//! - [`lanes`]: several lanes sharing one stream, as BCPack uses them;
//! - [`record`]: the BCPack formats and what their block records share;
//! - [`bc1`], [`bcn`] (BC3, BC4, BC5), [`bc6h`] and [`bc7`]: the block rebuilds.
//!
//! BC2 has no BCPack data in any title measured.
// Every unsafe block outside tests says why it is sound (rust-skills `unsafe-safety-comment`).
#![cfg_attr(
    not(test),
    deny(
        clippy::undocumented_unsafe_blocks,
        clippy::unwrap_used,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_lossless
    )
)]
pub mod bc1;
pub mod bc6h;
pub mod bc7;
pub mod bcn;
pub mod lanes;
mod lanes_fast;
pub mod models;
pub mod rans;
pub mod record;
mod tables;

#[cfg(test)]
#[path = "tests/encode.rs"]
mod encode;
