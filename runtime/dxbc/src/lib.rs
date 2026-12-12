//! DirectX shader containers, signatures, and raster-stage linkage.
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

#[cfg(feature = "native-bindings")]
pub mod compute_table;
mod container;
#[cfg(feature = "native-bindings")]
pub mod float64;
mod fspx;
#[cfg(feature = "native-bindings")]
pub mod fssm;
pub mod group_base;
pub mod heap_writes;
#[cfg(feature = "native-bindings")]
pub mod image_writes;
#[cfg(feature = "native-bindings")]
pub mod inline_sampler;
pub mod loop_report;
#[cfg(feature = "native-bindings")]
pub mod memory_writes;
#[cfg(feature = "native-bindings")]
pub mod mesh_table;
pub mod ordered_dxil;
pub mod pso_recipe;
mod raster;
pub mod ray;
#[cfg(feature = "native-bindings")]
pub mod rdna2;
pub mod rootsig;
mod signature;
#[cfg(feature = "native-bindings")]
pub mod store_view;
#[cfg(feature = "native-bindings")]
pub mod structured_srv;
#[cfg(feature = "native-bindings")]
pub mod xdat;

pub use container::{Chunk, Dxbc};
pub use fspx::{Fspx, compute_threads, parse_fspx, shader_compute_threads, wave_lane_range};
pub use raster::{exports_stencil_reference, has_packing_mismatch, pixel_input_order, raster_outputs};
pub use signature::{SigElement, parse_signature, parse_signature_part};

#[cfg(test)]
#[path = "tests/lib.rs"]
mod tests;

#[cfg(all(test, feature = "native-bindings"))]
#[path = "tests/console_container.rs"]
mod console_container;
