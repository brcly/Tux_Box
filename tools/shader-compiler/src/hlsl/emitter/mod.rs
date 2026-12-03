//! The emitter's methods, by what they translate.
use super::*;

mod analysis;
mod bindings;
mod buffer;
mod buffer_ext;
mod control_flow;
mod exchange;
mod export;
pub(in crate::hlsl) mod flat_ext;
mod geometry;
mod image;
mod image_operands;
mod instruction;
mod interpolation;
mod launch;
mod lds;
pub(in crate::hlsl) mod lds64;
pub(in crate::hlsl) mod live_reads;
mod output;
mod resource_block;
mod resources;
mod scalar;
mod scalar_memory;
mod setup;
mod state;
mod values;
mod vector;
mod vector_exchange;
mod vector_half;
mod vector_wide;

pub(in crate::hlsl) use control_flow::not_skipping;
