//! Rewrites of the instruction list made before translation.
use super::*;

mod descriptor_waterfall;
mod election;
mod key_counts;
mod lanes;
mod quad;
mod reductions;
mod wave_sum64;
pub(in crate::hlsl) use descriptor_waterfall::*;
pub(in crate::hlsl) use election::*;
pub(in crate::hlsl) use key_counts::*;
pub(in crate::hlsl) use lanes::*;
pub(in crate::hlsl) use quad::*;
pub(in crate::hlsl) use reductions::*;
pub(in crate::hlsl) use wave_sum64::*;
