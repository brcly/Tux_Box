//! Spelling HLSL: operand names, small expressions and fixed helper code.
use super::*;

mod helper_code;
mod operands;
pub(in crate::hlsl) use helper_code::*;
pub(in crate::hlsl) use operands::*;
