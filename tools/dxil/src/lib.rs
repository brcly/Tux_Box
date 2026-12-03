//! DXIL written directly, without HLSL or DXC.
//!
//! `module` holds a DXIL module (LLVM 3.7 types, values, metadata and one
//! entry function) and writes its bitcode through `bitstream`; `container`
//! wraps the bitcode in the DXBC container a driver takes. The validator in
//! `dxil.dll` checks and signs the result: compiling is the translator's job,
//! signing is not, and it takes milliseconds.
mod bitstream;
pub mod container;
pub mod module;
