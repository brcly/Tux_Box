//! Whether a console program can write buffer memory.
//!
//! A draw or dispatch is taken to write any buffer the title imported, since
//! a program can store through views nobody resolved. A program with no
//! buffer, global, flat, scratch or scalar store or atomic writes no memory
//! that way: its images are tracked as texture writes, and LDS is its own.

use crate::rdna2::{self, Enc};
use crate::{Dxbc, fssm, xdat};

/// True unless every variant of `shader` is console code that decodes
/// completely and contains no memory store or atomic.
///
/// The answer errs towards true, as `image_writes::may_write_images` does: a
/// desktop shader, a container this reader does not know, an undecoded
/// instruction and an indirect jump all count as a possible write.
#[must_use]
pub fn may_write_memory(shader: &[u8]) -> bool {
    writes_no_memory(shader).is_none()
}

fn writes_no_memory(shader: &[u8]) -> Option<()> {
    let container = Dxbc::parse(shader).ok()?;
    let part = container.chunk(b"DXIL")?;
    let dxil = shader.get(part.offset..part.offset + part.size)?;
    let vertex = u32::from_le_bytes(*dxil.first_chunk()?) >> 16 == VERTEX;
    let variants = xdat::programs(dxil.get(24..)?).ok()?;
    if variants.is_empty() {
        return None;
    }
    for program in &variants {
        stage_writes_no_memory(&fssm::decode(program).ok()?.isa, vertex)?;
    }
    Some(())
}

/// The DXIL program kind of a vertex shader.
const VERTEX: u32 = 1;

/// `Some` when the instruction stream is fully decoded, stays inside itself
/// and has no memory store or atomic.
#[must_use]
pub fn isa_writes_no_memory(isa: &[u8]) -> Option<()> {
    stage_writes_no_memory(isa, false)
}

fn stage_writes_no_memory(isa: &[u8], vertex: bool) -> Option<()> {
    if isa.is_empty() || !isa.len().is_multiple_of(4) {
        return None;
    }
    for op in rdna2::instructions(isa) {
        // A vertex program's call into the hardware fetch program is never
        // run: the translation reads vertex inputs from the input layout.
        let fetch_call = vertex && op.mnemonic == "s_swappc_b64";
        if !op.is_complete()
            || op.enc == Enc::Unknown
            || op.mnemonic.contains('<')
            || !fetch_call
                && matches!(
                    op.mnemonic.as_str(),
                    "s_call_b64" | "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_trap"
                )
            || writes_memory(&op.mnemonic)
        {
            return None;
        }
    }
    Some(())
}

/// A store or atomic to memory outside the wave's LDS and images.
fn writes_memory(mnemonic: &str) -> bool {
    let memory =
        ["buffer_", "tbuffer_", "flat_", "global_", "scratch_", "s_"].iter().any(|family| mnemonic.starts_with(family));
    memory && (mnemonic.contains("store") || mnemonic.contains("atomic"))
}

#[cfg(test)]
#[path = "tests/memory_writes.rs"]
mod tests;
