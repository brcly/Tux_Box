//! Whether a console program adds doubles.
//!
//! A host whose shaders run doubles translates `v_add_f64` as a native add
//! (`xshader --f64-host`), so the provider asks for such a program under a key
//! of its own. The answer only chooses the key: the translation is exact either
//! way, so a container this reader does not know counts as no add.

use crate::{Dxbc, fssm, rdna2, xdat};

/// Whether any program in console `shader` decodes a `v_add_f64`.
#[must_use]
pub fn adds_f64(shader: &[u8]) -> bool {
    programs(shader).is_some_and(|programs| {
        programs.iter().any(|program| fssm::decode(program).is_ok_and(|code| isa_adds_f64(&code.isa)))
    })
}

fn programs(shader: &[u8]) -> Option<Vec<Vec<u8>>> {
    let container = Dxbc::parse(shader).ok()?;
    let part = container.chunk(b"DXIL")?;
    let dxil = shader.get(part.offset..part.offset + part.size)?;
    xdat::programs(dxil.get(24..)?).ok()
}

/// Whether the instruction stream `isa` holds a `v_add_f64`.
#[must_use]
pub fn isa_adds_f64(isa: &[u8]) -> bool {
    rdna2::instructions(isa).any(|op| op.mnemonic == "v_add_f64")
}
