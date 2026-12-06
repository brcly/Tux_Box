//! Detect console arithmetic that benefits from a host-double translation.

use crate::{Dxbc, fssm, rdna2, xdat};

/// Whether any program in console `shader` decodes a `v_add_f64`.
#[must_use]
pub fn adds_f64(shader: &[u8]) -> bool {
    any_program(shader, isa_adds_f64)
}

/// Whether a program contains an instruction the compiler can lower using host doubles.
#[must_use]
pub fn uses_host_doubles(shader: &[u8]) -> bool {
    any_program(shader, |isa| {
        rdna2::instructions(isa).any(|op| {
            matches!(
                op.mnemonic.as_str(),
                "v_add_f64" | "v_fma_f32" | "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fma_mix_f32"
            )
        })
    })
}

/// Whether `predicate` holds for any program in console `shader`.
pub(crate) fn any_program(shader: &[u8], predicate: impl Fn(&[u8]) -> bool) -> bool {
    let Ok(container) = Dxbc::parse(shader) else { return false };
    let part = |tag| container.chunk(tag).map(|c| &shader[c.offset..c.offset + c.size]);
    if let Some(dxil) = part(b"DXIL") {
        return dxil.get(24..).and_then(|payload| xdat::programs(payload).ok()).is_some_and(|programs| {
            programs.iter().any(|program| fssm::decode(program).is_ok_and(|code| predicate(&code.isa)))
        });
    }
    part(b"ACCC")
        .and_then(|body| crate::parse_fspx(body).ok())
        .is_some_and(|native| fssm::executable_extent(native.code).is_ok_and(|end| predicate(&native.code[..end])))
}

/// Whether the instruction stream `isa` holds a `v_add_f64`.
#[must_use]
pub fn isa_adds_f64(isa: &[u8]) -> bool {
    rdna2::instructions(isa).any(|op| op.mnemonic == "v_add_f64")
}
