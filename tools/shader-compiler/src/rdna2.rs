//! The compiler's native instruction reader. Each translation uses its source
//! target for every decode, including linked stages, analysis passes and retries.
use std::cell::Cell;

pub use tuxbox_dxbc::rdna2::{
    Enc, Insn, InsnAux, Opnd, SourceIsa, clobbers_scalar, instructions_for, low_word, pc, pc_relative_jump,
    wide_bit_result, writes_scalar,
};

thread_local!(static SOURCE: Cell<SourceIsa> = const { Cell::new(SourceIsa::Xbox) });

/// Compile code whose source ISA is known. Untagged Xbox shaders use the
/// existing mixed Xbox table. Nested translations restore the caller's target.
pub fn with_source_isa<T>(source: SourceIsa, run: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a Cell<SourceIsa>, SourceIsa);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    SOURCE.with(|slot| {
        let _restore = Restore(slot, slot.replace(source));
        run()
    })
}

/// Decode a stream using the source target captured at iterator creation.
pub fn instructions(isa: &[u8]) -> impl Iterator<Item = Insn> + '_ {
    instructions_for(isa, SOURCE.get())
}

/// Decode the full stream for compiler passes that need indexed access.
#[must_use]
pub fn disassemble(isa: &[u8]) -> Vec<Insn> {
    instructions(isa).collect()
}

pub(crate) fn no_effect(ins: &Insn) -> bool {
    matches!((ins.enc, ins.op), (Enc::Sopp, 0 | 32) | (Enc::Vop3, 0x180))
}

/// A complete no-op instruction stream ending in s_endpgm.
pub(crate) fn empty_dispatch(isa: &[u8]) -> bool {
    let mut ops = instructions(isa);
    isa.len().is_multiple_of(4)
        && ops.find(|op| !op.is_complete() || !no_effect(op)).is_some_and(|end| end.raw == [0xbf810000])
        && ops.next().is_none()
}
