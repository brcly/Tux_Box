//! Vertex-count execution masks in mesh programs.
//!
//! `v_cmpx_gt_u32 count, lane` keeps the lanes that emit vertices. Empty
//! guest waves skip the guarded region; a nonempty wave still runs its
//! scalar instructions for every lane, including those the compare left
//! out. Vector writes keep inactive lanes' previous values.
use super::*;

/// Whether `ins` is the vertex-count compare against the launch lane.
pub(super) fn vertex_count_cmpx(ins: &Insn, lane: &Opnd, defined: &BTreeMap<Reg, Defined>) -> Option<u8> {
    let ("v_cmpx_gt_u32", [Opnd::Sgpr(count), src], None) =
        (ins.mnemonic.as_str(), ins.src.as_slice(), ins.aux.sdwa.as_ref())
    else {
        return None;
    };
    (src == lane && defined.contains_key(&Reg::S(*count))).then_some(*count)
}

/// Any lane of this guest wave remains in EXEC after a vertex-count compare.
/// `count > (lane & !63)` is the same in every lane of the wave.
pub(super) fn wave_nonempty(l: &mut Lowering, block: usize, lane: Value, count: Value) -> Value {
    let mask = l.dx.i32(!63);
    let base = l.bin(block, BinOp::And, lane, mask);
    l.compare(block, Predicate::Ugt, count, base)
}
