//! Views a raster program reads beyond raw and structured buffers. A typed
//! buffer must be the table entry the program's own records name. A texture
//! that is not two-dimensional takes its coordinate count from the view.
use super::{Enc, Insn, Lowering, Res};

/// Whether the format instruction accesses a fixed typed buffer at an element index.
/// A structured buffer with one-word elements takes the same instruction,
/// so the used-resource record and the PSV row must both name a typed buffer.
pub(super) fn typed_access(l: &Lowering, ins: &Insn, view: Option<&[Res]>) -> Result<bool, String> {
    let Some(&[Res::TBuf(slot, uav)]) = view else { return Ok(false) };
    if !matches!(l.em.ex.stage, crate::Stage::Mesh | crate::Stage::Pixel)
        || ins.enc != Enc::Mubuf
        || !(matches!(
            ins.mnemonic.as_str(),
            "buffer_load_format_x" | "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw"
        ) || l.em.ex.stage == crate::Stage::Pixel && uav && ins.mnemonic == "buffer_store_format_xyzw")
    {
        return Ok(false);
    }
    // With IDXEN clear the vector-address field is unused and the typed
    // access reads element zero. Byte offsets and coherence flags still need
    // their own lowering rather than being mistaken for an element index.
    if !matches!(ins.aux.mask, 0 | 2) {
        return Err(format!("direct: raster typed buffer load without a plain element index at {:#x}", ins.offset));
    }
    let kind = u32::from(uav);
    let register = l.em.register_of(kind, slot);
    let space = l.em.binding_spaces.get(&(kind, slot)).copied().unwrap_or(0);
    if l.em.ex.stage == crate::Stage::Pixel {
        let (typed, structured) = if uav { (6, 8) } else { (3, 5) };
        let count = |ty| {
            l.em.ex
                .resources
                .iter()
                .filter(|row| {
                    row.res_type == ty && row.space == space && row.lower <= register && register <= row.upper
                })
                .count()
        };
        if count(typed) != 1 || count(structured) != 0 {
            return Err(format!("direct: pixel buffer at {:#x} has no single typed binding", ins.offset));
        }
        return Ok(true);
    }
    let mut entries = l.em.mesh_bindings.iter().flat_map(|mesh| &mesh.tables).filter(|(_, binding)| {
        (binding.kind, binding.register, binding.space) == (kind, register, space) && binding.stride_words.is_none()
    });
    let (Some((&(sgpr, offset), _)), None) = (entries.next(), entries.next()) else {
        return Err(format!("direct: mesh typed buffer at {:#x} has no single table entry", ins.offset));
    };
    let (class, typed, structured) = if uav { (0x303, 6, 8) } else { (0x300, 3, 5) };
    // Four descriptor words holding one four-channel element.
    let recorded = tuxbox_dxbc::compute_table::records(&l.em.ex.fssm).is_some_and(|mut rows| {
        rows.any(|[row_class, at, row_register, shape, location]| {
            (row_class, row_register, shape, location & 0xff) == (class, register, 4, 4)
                && at.checked_mul(4) == Some(offset)
                && ((location >> 8) & 0xff).checked_add(8) == Some(u32::from(sgpr))
        })
    });
    let named = |ty| {
        l.em.ex
            .resources
            .iter()
            .filter(|r| r.res_type == ty && r.space == space && r.lower <= register && register <= r.upper)
            .count()
    };
    if !recorded || named(typed) != 1 || named(structured) != 0 {
        return Err(format!("direct: mesh table entry at {:#x} is not a typed buffer", ins.offset));
    }
    Ok(true)
}

/// Coordinates of a level-zero sample from a one- or three-dimensional
/// table texture, when `ins` names the matching raster sample.
pub(super) fn line_or_volume_sample(l: &Lowering, ins: &Insn, view: &Res) -> Option<u8> {
    let (Res::Tex(_, dim @ (0 | 2)) | Res::HeapTexture(_, dim @ (0 | 2))) = view else { return None };
    (matches!(l.em.ex.stage, crate::Stage::Mesh | crate::Stage::Pixel)
        && ins.mnemonic == "image_sample_lz"
        && ins.aux.imm == i64::from(*dim)
        && ins.raw[1] >> 30 == 0)
        .then_some(if *dim == 0 { 1 } else { 3 })
}
