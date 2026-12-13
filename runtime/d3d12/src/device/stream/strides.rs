//! The stride-table retry for raster pipelines.
//!
//! A pixel or vertex stage that reads a heap buffer by index needs each heap
//! slot's buffer stride; the translator refuses it on the pipeline root alone
//! ("needs the console descriptor stride"). With the stride table appended to
//! the reflected root (`compute_table::reflected_with_strides`) it translates,
//! as on the direct compute path.
use super::super::compute::RootSource;
use super::super::compute_table::{ComputeTable, Program, TableLayout};
use super::super::{Device, shader_cache};
use std::sync::Arc;

/// What a pipeline does with its reflected root when a stage has no
/// translation against it.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Choice<T> {
    /// Every stage translates against the reflected root.
    Keep,
    /// The strided root, against which every stage translates.
    Strided(T),
    /// The guest root, with the stages' own code, and why.
    GuestRoot(&'static str),
}

/// The choice for a reflected root on which stage `untranslated` (if any)
/// has no translation: the strided root when the refusal was for want of the
/// stride and every stage translates against it.
pub(super) fn untranslated_choice<T>(
    untranslated: Option<usize>,
    refused_for_strides: impl FnOnce() -> bool,
    strided: impl FnOnce() -> Result<T, &'static str>,
) -> Choice<T> {
    if untranslated.is_none() {
        return Choice::Keep;
    }
    if !refused_for_strides() {
        return Choice::GuestRoot("not refused for want of the stride");
    }
    match strided() {
        Ok(table) => Choice::Strided(table),
        Err(why) => Choice::GuestRoot(why),
    }
}

/// Whether a raster stage was refused on root `payload` only for want of the stride.
pub(super) fn refused(vertex: &[u8], pixel: Option<&[u8]>, payload: &[u8]) -> bool {
    [Some(vertex), pixel].into_iter().flatten().any(|source| shader_cache::refused_for_heap_strides(source, payload))
}

/// Whether every raster stage has a translation against root `payload`.
pub(super) fn translated(vertex: &[u8], pixel: Option<&[u8]>, payload: &[u8]) -> bool {
    [Some(vertex), pixel].into_iter().flatten().all(|source| {
        shader_cache::raster_with_root(source, payload)
            .is_some_and(|variant| shader_cache::prepared(&variant).is_some())
    })
}

/// The reflected root of `root` with the stride table appended, when every
/// stage translates against it; else why not.
pub(super) fn strided_table(
    device: &Device,
    root: &RootSource,
    vertex: &[u8],
    pixel: Option<&[u8]>,
    node_mask: u32,
) -> Result<Arc<ComputeTable>, &'static str> {
    let program = Program::Raster { vertex, pixel };
    let strided = match super::super::compute_table::reflected_with_strides(&device.native, root, program, node_mask) {
        Ok(TableLayout::Reflected(strided)) => strided,
        Ok(TableLayout::Original(_)) => return Err("strided root came back original"),
        Ok(TableLayout::Unsupported) => return Err("strided root unsupported"),
        Err(_) => return Err("strided root not built"),
    };
    if translated(vertex, pixel, strided.layout.payload()) {
        Ok(strided)
    } else {
        Err("a stage untranslated on the strided root")
    }
}

#[cfg(test)]
#[path = "../../tests/device/stream_strides.rs"]
mod tests;
