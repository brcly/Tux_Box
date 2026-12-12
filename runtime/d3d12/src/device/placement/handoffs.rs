//! Copies at ordered switches between an Xbox buffer and a native texture.
use super::*;

/// The only GPU operation in a phase, when its internal ordering is known.
#[derive(Default, Clone)]
pub(crate) enum PhaseCommand {
    #[default]
    Empty,
    SingleDraw(crate::device::shader_buffers::ShaderBuffers),
    SingleDispatch,
    Other,
}

impl PhaseCommand {
    pub(crate) fn record(&self, candidate: impl FnOnce() -> Self) -> Self {
        if matches!(self, Self::Empty) { candidate() } else { Self::Other }
    }

    pub(crate) fn certified(&self) -> bool {
        matches!(self, Self::SingleDraw(_) | Self::SingleDispatch)
    }
}

#[derive(Default, Clone)]
pub(crate) struct Phase {
    pub(crate) reads: Vec<Arc<Texture>>,
    pub(crate) writes: Vec<Arc<Texture>>,
    pub(crate) heaps: Vec<Range<usize>>,
    pub(crate) read_heaps: Vec<Range<usize>>,
    pub(crate) fed_heaps: Vec<Range<usize>>,
    pub(crate) bitmaps: Vec<crate::commands::heap_writes::Use>,
    pub(crate) buffers: crate::device::shader_buffers::ShaderBuffers,
    pub(crate) copies: crate::commands::BufferCopies,
    pub(crate) command: PhaseCommand,
}

/// Where a batch's native label wait stands relative to the hook called around it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WaitPoint {
    /// The commands before the wait have been issued; the wait has not.
    /// `issued` says whether any guest command was, since the batch began or
    /// its last wait.
    Before { issued: bool },
    /// The queue now waits; nothing after the wait has been issued.
    After,
}

/// Called around each native label wait in a batch (`memory_wait::submit`).
pub(crate) type AroundWait<'a> = &'a mut dyn FnMut(WaitPoint) -> Result<()>;

pub(crate) struct Handoff {
    pub(crate) at: usize,
    pub(crate) list: ID3D12CommandList,
}

fn boundaries<'a, T: 'a>(phases: impl Iterator<Item = (&'a [T], &'a [T])>) -> impl Iterator<Item = (usize, &'a T)> {
    phases.enumerate().flat_map(|(index, (before, after))| {
        before.iter().map(move |list| (index, list)).chain(after.iter().map(move |list| (index + 1, list)))
    })
}

pub(super) fn lists(copies: &[queue_copies::QueuedCopies]) -> Vec<Handoff> {
    boundaries(copies.iter().map(|copy| (copy.before.as_slice(), copy.after.as_slice())))
        .map(|(at, list)| Handoff { at, list: list.clone() })
        .collect()
}

/// A gather before the command or a scatter after it is sufficient only
/// when every overlapping read observes the bytes from before the write.
fn ordered_inside(
    command: &PhaseCommand,
    overlap: remapped::Overlap,
    has_image_writes: bool,
    only_vertex_inputs_overlap: impl FnOnce(&crate::device::shader_buffers::ShaderBuffers) -> Result<bool>,
) -> Result<bool> {
    match overlap {
        remapped::Overlap::Independent => Ok(true),
        remapped::Overlap::FixedOrMirroredBuffer => Ok(false),
        remapped::Overlap::QueueBacked => match command {
            PhaseCommand::SingleDispatch => Ok(!has_image_writes),
            PhaseCommand::SingleDraw(non_ia) if has_image_writes => only_vertex_inputs_overlap(non_ia),
            PhaseCommand::SingleDraw(_) | PhaseCommand::Other | PhaseCommand::Empty => Ok(false),
        },
    }
}

impl Phase {
    fn resolve(
        &self,
        device: &Device,
        narrow: &super::read_residency::Gather,
        stable_gate: bool,
    ) -> Result<queue_use::Batch> {
        let (mut reads, mut writes) = (self.reads.clone(), self.writes.clone());
        let views = &device.state.placements.views;
        // A recent read-residency sample cannot establish that the pixel shader
        // never sees the render target. Count all reachable views for the proof.
        let (heaps, read, fed) = (&self.heaps, &self.read_heaps, &self.fed_heaps);
        if self.command.certified() {
            views.gather(heaps, read, fed, None, &mut reads, &mut writes);
        } else {
            narrow.narrowed(|narrow| views.gather(heaps, read, fed, narrow, &mut reads, &mut writes));
        }
        let ranges: Vec<_> =
            self.bitmaps.iter().flat_map(|used| used.heaps.iter().map(|heap| heap.range.clone())).collect();
        let mut candidates = Vec::new();
        views.writable(&ranges, &mut candidates);
        let shader_writes_image = writes.len() != self.writes.len() || !candidates.is_empty();
        let known: Vec<*const Texture> = writes.iter().map(Arc::as_ptr).collect();
        let gates = super::heap_writes::Gates::new(&self.bitmaps, &candidates);
        writes.extend(candidates.into_iter().map(|(_, texture)| texture));
        let unsupported = || windows::core::Error::from_hresult(E_NOTIMPL);
        if self.copies.conflicts(|| !reads.is_empty(), || !writes.is_empty()) {
            return Err(unsupported());
        }
        let overlap = |buffers: &crate::device::shader_buffers::ShaderBuffers| {
            remapped::conflicts_in_batch(
                device,
                &reads,
                &writes,
                buffers,
                [&self.heaps, &self.read_heaps, &self.fed_heaps],
                stable_gate,
            )
        };
        if !ordered_inside(&self.command, overlap(&self.buffers)?, !writes.is_empty(), |non_ia| {
            let Some(target) = self.writes.first() else { return Ok(false) };
            if shader_writes_image
                || self.writes.iter().any(|t| t.native.as_raw() != target.native.as_raw())
                || reads.iter().any(|t| t.native.as_raw() == target.native.as_raw())
            {
                return Ok(false);
            }
            // Removing *only* the IA access must eliminate every conflict,
            // including aliases through shader descriptors bound to the same VA.
            let mut shader = non_ia.clone();
            shader.cbv_tables.clone_from(&self.buffers.cbv_tables);
            Ok(overlap(&shader)? == remapped::Overlap::Independent)
        })? {
            return Err(unsupported());
        }
        Ok(queue_use::Batch::new(&reads, &writes, |texture| known.contains(&core::ptr::from_ref(texture)), gates))
    }
}

/// Log a plan the submission cannot run.
pub(super) fn logged(planned: Result<Vec<queue_use::Batch>>) -> Result<Vec<queue_use::Batch>> {
    planned.inspect_err(|error| {
        crate::diagnostics::recording_error(format_args!(
            "cannot order buffer and texture accesses: {:?}",
            error.code()
        ));
    })
}

/// Whether the batch runs in phases. Otherwise it keeps the whole-submission
/// order, as for the aliases the submission reports, which is how such batches
/// ran before images followed their pages: refusing them dropped every later
/// batch on the queue.
///
/// Without phases that order is the only one, so the page scan (`overlap`),
/// which visits every page of every image, is not run: it cost about 60 ms a
/// submission once the world loaded, under the submission lock.
fn order(
    phases: bool,
    direct: bool,
    untracked: bool,
    unbacked: impl FnOnce() -> bool,
    overlap: impl FnOnce() -> Result<remapped::Overlap>,
) -> Result<bool> {
    if !phases {
        if direct {
            super::report_alias("an ordered batch without phases");
        }
        return Ok(false);
    }
    let overlap = overlap()?;
    if !direct && overlap == remapped::Overlap::Independent {
        return Ok(false);
    }
    let whole = if overlap == remapped::Overlap::FixedOrMirroredBuffer {
        Some("a fixed or mirrored buffer over images in one batch")
    } else if untracked {
        Some("untracked copies in an ordered batch")
    } else if unbacked() {
        Some("an image without queue backing in an ordered batch")
    } else {
        None
    };
    if let Some(what) = whole {
        super::report_alias(what);
    }
    Ok(whole.is_none())
}

/// Each image use in an ordered batch must be accounted for, including
/// descriptors rewritten after Close. Only native page-backed resources can
/// exchange bytes at GPU boundaries; a host upload mirror would remain stale.
pub(super) fn plan(
    device: &Device,
    phases: &[Phase],
    reads: &[Arc<Texture>],
    writes: &[Arc<Texture>],
    buffers: &crate::device::shader_buffers::ShaderBuffers,
    heaps: [&[Range<usize>]; 3],
    copies: crate::commands::BufferCopies,
    narrow: &super::read_residency::Gather,
    stable_gate: bool,
) -> Result<Vec<queue_use::Batch>> {
    let mapped = |texture: &Arc<Texture>| texture.has_queue_backing() || texture.mapped_pages().is_some();
    let direct = copies.conflicts(|| reads.iter().any(mapped), || writes.iter().any(mapped));
    let unbacked = || reads.iter().chain(writes).any(|t| !t.has_queue_backing());
    let overlap = || remapped::conflicts_in_batch(device, reads, writes, buffers, heaps, stable_gate);
    if !order(!phases.is_empty(), direct, copies.untracked, unbacked, overlap)? {
        return Ok(Vec::new());
    }
    let resolved = phases.iter().map(|p| p.resolve(device, narrow, stable_gate)).collect::<Result<Vec<_>>>();
    let Some(batches) = or_whole_order(resolved)? else { return Ok(Vec::new()) };
    let image_ids = |textures: &[Arc<Texture>]| -> std::collections::BTreeSet<usize> {
        textures.iter().map(|t| t.native.as_raw().addr()).collect()
    };
    // Per-phase heap resolution can expose additional readers or writers that
    // aggregate heap narrowing dropped. The outer image lease must cover all of them.
    let aggregate = queue_use::Batch::new(reads, writes, |_| true, Default::default());
    let mut all_reads = std::collections::BTreeSet::new();
    let mut all_writes = std::collections::BTreeSet::new();
    for batch in &batches {
        all_reads.extend(image_ids(&batch.reads));
        all_writes.extend(image_ids(&batch.writes));
    }
    let differ = all_reads != image_ids(&aggregate.reads) || all_writes != image_ids(&aggregate.writes);
    if differ {
        super::report_alias("phases that reach other images than their batch");
        return Ok(Vec::new());
    }
    // A sole phase uses the ordinary whole-submission gather and scatter.
    Ok(if batches.len() == 1 { Vec::new() } else { batches })
}

/// Phases that cannot be ordered (`E_NOTIMPL`) keep the whole-submission
/// order, like an image without queue backing (`order`): a pass that reads
/// what another pass of the batch wrote may see the earlier bytes, but
/// refusing the batch drops every later batch on the queue and fails the
/// title's Present. Images in the title's committed graphics heaps have
/// queue backing, so their batches reach this (run 436). `None` for that
/// order.
fn or_whole_order<T>(resolved: Result<Vec<T>>) -> Result<Option<Vec<T>>> {
    match resolved {
        Err(error) if error.code() == E_NOTIMPL => {
            super::report_alias("phases that cannot be ordered");
            Ok(None)
        }
        resolved => resolved.map(Some),
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/handoffs.rs"]
mod tests;
