//! Buffer VA ranges that shaders can reach while a translated image is in use.
use super::{heap::ImportedBuffer, placement::DescriptorMap, views::DescriptorBacking};
use crate::commands::page_mapping::BufferMapping;
use std::collections::BTreeSet;
use std::ops::{ControlFlow, Range};
use std::sync::{Arc, Mutex, Weak};
use windows::Win32::Foundation::E_NOTIMPL;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_BUFFER, ID3D12Resource};
use windows::core::Result;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct BufferUse {
    // Derived Ord groups each import's reads and writes into separate ranges.
    write: bool,
    address: u64,
    bytes: u64,
}

impl BufferUse {
    pub(crate) fn new(address: u64, bytes: u64, write: bool) -> Self {
        Self { write, address, bytes }
    }

    pub(crate) fn writes(&self) -> bool {
        self.write
    }

    pub(crate) fn view(native: &ID3D12Resource, offset: u64, bytes: u64, write: bool) -> Option<Self> {
        // SAFETY: the caller retains the resource. Only buffers have a nonzero GPU VA.
        let base = unsafe { native.GetGPUVirtualAddress() };
        (base != 0 && bytes != 0).then(|| Self::new(base.saturating_add(offset), bytes, write))
    }

    pub(in crate::device) fn whole(native: &ID3D12Resource, write: bool) -> Option<Self> {
        // SAFETY: the caller holds a live resource throughout the lookup.
        let desc = unsafe { native.GetDesc() };
        (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then(|| Self::view(native, 0, desc.Width, write)).flatten()
    }

    pub(in crate::device) fn elements(
        native: &ID3D12Resource,
        prefix: u64,
        first: u64,
        count: u32,
        stride: Option<u32>,
        write: bool,
    ) -> Option<Self> {
        let Some(stride) = stride.map(u64::from) else { return Self::whole(native, write) };
        Self::view(native, prefix.saturating_add(first.saturating_mul(stride)), u64::from(count) * stride, write)
    }

    fn offsets(self, native: &Range<u64>) -> Option<Range<u64>> {
        if self.bytes == 0 || !native.contains(&self.address) {
            return None;
        }
        let start = self.address - native.start;
        let length = self.bytes.min(native.end - self.address);
        Some(start..start + length)
    }
}

/// Root arguments have native VAs. Descriptor ranges are resolved at submission,
/// after the title has finished populating the shader-visible heaps.
#[derive(Default, Clone)]
pub(crate) struct ShaderBuffers {
    pub(crate) uses: BTreeSet<BufferUse>,
    /// Shader-visible table CBVs need their current descriptors on every replay.
    pub(crate) cbv_tables: Vec<Range<usize>>,
    /// Local ray shader records can supply addresses from GPU memory.
    pub(crate) indirect: bool,
    /// What the views in a batch's heaps reach, once `resolved`.
    pub(crate) heaps: Option<Arc<super::placement::Reach>>,
}

impl ShaderBuffers {
    pub(in crate::device) fn resolved(
        &self,
        views: &DescriptorMap<DescriptorBacking>,
        heaps: [&[Range<usize>]; 3],
    ) -> Self {
        let mut buffers = Self { uses: self.uses.clone(), indirect: self.indirect, ..Default::default() };
        // A table inside the heaps is already in their reach below.
        let heaps = heaps.concat();
        views.visit_noted(&self.cbv_tables, &heaps, |record| {
            if let DescriptorBacking::ConstantBuffer { access, .. } = record {
                buffers.uses.extend(access.iter().copied());
            }
        });
        buffers.heaps = Some(Arc::new(views.reach(&heaps)));
        buffers
    }

    pub(in crate::device) fn can_write(&self) -> bool {
        self.indirect
            || self.uses.last().is_some_and(|u| u.write)
            || self.heaps.as_ref().is_some_and(|heaps| heaps.write)
    }

    pub(crate) fn extend(&mut self, other: &Self) {
        self.uses.extend(&other.uses);
        self.cbv_tables.extend_from_slice(&other.cbv_tables);
        self.indirect |= other.indirect;
    }
}

pub(in crate::device) enum Backing {
    Fixed(Weak<ImportedBuffer>),
    Sparse(Weak<BufferMapping>),
    // CPU upload mirrors read the original VA at batch submission.
    Mirror(Weak<dyn Send + Sync>),
}

impl Backing {
    fn live(&self) -> bool {
        match self {
            Self::Fixed(weak) => weak.strong_count() != 0,
            Self::Sparse(weak) => weak.strong_count() != 0,
            Self::Mirror(weak) => weak.strong_count() != 0,
        }
    }
}

struct Import {
    native: Range<u64>,
    guest: u64,
    unordered: bool,
    backing: Backing,
}

/// Only buffers backed by title memory can alias a translated image.
#[derive(Default)]
pub(in crate::device) struct Imports(Mutex<Vec<Import>>);

impl Imports {
    pub(in crate::device) fn add(
        &self,
        native: &ID3D12Resource,
        guest: u64,
        bytes: u64,
        unordered: bool,
        backing: Backing,
    ) {
        // SAFETY: the live native buffer was just created with this width.
        let base = unsafe { native.GetGPUVirtualAddress() };
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if entries.len() == entries.capacity() {
            entries.retain(|entry| entry.backing.live());
        }
        entries.push(Import { native: base..base.saturating_add(bytes), guest, unordered, backing });
    }

    pub(in crate::device) fn add_mirror<T: Send + Sync + 'static>(
        &self,
        native: &ID3D12Resource,
        guest: u64,
        bytes: u64,
        owner: &std::sync::Arc<T>,
    ) {
        let weak: Weak<dyn Send + Sync> = std::sync::Arc::downgrade(owner) as Weak<T>;
        self.add(native, guest, bytes, false, Backing::Mirror(weak));
    }

    /// Emit only the bytes reachable through this batch's shader bindings.
    /// For a root descriptor, the containing resource bounds its unsized view.
    /// Break ends just the reads or just the writes of this import. Each
    /// reachable import still has its backing checked, even after a break.
    pub(in crate::device) fn visit(
        &self,
        accesses: &ShaderBuffers,
        mut original: impl FnMut(Range<u64>, bool) -> Result<ControlFlow<()>>,
        mut sparse: impl FnMut(&BufferMapping, Range<u64>, bool) -> Result<ControlFlow<()>>,
    ) -> Result<()> {
        let entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for entry in entries.iter() {
            // The owner is taken once, at the entry's first access, and held
            // through the rest: a heap's views can put thousands of accesses in
            // one import, and taking it each time cost two atomic writes to a
            // cold allocation each (run 395).
            let mut held: Option<Held> = None;
            let mut inspect = |offsets: Range<u64>, write| {
                let held = match &mut held {
                    Some(held) => held,
                    None => held.insert(Held::of(&entry.backing)?),
                };
                match held {
                    Held::Gone => Ok(ControlFlow::Break(())),
                    Held::Original(_) => original(entry.guest + offsets.start..entry.guest + offsets.end, write),
                    Held::Sparse(mapping) => sparse(mapping, offsets, write),
                }
            };
            if accesses.indirect {
                let _ = inspect(0..entry.native.end - entry.native.start, entry.unordered)?;
            } else {
                for write in [false, true] {
                    let first = BufferUse::new(entry.native.start, 0, write);
                    let end = BufferUse::new(entry.native.end, 0, write);
                    let heaps = accesses.heaps.iter().flat_map(|heaps| heaps.range(first, end));
                    for access in accesses.uses.range(first..end).chain(heaps) {
                        if let Some(offsets) = access.offsets(&entry.native)
                            && inspect(offsets, write)?.is_break()
                        {
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// An import's owner, held while its accesses are visited.
enum Held {
    Gone,
    // Held only to keep the owner live.
    Original(#[allow(dead_code)] Arc<dyn Send + Sync>),
    Sparse(Arc<BufferMapping>),
}

impl Held {
    fn of(backing: &Backing) -> Result<Self> {
        Ok(match backing {
            Backing::Fixed(weak) => match weak.upgrade() {
                Some(import) if !import.heap.is_live() => return Err(E_NOTIMPL.into()),
                Some(import) => Self::Original(import),
                None => Self::Gone,
            },
            Backing::Mirror(weak) => weak.upgrade().map_or(Self::Gone, Self::Original),
            Backing::Sparse(weak) => weak.upgrade().map_or(Self::Gone, Self::Sparse),
        })
    }
}

#[cfg(test)]
#[path = "../tests/device/shader_buffers.rs"]
mod tests;
