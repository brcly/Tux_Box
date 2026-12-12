//! Order a change to a translated image's backing against uploads and publications.
use super::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;

fn reached(completed: u64, tick: u64) -> Result<()> {
    if completed == u64::MAX {
        return Err(windows::core::Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED));
    }
    if completed < tick {
        return Err(windows::core::Error::from_hresult(E_NOTIMPL));
    }
    Ok(())
}

pub(super) fn fence_reached(fence: &ID3D12Fence, tick: u64) -> Result<()> {
    // SAFETY: the owning submission retains the native fence.
    reached(unsafe { fence.GetCompletedValue() }, tick)
}

pub(super) fn check_staging(
    queue_copy: bool,
    host_read: bool,
    label_wait: bool,
    host_check: impl FnOnce() -> Result<()>,
) -> Result<()> {
    // A wait inside the guest list comes after the gather. It can let another
    // queue change the mapping before later commands use it, so the batch
    // gathers again after each wait (`queue_use::Batch::execute`).
    let _ = (queue_copy, label_wait);
    if host_read { host_check() } else { Ok(()) }
}

/// What `Placements::prepare_texture` found or made.
pub(super) enum Prepared {
    /// Already placed, so already registered.
    Found(Arc<Texture>),
    /// A new native image, to register and place.
    New(Arc<Texture>),
    /// A view sharing a placed texture's native image, to register and place.
    Shared(Arc<Texture>),
}

pub(crate) struct TextureRemapGuard<'a> {
    submissions: MutexGuard<'a, Option<Submissions>>,
    failed: &'a AtomicI32,
}

impl Texture {
    /// The texture's page buffer, made now if it was deferred to first use.
    pub(crate) fn queue_mapping(&self) -> Option<&Arc<crate::commands::page_mapping::BufferMapping>> {
        self.queue_mapping.get()?.buffer.get()
    }

    /// Whether the texture has a page buffer or gets one on first use,
    /// without making it: for callers holding the page-mapping state lock.
    pub(crate) fn has_queue_backing(&self) -> bool {
        self.queue_mapping.get().is_some_and(|backing| backing.buffer.planned())
    }

    /// Where the texture's first page lies in its queue backing, which a
    /// window can share with other textures.
    pub(crate) fn queue_offset(&self) -> u64 {
        self.queue_mapping.get().map_or(0, |backing| backing.offset)
    }

    /// Stable sparse resource holding the texture's Xbox-layout bytes. Its
    /// start address is the texture's guest address rounded down to 64 KiB.
    pub(crate) fn queue_backing(&self) -> Option<&ID3D12Resource> {
        self.queue_mapping().map(|mapping| mapping.native())
    }
}

/// The host stages an image before submitting the list. GPU gates or a still
/// pending writer through another VA can change the bytes after that point.
pub(super) fn can_stage(
    submissions: &Submissions,
    texture: &Texture,
    label_wait: bool,
    queue_retired: impl FnOnce() -> Result<bool>,
) -> Result<()> {
    if label_wait || !queue_retired()? || !gpu_writes::completed() {
        let backing = match texture.queue_mapping.get() {
            None => "none",
            Some(backing) if backing.buffer.planned() => "planned",
            Some(_) => "failed",
        };
        crate::diagnostics::recording_error(format_args!(
            "remapped texture at {:#x} format={} layout={:#x} needs queue-ordered upload \
             (label wait {label_wait}, page buffer {backing}, reservation {:#x}, size {:#x})",
            texture.address,
            texture.desc.Format.0,
            texture.desc.Layout.0,
            crate::device::gpu_reservation(texture.address, texture.size),
            texture.size
        ));
        return Err(E_NOTIMPL.into());
    }
    for write in &submissions.writes {
        fence_reached(&write.published, write.tick)?;
    }
    Ok(())
}

impl TextureRemapGuard<'_> {
    pub(crate) fn can_remap(&self, texture: &Texture) -> Result<()> {
        HRESULT(self.failed.load(Ordering::Acquire)).ok()?;
        if texture.deferred.load(Ordering::Acquire) {
            return Err(E_NOTIMPL.into());
        }
        if let Some(submissions) = self.submissions.as_ref() {
            if let Some(error) = submissions.transfer.failed {
                error.ok()?;
            }
            let order = lock(&texture.order);
            fence_reached(&submissions.transfer.fence, order.uploaded)?;
            for (fence, tick) in &order.readers {
                fence_reached(fence, *tick)?;
            }
            // A writer at a different guest VA can publish to the same physical page.
            for write in &submissions.writes {
                fence_reached(&write.published, write.tick)?;
            }
        }
        Ok(())
    }
}

impl Placements {
    /// The texture at `address` with `desc`, or a new one to register and
    /// place, made with no lock held. ProjectScarlett makes hundreds of
    /// textures a second on several descriptor threads; making each native
    /// image under the submissions lock queued them behind one another and
    /// behind submission preparation.
    pub(super) fn prepare_texture(
        &self,
        device: &ID3D12Device,
        address: u64,
        desc: &D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> Result<Prepared> {
        super::admissible(desc, initial, clear)?;
        if let Some(found) = Self::find_texture(&lock(&self.memory.images.map), address, desc) {
            return Ok(Prepared::Found(found));
        }
        // Views of the same subresources at the same address share one native
        // image. The first view owns it; a later one points at it, keeping its
        // own description (which names its own format).
        let plan = Texture::plan(device, desc)?;
        let existing = lock(&self.memory.images.map).get(&address).and_then(|aliases| {
            aliases
                .iter()
                .filter_map(|alias| alias.texture.upgrade())
                .find(|alias| alias.size == plan.size && super::same_mips(&alias.mips, &plan.mips))
        });
        let Some(existing) = existing else {
            return Texture::from_plan(device, &self.memory.images, address, desc, clear, plan).map(Prepared::New);
        };
        match Texture::shared(&self.memory.images, address, desc, plan, &existing) {
            Ok(texture) => Ok(Prepared::Shared(texture)),
            // A view that shares nothing with the existing image degrades to
            // its own memory rather than failing the title.
            Err(error) => {
                crate::diagnostics::log(&format!("placed texture view not shared: {error}"));
                Texture::new(device, &self.memory.images, address, desc, clear).map(Prepared::New)
            }
        }
    }

    pub(crate) fn lock_texture_remaps(&self) -> TextureRemapGuard<'_> {
        TextureRemapGuard { submissions: lock(&self.memory.submissions), failed: &self.memory.failed }
    }

    pub(in crate::device) fn mapped_texture(
        &self,
        device: &Device,
        address: u64,
        desc: &D3D12_RESOURCE_DESC,
        initial: D3D12_RESOURCE_STATES,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> Result<Arc<Texture>> {
        let (texture, shared) = match self.prepare_texture(&device.native, address, desc, initial, clear)? {
            // Registering a found texture checks its reservation is unchanged.
            Prepared::Found(texture) => {
                device.state.gpu_mappings.register_texture(device, &texture)?;
                return Ok(texture);
            }
            Prepared::New(texture) => (texture, false),
            Prepared::Shared(texture) => (texture, true),
        };
        // A cache flush finds textures in the image map, so the backing is
        // registered first.
        device.state.gpu_mappings.register_texture(device, &texture)?;
        let texture = self.place(&device.native, texture, shared);
        Ok(texture)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/page_remap.rs"]
mod tests;
