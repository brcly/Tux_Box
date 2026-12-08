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

pub(crate) struct TextureRemapGuard<'a> {
    submissions: MutexGuard<'a, Option<Submissions>>,
    failed: &'a AtomicI32,
}

impl Texture {
    pub(crate) fn queue_mapping(&self) -> Option<&Arc<crate::commands::page_mapping::BufferMapping>> {
        self.queue_mapping.get()?.buffer.as_ref()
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
        crate::diagnostics::recording_error(format_args!(
            "remapped texture at {:#x} format={} layout={:#x} needs queue-ordered upload",
            texture.address, texture.desc.Format.0, texture.desc.Layout.0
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
        // Cache flushes can discover the image as soon as texture() inserts it.
        // Hold off submission preparation until its GPU backing is registered.
        let guard = self.lock_texture_remaps();
        let texture = self.texture(&device.native, address, desc, initial, clear)?;
        device.state.gpu_mappings.register_texture(device, &texture, &guard)?;
        Ok(texture)
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/page_remap.rs"]
mod tests;
