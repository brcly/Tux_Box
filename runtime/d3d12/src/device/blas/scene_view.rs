//! Associate a shader-visible scene view with the exact guest AS pool and suballocation.
use super::{Buffer, Buffers, Kind, guest, lock};
use crate::device::Resource;
use std::sync::{Arc, Weak};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_FORMAT_R32_TYPELESS};
use windows::core::{IUnknown, Result};

#[derive(Clone)]
pub(crate) struct SceneView {
    owner: Weak<Buffer>,
    address: u64,
}

impl PartialEq for SceneView {
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address && self.owner.ptr_eq(&other.owner)
    }
}

impl SceneView {
    fn pool(&self, registry: &Buffers) -> Result<Arc<Buffer>> {
        let pool = self.owner.upgrade().ok_or(E_INVALIDARG)?;
        // A recycled or ambiguous address cannot resurrect the recorded view.
        let current = registry.find(self.address, Kind::Structure)?;
        if !Arc::ptr_eq(&current, &pool) {
            return Err(E_NOTIMPL.into());
        }
        Ok(pool)
    }

    /// Storage chosen while recording; the command allocator retains it.
    /// The controlling TuxBox device must own the view and command list.
    ///
    /// # Safety
    ///
    /// `owner` must be the controlling guest device that owns the view and command list.
    pub(crate) unsafe fn resolve(&self, owner: &IUnknown) -> Result<(ID3D12Resource, u64)> {
        // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
        let registry = &unsafe { guest(owner) }.state.blas;
        let pool = self.pool(registry)?;
        resolve_backing(&pool, self.address)
    }

    fn submission_address(&self, registry: &Buffers) -> Result<u64> {
        self.pool(registry)?;
        // A later recording may already have grown targets. Only queue-ordered
        // SceneCommand publications decide what the scene names at submission.
        Ok(lock(&registry.mappings).addresses.get(&self.address).copied().unwrap_or(self.address))
    }

    /// The controlling TuxBox device must own this view and command list.
    ///
    /// # Safety
    ///
    /// `owner` must be the controlling guest device that owns the view and command list.
    pub(crate) unsafe fn submitted_address(&self, owner: &IUnknown) -> Result<u64> {
        // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
        self.submission_address(&unsafe { guest(owner) }.state.blas)
    }
}

impl Buffers {
    pub(in crate::device) fn scene_view(
        &self,
        resource: Option<&Resource>,
        desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    ) -> Option<SceneView> {
        let desc = desc?;
        let (owner, address) = match desc.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER if desc.Format == DXGI_FORMAT_R32_TYPELESS => {
                let buffer = &resource?.state.blas_buffer.as_ref()?.buffer;
                if buffer.kind != Kind::Structure {
                    return None;
                }
                // SAFETY: ViewDimension selects the Buffer arm.
                let view = unsafe { desc.Anonymous.Buffer };
                if view.Flags != D3D12_BUFFER_SRV_FLAG_RAW || view.StructureByteStride != 0 {
                    return None;
                }
                let start = view.FirstElement.checked_mul(4)?;
                let end = start.checked_add(u64::from(view.NumElements) * 4)?;
                if view.NumElements == 0 || end > buffer.bytes {
                    return None;
                }
                (Arc::downgrade(buffer), buffer.start.checked_add(start)?)
            }
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE if resource.is_none() => {
                // SAFETY: the AS arm supplies an address instead of a resource argument.
                let address = unsafe { desc.Anonymous.RaytracingAccelerationStructure.Location };
                (Arc::downgrade(&self.structure_pool(address).ok()?), address)
            }
            _ => return None,
        };
        if !address.is_multiple_of(u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT)) {
            return None;
        }
        Some(SceneView { owner, address })
    }
}

/// Return the logical scene named by a descriptor, including its pool identity.
///
/// # Safety
/// The owner must be the live controlling TuxBox device for this descriptor.
pub(crate) unsafe fn inline_scene(owner: &IUnknown, cpu: D3D12_CPU_DESCRIPTOR_HANDLE) -> Result<SceneView> {
    // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
    let registry = &unsafe { guest(owner) }.state.blas;
    let view = registry.views.lookup(cpu.ptr).ok_or(E_INVALIDARG)?;
    view.pool(registry)?;
    Ok(view)
}

/// The address of the title structure the view at `cpu` names.
///
/// # Safety
/// The owner must be the live controlling TuxBox device for this descriptor.
pub(crate) unsafe fn scene_view_address(owner: &IUnknown, cpu: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u64> {
    // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
    unsafe { guest(owner) }.state.blas.views.lookup(cpu.ptr).map(|view| view.address)
}

/// Resolve a guest root SRV whose value is the scene address itself.
///
/// # Safety
/// The controlling TuxBox device must own the command list setting this root SRV.
pub(crate) unsafe fn inline_scene_address(owner: &IUnknown, address: u64) -> Result<SceneView> {
    if address == 0 || !address.is_multiple_of(u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT)) {
        return Err(E_INVALIDARG.into());
    }
    // SAFETY: `owner` is the controlling guest device (`# Safety`), as `guest` requires.
    let pool = unsafe { guest(owner) }.state.blas.structure_pool(address)?;
    Ok(SceneView { owner: Arc::downgrade(&pool), address })
}

#[cfg(test)]
#[path = "../../tests/device/blas/scene_view.rs"]
mod tests;

fn resolve_backing(pool: &Buffer, address: u64) -> Result<(ID3D12Resource, u64)> {
    let mut targets = lock(&pool.targets);
    let Some(native) = &pool.native else {
        // Guest memory holds a scene only once one was built there.
        let backing = targets.get(&address).and_then(Clone::clone).ok_or(E_INVALIDARG)?;
        // SAFETY: the resource is live; the call only reads its address.
        return Ok((backing.clone(), unsafe { backing.GetGPUVirtualAddress() }));
    };
    // A list may execute again. The native VA captured in a root descriptor
    // must remain stable, including if a later AS copy would need larger storage.
    match targets.entry(address).or_insert(None) {
        // SAFETY: the resource is live; the call only reads its address.
        Some(backing) => Ok((backing.clone(), unsafe { backing.GetGPUVirtualAddress() })),
        None => Ok((native.clone(), address)),
    }
}
