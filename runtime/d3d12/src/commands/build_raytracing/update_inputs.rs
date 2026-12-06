//! What an acceleration structure update must keep from the build it
//! updates.
//!
//! An update must describe its geometry as the structure's last build did:
//! the same geometries, and for triangles the same vertex count (Vulkan's
//! `maxVertex`, VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03764). The
//! console's builder ignores a title's vertex count and reads whichever
//! vertex an index names, so a host build is given at least as many vertices
//! as the indices read when it is recorded name (`guest_addresses`). That
//! read can differ from one recording to the next, so an update can name
//! other counts than its structure was built with.
//!
//! The counts each full build was given are kept under the structure's
//! address and passed on by copies. An update whose indices fit them is
//! given the same counts; any other, or one whose structure's counts are
//! unknown, is recorded as a full build of the same inputs.
use std::collections::BTreeMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;

/// Vertex counts (AABB counts for procedural geometry) of each structure's
/// last full build, by the structure's address in the title's view.
static BUILT: Mutex<BTreeMap<u64, Vec<u32>>> = Mutex::new(BTreeMap::new());

fn built_map() -> std::sync::MutexGuard<'static, BTreeMap<u64, Vec<u32>>> {
    BUILT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The counts the structure at `address` was last built with.
pub(super) fn built(address: u64) -> Option<Vec<u32>> {
    built_map().get(&address).cloned()
}

/// A build of the structure at `address` was recorded with `counts`.
pub(super) fn record(address: u64, counts: Vec<u32>) {
    built_map().insert(address, counts);
}

/// A copy of the structure at `source` was recorded into `destination`.
pub(crate) fn copied(source: u64, destination: u64) {
    let mut map = built_map();
    match map.get(&source).cloned() {
        Some(counts) => map.insert(destination, counts),
        None => map.remove(&destination),
    };
}

/// The structure at `address` was replaced by one whose counts are unknown.
pub(crate) fn forget(address: u64) {
    built_map().remove(&address);
}

/// The count of each geometry description: vertices for triangles, boxes
/// for procedural geometry.
pub(super) fn counts(geometry: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> Vec<u32> {
    geometry
        .iter()
        .map(|desc| {
            if desc.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: the discriminant selects Triangles.
                unsafe { desc.Anonymous.Triangles }.VertexCount
            } else {
                // SAFETY: the discriminant selects AABBs.
                u32::try_from(unsafe { desc.Anonymous.AABBs }.AABBCount).unwrap_or(u32::MAX)
            }
        })
        .collect()
}

/// Whether an update given the counts `now` keeps those its structure was
/// `built` with. `now` was raised to `built` where its indices fit, so any
/// other count means the update cannot keep the build's.
pub(super) fn keeps(built: Option<&[u32]>, now: &[u32]) -> bool {
    built.is_some_and(|built| built == now)
}

#[cfg(test)]
#[path = "../../tests/commands/update_inputs.rs"]
mod tests;
