//! The Xbox sizing call takes the same 24-byte inputs and three 64-bit sizes as DXR.
use super::Device;
use windows::Win32::Graphics::{
    Direct3D12::*,
    Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT},
};
use windows::core::Interface;

const XBOX_MESHLET_INDEX_FORMAT: u32 = 53;

/// Rewrite console-only geometry formats into the host formats used when
/// building, so prebuild sizing matches the translated build.
pub(super) fn normalize_prebuild_geometry(geometry: &mut D3D12_RAYTRACING_GEOMETRY_DESC) -> bool {
    if geometry.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        return false;
    }
    // SAFETY: the Type check above guarantees the Triangles union field is active.
    let triangles = unsafe { &mut geometry.Anonymous.Triangles };
    let mut changed = false;
    if triangles.IndexFormat.0.cast_unsigned() == XBOX_MESHLET_INDEX_FORMAT {
        triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        triangles.VertexCount = triangles.VertexCount.min(1 << 16);
        changed = true;
    }
    if triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT && triangles.VertexCount != 0 {
        triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        triangles.VertexBuffer.StrideInBytes = 12;
        changed = true;
    }
    changed
}

/// # Safety
///
/// `inputs` must have passed `valid`: the geometry pointer for its layout non-null and each of its `NumDescs`
/// entries readable.
unsafe fn normalize_prebuild_inputs(
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> Option<(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, Vec<D3D12_RAYTRACING_GEOMETRY_DESC>)> {
    if inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL || inputs.NumDescs == 0 {
        return None;
    }
    let n = inputs.NumDescs as usize;
    let mut descs = Vec::with_capacity(n);
    let mut any_changed = false;
    for i in 0..n {
        // SAFETY: `valid` passed `inputs` first (`# Safety`): the geometry pointer for its layout is non-null
        // and each of the `n` entries readable.
        let mut geo = unsafe {
            if inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
                *inputs.Anonymous.pGeometryDescs.add(i)
            } else {
                **inputs.Anonymous.ppGeometryDescs.add(i)
            }
        };
        any_changed |= normalize_prebuild_geometry(&mut geo);
        descs.push(geo);
    }
    if !any_changed {
        return None;
    }
    let mut normalized = *inputs;
    normalized.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    normalized.Anonymous.pGeometryDescs = descs.as_ptr();
    Some((normalized, descs))
}

const _: () = assert!(
    size_of::<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS>() == 24
        && size_of::<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO>() == 24
);

/// The caller supplies NumDescs readable geometry descriptors or pointers for a BLAS.
/// A prebuild query can omit the eventual GPU buffers.
///
/// # Safety
///
/// `inputs`' geometry pointers must each be null or valid for `NumDescs` entries.
pub(crate) unsafe fn valid(inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> bool {
    let n = inputs.NumDescs as usize;
    if !matches!(inputs.DescsLayout, D3D12_ELEMENTS_LAYOUT_ARRAY | D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS) {
        return false;
    }
    match inputs.Type {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL => true,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL => {
            let supported = |geometry: &D3D12_RAYTRACING_GEOMETRY_DESC| {
                matches!(
                    geometry.Type,
                    D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES
                        | D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS
                )
            };
            if n == 0 {
                return true;
            }
            if inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
                // SAFETY: the union is read as the array variant, which `DescsLayout` names.
                let ptr = unsafe { inputs.Anonymous.pGeometryDescs };
                !ptr.is_null()
                    // SAFETY: `ptr` is non-null and holds `n` geometry descriptions (the proxy contract).
                    && unsafe { core::slice::from_raw_parts(ptr, n) }
                        .iter()
                        .all(supported)
            } else {
                // SAFETY: the union is read as the pointer-array variant, which `DescsLayout` names.
                let ptr = unsafe { inputs.Anonymous.ppGeometryDescs };
                !ptr.is_null()
                    // SAFETY: `ptr` is non-null and holds `n` geometry pointers (the proxy contract).
                    && unsafe { core::slice::from_raw_parts(ptr, n) }
                        .iter()
                        // SAFETY: each pointer is null or one geometry description (the proxy contract).
                        .all(|p| unsafe { p.as_ref() }.is_some_and(supported))
            }
        }
        _ => false,
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn prebuild(
    device: &Device,
    inputs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    out: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) {
    // SAFETY: `out` is null or writable for one result (the proxy contract).
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    *out = Default::default();
    // SAFETY: `inputs` is null or the title's build inputs (the proxy contract).
    if let Some(inputs) = unsafe { inputs.as_ref() }
        // SAFETY: `inputs` is the title's build inputs, whose pointers are null or valid (the proxy
        // contract), as `valid` requires.
        && unsafe { valid(inputs) }
        && let Ok(host) = device.native.cast::<ID3D12Device5>()
    {
        // SAFETY: `valid` just passed `inputs`, as `normalize_prebuild_inputs` requires.
        if let Some((normalized, _descs)) = unsafe { normalize_prebuild_inputs(inputs) } {
            // SAFETY: `normalized` points at descriptions `_descs` keeps alive, and `out` is writable.
            unsafe { host.GetRaytracingAccelerationStructurePrebuildInfo(&normalized, out) };
        } else {
            // SAFETY: `valid` passed the title's inputs, and `out` is writable.
            unsafe { host.GetRaytracingAccelerationStructurePrebuildInfo(inputs, out) };
        }
    }
}

#[cfg(test)]
#[path = "../tests/device/ray_build.rs"]
mod tests;
