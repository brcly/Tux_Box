//! The triangles a bottom-level build names, read on the CPU.
//!
//! A packed console structure holds no positions: expanding it
//! (`packed_structure::unpack`) takes triangle `p` of geometry `g`, counted
//! as the build's descriptions and each geometry's indices list them. This
//! reads those triangles from title memory the way the console's builder
//! does: indices of either standard width or in the meshlet coding
//! (`meshlet_indices`), positions as three floats or as packed records
//! (`packed_positions`), and the geometry's 3x4 transform when it names one.
use super::packed_structure::Triangle;
use super::{meshlet_indices, packed_positions};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

/// Larger buffers are refused rather than read.
const LIMIT: usize = 64 << 20;

/// One geometry of a build.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Geometry {
    pub(super) positions: Vec<[f32; 3]>,
    /// None when every three positions are a triangle.
    pub(super) indices: Option<Vec<u32>>,
    /// Three rows of four, applied to each position.
    pub(super) transform: Option<[f32; 12]>,
}

impl Geometry {
    /// How many triangles the geometry holds.
    pub(super) fn triangles(&self) -> usize {
        self.indices.as_ref().map_or(self.positions.len(), Vec::len) / 3
    }

    /// The corners of triangle `primitive` in index order, as the buffers
    /// hold them: before the transform.
    pub(super) fn corners(&self, primitive: u32) -> Option<Triangle> {
        let first = (primitive as usize).checked_mul(3)?;
        let mut corners = [[0f32; 3]; 3];
        for (corner, out) in corners.iter_mut().enumerate() {
            let vertex = match &self.indices {
                Some(indices) => *indices.get(first + corner)? as usize,
                None => first + corner,
            };
            *out = *self.positions.get(vertex)?;
        }
        Some(corners)
    }

    /// The corners of triangle `primitive` in index order, transformed.
    pub(super) fn triangle(&self, primitive: u32) -> Option<Triangle> {
        let corners = self.corners(primitive)?;
        Some(match &self.transform {
            Some(m) => corners.map(|[x, y, z]| {
                core::array::from_fn(|row| m[4 * row] * x + m[4 * row + 1] * y + m[4 * row + 2] * z + m[4 * row + 3])
            }),
            None => corners,
        })
    }
}

/// Triangle `primitive` of geometry `index`, before that geometry's
/// transform: what `packed_structure::unpack` takes, with `transform`.
pub(super) fn corners(geometry: &[Geometry], index: u32, primitive: u32) -> Option<Triangle> {
    geometry.get(index as usize)?.corners(primitive)
}

/// The transform geometry `index` names, if it names one.
pub(super) fn transform(geometry: &[Geometry], index: u32) -> Option<[f32; 12]> {
    geometry.get(index as usize)?.transform
}

/// Little-endian indices of `width` bytes.
pub(super) fn indices_from(bytes: &[u8], width: usize) -> Vec<u32> {
    bytes
        .chunks_exact(width)
        .map(|index| index.iter().rev().fold(0u32, |value, byte| value << 8 | u32::from(*byte)))
        .collect()
}

/// `count` positions of three floats, `stride` bytes apart.
pub(super) fn positions_from(bytes: &[u8], stride: usize, count: usize) -> Option<Vec<[f32; 3]>> {
    (0..count)
        .map(|vertex| {
            let record = bytes.get(vertex.checked_mul(stride)?..)?.get(..12)?;
            Some(core::array::from_fn(|axis| f32::from_le_bytes(core::array::from_fn(|byte| record[4 * axis + byte]))))
        })
        .collect()
}

/// A transform's twelve floats.
pub(super) fn transform_from(bytes: &[u8]) -> Option<[f32; 12]> {
    let bytes = bytes.get(..48)?;
    Some(core::array::from_fn(|at| f32::from_le_bytes(core::array::from_fn(|byte| bytes[4 * at + byte]))))
}

/// `bytes` of title memory at `address`, as its CPU sees them now.
pub(super) fn title(memory: &super::Buffers, address: u64, bytes: usize) -> Option<Vec<u8>> {
    if address == 0 || bytes > LIMIT {
        return None;
    }
    let mut out = vec![0u8; bytes];
    (bytes == 0 || memory.read_bytes(address, &mut out)).then_some(out)
}

/// The console structure at `address`, whole: its header gives its size.
/// None when it cannot be read or is larger than a buffer is read for.
pub(super) fn structure_at(memory: &super::Buffers, address: u64) -> Option<Vec<u8>> {
    let header = title(memory, address, 64)?;
    let nodes = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
    title(memory, address, nodes.checked_add(1)?.checked_mul(64)?)
}

/// One geometry's triangles.
pub(super) fn triangles_of(
    memory: &super::Buffers,
    triangles: &D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
) -> Result<Geometry, &'static str> {
    let width = match triangles.IndexFormat {
        DXGI_FORMAT_R16_UINT => 2,
        DXGI_FORMAT_R32_UINT => 4,
        _ => 0,
    };
    let indices = if triangles.IndexFormat == DXGI_FORMAT_UNKNOWN {
        None
    } else if triangles.IndexFormat.0.cast_unsigned() == meshlet_indices::FORMAT {
        let indices = meshlet_indices::at(memory, triangles.IndexBuffer, triangles.IndexCount)
            .ok_or("meshlet indices that do not decode")?;
        Some(indices)
    } else if width != 0 {
        let bytes = (triangles.IndexCount as usize).checked_mul(width).ok_or("too many indices")?;
        let bytes = title(memory, triangles.IndexBuffer, bytes).ok_or("indices that cannot be read")?;
        Some(indices_from(&bytes, width))
    } else {
        return Err("an index format that is not read");
    };
    // The console's builder reads whichever vertex an index names, whatever
    // the title's count says.
    let vertices = match &indices {
        Some(indices) => indices.iter().max().map_or(0, |last| last + 1),
        None => triangles.VertexCount,
    };
    let start = triangles.VertexBuffer.StartAddress;
    let positions = if vertices == 0 {
        Vec::new()
    } else if triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT {
        let stride = packed_positions::stride(triangles.VertexBuffer.StrideInBytes);
        packed_positions::at(memory, start, vertices, stride).ok_or("packed positions that do not decode")?
    } else if matches!(triangles.VertexFormat, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT) {
        let stride = usize::try_from(triangles.VertexBuffer.StrideInBytes)
            .ok()
            .filter(|stride| *stride >= 12)
            .ok_or("a vertex stride below a position")?;
        let span = (vertices as usize - 1)
            .checked_mul(stride)
            .and_then(|span| span.checked_add(12))
            .ok_or("too many vertices")?;
        let bytes = title(memory, start, span).ok_or("positions that cannot be read")?;
        positions_from(&bytes, stride, vertices as usize).ok_or("positions that cannot be read")?
    } else {
        return Err("a vertex format that is not read");
    };
    let transform = match triangles.Transform3x4 {
        0 => None,
        address => Some(
            title(memory, address, 48).as_deref().and_then(transform_from).ok_or("a transform that cannot be read")?,
        ),
    };
    Ok(Geometry { positions, indices, transform })
}

/// Geometry description `index` of a build's inputs.
///
/// # Safety
/// `inputs` passed `ray_build::valid` and its descriptions are live.
pub(super) unsafe fn description(
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    index: usize,
) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
    // SAFETY: the layout says which of the two arrays the title gave, and
    // `ray_build::valid` checked that it holds `index` (`# Safety`).
    unsafe {
        if inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
            Some(*inputs.Anonymous.pGeometryDescs.add(index))
        } else {
            (*inputs.Anonymous.ppGeometryDescs.add(index)).as_ref().copied()
        }
    }
}

/// Every geometry of a bottom-level build, as title memory holds it now.
///
/// # Safety
/// `inputs` passed `ray_build::valid` and its descriptions are live.
pub(super) unsafe fn read(
    memory: &super::Buffers,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> Result<Vec<Geometry>, &'static str> {
    let mut out = Vec::new();
    out.try_reserve_exact(inputs.NumDescs as usize).map_err(|_| "no memory for the geometry")?;
    for index in 0..inputs.NumDescs as usize {
        // SAFETY: as this function's.
        let geometry = unsafe { description(inputs, index) }.ok_or("a missing geometry description")?;
        if geometry.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            return Err("a geometry that is not triangles");
        }
        // SAFETY: the description's discriminant selects Triangles.
        out.push(triangles_of(memory, unsafe { &geometry.Anonymous.Triangles })?);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "../../tests/commands/title_geometry.rs"]
mod tests;
