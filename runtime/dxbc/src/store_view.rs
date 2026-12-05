//! A compute image store whose component type comes from a static UAV descriptor.
//! The provider adds a private part to the compiler input after resolving that descriptor.
use crate::{Dxbc, fssm, image_writes, rdna2, xdat};

/// The numeric class of a single-component texture view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Component {
    /// Unsigned integer.
    Uint,
    /// Floating point (including normalized views).
    Float,
    /// Signed integer.
    Sint,
}

/// Both addresses of the same view, in the bound descriptor table and the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// Guest root parameter.
    pub table: u32,
    /// Descriptor index relative to the table base.
    pub offset: u32,
    /// Shader UAV register.
    pub register: u32,
    /// Shader register space.
    pub space: u32,
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

pub(crate) fn static_descriptor(root: &[u8], table: u32, offset: u32, kind: u32) -> Option<(u32, u32)> {
    if word(root, 0)? != 2 || table >= word(root, 4)? {
        return None;
    }
    let param = word(root, 8)? as usize + table as usize * 12;
    if word(root, param)? != 0 || word(root, param + 4)? != 0 {
        return None;
    }
    let description = word(root, param + 8)? as usize;
    let count = word(root, description)? as usize;
    let at = word(root, description + 4)? as usize;
    let ranges = root.get(at..)?.get(..count.checked_mul(24)?)?;
    let mut end = 0u64;
    let mut binding = None;
    for row in ranges.chunks_exact(24) {
        let explicit = word(row, 20)?;
        let start = if explicit == u32::MAX { end } else { u64::from(explicit) };
        end = start.checked_add(u64::from(word(row, 4)?))?;
        if (start..end).contains(&u64::from(offset)) {
            if binding.is_some() || word(row, 0)? != kind || word(row, 16)? & 1 != 0 {
                return None;
            }
            let index = u32::try_from(u64::from(offset) - start).ok()?;
            binding = Some((word(row, 8)?.checked_add(index)?, word(row, 12)?));
        }
    }
    binding
}

/// Identify a single statically bound 3D texture with 32-bit stores that write red.
/// The runtime specializes only single-component views, where other channels are discarded.
/// Loads, atomics and indexed descriptors require different lowering.
#[must_use]
pub fn binding(shader: &[u8], root: &[u8]) -> Option<Binding> {
    let c = Dxbc::parse(shader).ok()?;
    let part = |name| {
        let p = c.chunk(name)?;
        shader.get(p.offset..p.offset + p.size)
    };
    let psv = part(b"PSV0")?;
    let table = psv.get(4 + word(psv, 0)? as usize..)?;
    let count = word(table, 0)? as usize;
    let stride = word(table, 4)? as usize;
    if stride < 24 {
        return None;
    }
    let rows = table.get(8..)?.get(..count.checked_mul(stride)?)?;
    let mut textures = rows.chunks_exact(stride).filter(|r| word(r, 0) == Some(6) && word(r, 16) == Some(4));
    let row = textures.next()?;
    if textures.next().is_some() || word(row, 8)? != word(row, 12)? || part(b"RTS0")? != root {
        return None;
    }
    let dxil = part(b"DXIL")?;
    if word(dxil, 0)? >> 16 != 5 {
        return None;
    }
    let slots = image_writes::table_image_writes(shader)?;
    let &[(table, offset)] = slots.as_slice() else { return None };
    let (register, space) = static_descriptor(root, table, offset, 1)?;
    if (word(row, 8)?, word(row, 4)?) != (register, space) {
        return None;
    }
    for native in xdat::programs(dxil.get(24..)?).ok()? {
        let isa = fssm::decode(&native).ok()?.isa;
        for op in rdna2::instructions(&isa).filter(|op| op.enc == rdna2::Enc::Mimg) {
            if op.mnemonic != "image_store" || op.aux.imm != 2 || op.aux.mask & 1 == 0 || op.raw.get(1)? >> 31 != 0 {
                return None;
            }
        }
    }
    Some(Binding { table, offset, register, space })
}

const TAG: &[u8; 4] = b"TBVF";

/// Make a compiler request with its own cache key for the selected component class.
#[must_use]
pub fn request(shader: &[u8], binding: Binding, component: Component) -> Option<Vec<u8>> {
    let component: u32 = match component {
        Component::Uint => 1,
        Component::Float => 2,
        Component::Sint => 3,
    };
    let mut payload = Vec::with_capacity(12);
    for v in [binding.register, binding.space, component] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    crate::container::append_part(shader, TAG, &payload)
}

/// Read the register, space and numeric type supplied by the provider.
///
/// # Errors
///
/// Refuses a duplicate or malformed view part. Other input formats carry no view request.
pub fn requested(shader: &[u8]) -> Result<Option<(u32, u32, Component)>, &'static str> {
    let Ok(container) = Dxbc::parse(shader) else { return Ok(None) };
    let mut parts = container.chunks.iter().filter(|p| &p.fourcc == TAG);
    let Some(p) = parts.next() else { return Ok(None) };
    if p.size != 12 || parts.next().is_some() {
        return Err("expected one 12-byte store view part");
    }
    let mut payload = &shader[p.offset..p.offset + p.size];
    let register = crate::container::word(&mut payload)?;
    let space = crate::container::word(&mut payload)?;
    let component = match crate::container::word(&mut payload)? {
        1 => Component::Uint,
        2 => Component::Float,
        3 => Component::Sint,
        _ => return Err("unknown store view component"),
    };
    Ok(Some((register, space, component)))
}

#[cfg(test)]
#[path = "tests/store_view.rs"]
mod tests;
