//! Bound element sizes for compute programs that read a dword by element index.
use crate::{Dxbc, compute_table, fssm, rdna2, store_view::static_descriptor, xdat};

const TAG: &[u8; 4] = b"TBSS";

/// A structured SRV with matching root, native and PSV bindings.
pub struct Binding {
    /// Root descriptor table.
    pub table: u32,
    /// Descriptor offset in the table.
    pub slot: u32,
    /// Row in the native used-resource table.
    pub row: u32,
    /// Originally declared element size in bytes.
    pub stride: u32,
}

fn word(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*data.get(offset..)?.first_chunk()?))
}

fn valid_stride(stride: u32) -> bool {
    (4..=2048).contains(&stride) && stride.is_multiple_of(4)
}

/// Identify descriptor-static compute SRVs whose loads need only the first word of each element.
#[must_use]
pub fn bindings(shader: &[u8], root: &[u8]) -> Option<Vec<Binding>> {
    let c = Dxbc::parse(shader).ok()?;
    let part = |name| {
        let p = c.chunk(name)?;
        shader.get(p.offset..p.offset + p.size)
    };
    if part(b"RTS0")? != root || word(root, 20)? & 0x400 != 0 {
        return None;
    }
    let psv = part(b"PSV0")?;
    let table = psv.get(4 + word(psv, 0)? as usize..)?;
    let size = word(table, 4)? as usize;
    if size < 16 {
        return None;
    }
    let rows = table.get(8..)?.get(..size.checked_mul(word(table, 0)? as usize)?)?;
    if !rows.chunks_exact(size).any(|r| word(r, 0) == Some(5)) {
        return None;
    }
    let dxil = part(b"DXIL")?;
    if word(dxil, 0)? >> 16 != 5 {
        return None;
    }
    let programs = xdat::programs(dxil.get(24..)?).ok()?;
    let [program] = programs.as_slice() else { return None };
    let isa = fssm::decode(program).ok()?.isa;
    let mut indexed_read = false;
    for op in rdna2::instructions(&isa) {
        if !op.is_complete() {
            return None;
        }
        if op.enc == rdna2::Enc::Mtbuf {
            return None;
        }
        if op.enc == rdna2::Enc::Mubuf && op.mnemonic.contains("load") {
            // IDXEN, no immediate or vector byte offset, scalar offset constant zero.
            if op.mnemonic != "buffer_load_dword" || op.raw[0] & 0x3fff != 0x2000 || op.raw[1] >> 24 != 0x80 {
                return None;
            }
            indexed_read = true;
        }
    }
    if !indexed_read {
        return None;
    }
    let mut bindings = Vec::new();
    for (i, [class, offset, register, stride, location]) in compute_table::records(program)?.enumerate() {
        if class != 0x300 || location & 0xff != 4 || offset % 8 != 0 || !valid_stride(stride) {
            continue;
        }
        let table = location >> 16;
        let slot = offset / 8;
        let Some((reg, space)) = static_descriptor(root, table, slot, 0) else { continue };
        if (location >> 8) & 0xff != 4 + table
            || reg != register
            || !compute_table::user_data_records(program)?.any(|[class, base, count, first, user]| {
                class == 3
                    && user == location >> 8
                    && base.is_multiple_of(8)
                    && base <= offset
                    && count == 1
                    && static_descriptor(root, table, base / 8, 0) == Some((first, space))
            })
        {
            continue;
        }
        let mut matching = rows.chunks_exact(size).filter(|r| {
            word(r, 0) == Some(5) && word(r, 4) == Some(space) && word(r, 8) == Some(reg) && word(r, 12) == Some(reg)
        });
        if matching.next().is_none() || matching.next().is_some() {
            continue;
        }
        if bindings.iter().any(|b: &Binding| (b.table, b.slot) == (table, slot)) {
            return None;
        }
        bindings.push(Binding { table, slot, row: u32::try_from(i).ok()?, stride });
    }
    Some(bindings)
}

/// Make a distinct compiler input for the selected native resource rows and byte strides.
#[must_use]
pub fn request(shader: &[u8], strides: &[(u32, u32)]) -> Option<Vec<u8>> {
    let mut payload = Vec::new();
    for &(row, stride) in strides {
        payload.extend_from_slice(&row.to_le_bytes());
        payload.extend_from_slice(&stride.to_le_bytes());
    }
    crate::container::append_part(shader, TAG, &payload)
}

/// Apply the dispatch layout to the compiler's private copy of the native binding table.
///
/// # Errors
///
/// Returns an error for duplicate parts, unknown rows, or invalid element sizes.
pub fn apply(shader: &[u8], program: &mut [u8]) -> Result<(), &'static str> {
    let Ok(c) = Dxbc::parse(shader) else { return Ok(()) };
    let mut parts = c.chunks.iter().filter(|p| &p.fourcc == TAG);
    let Some(p) = parts.next() else { return Ok(()) };
    if parts.next().is_some() || p.size == 0 || !p.size.is_multiple_of(8) {
        return Err("invalid bound stride part");
    }
    let root = c.chunk(b"RTS0").ok_or("missing structured SRV root")?;
    let allowed = bindings(shader, &shader[root.offset..root.offset + root.size]).ok_or("unsupported bound strides")?;
    let table = usize::try_from(u64::from_le_bytes(
        *program.get(0xf0..).and_then(|v| v.first_chunk()).ok_or("missing binding table")?,
    ))
    .map_err(|_| "invalid binding table")?;
    let mut updates = Vec::new();
    let mut prev = None;
    for record in shader[p.offset..p.offset + p.size].chunks_exact(8) {
        let row = word(record, 0).ok_or("missing row")?;
        let stride = word(record, 4).ok_or("missing stride")?;
        if prev.is_some_and(|r| r >= row) || !valid_stride(stride) || !allowed.iter().any(|b| b.row == row) {
            return Err("unknown, unordered or invalid structured SRV stride");
        }
        prev = Some(row);
        // Native table offsets start after the 16-byte FSSM header.
        // Each five-word row stores the element size in its fourth word.
        let at = table.checked_add(16 + row as usize * 20 + 12).ok_or("invalid stride offset")?;
        let range = at..at.checked_add(4).ok_or("invalid stride offset")?;
        program.get(range.clone()).ok_or("truncated stride")?;
        updates.push((range, stride));
    }
    for (range, stride) in updates {
        program[range].copy_from_slice(&stride.to_le_bytes());
    }
    Ok(())
}
