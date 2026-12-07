//! On a GPU with memory of its own, a scatter's detile kernel writes a
//! buffer in card memory, and the bytes it wrote reach the pages as a few
//! contiguous copies.
//!
//! The pages are a buffer over the title's memory, which is system memory.
//! Written there directly, the kernel stores one 32-bit word at a time at
//! scattered addresses across the bus, and a scatter of a large image takes
//! the GPU far longer than its bytes need. Staged, the kernel's stores land
//! in card memory, and a copy per run of adjacent written bytes moves them
//! over the bus in bulk.
//!
//! The pages end up with the same bytes:
//! - the kernel is the same, with the staging buffer as its target and a
//!   page base of 0, so a word it would store at `page base + offset` in the
//!   pages lands at `offset` in staging;
//! - the copies move exactly the bytes the kernel's runs cover
//!   (`Table::written`): never a byte the scatter does not write, such as
//!   another image beside it on a shared page or the padding between rows,
//!   so nothing is read from the pages first;
//! - the copies are recorded where the kernel was, in the same list, so the
//!   batch's fences order them against every later use of the pages as
//!   before. A texture's mips already pass through scratch one at a time;
//!   staging is reused the same way, and the state changes between a mip's
//!   kernel (unordered access), its copies (copy source) and the next mip's
//!   kernel order each reuse.
//!
//! Staging is one buffer per queue (`QueueScratch`), grown like scratch to
//! the largest span a mip covers in page order. On a GPU whose memory is
//! the system's (`host_profile::unified_memory`) the tables carry no
//! ranges, and scatters write the pages directly as before. Gathers and the
//! mips that move by copy commands are unchanged.
use super::detile::{self, Kernel, Table};
use super::{QueueScratch, States};
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Result;

/// Whether this mip's scatter stages through card memory.
pub(super) fn applies(table: &Table) -> bool {
    !table.written.is_empty()
}

/// Scatters one mip through the queue's staging buffer: the kernel into
/// staging, then a copy per written range into `pages` at the kernel's page
/// base. Returns the staging buffer, which the recording must keep.
pub(super) fn scatter_mip(
    list: &ID3D12GraphicsCommandList,
    states: &mut States,
    (device, scratch): (&ID3D12Device, &QueueScratch),
    kernel_table: &(Kernel, Arc<Table>),
    (pages, plane, mip): (&ID3D12Resource, u64, u64),
    footprint: (&ID3D12Resource, u64, u32),
) -> Result<ID3D12Resource> {
    let written = &kernel_table.1.written;
    let span = written.last().map_or(0, |range| range.end);
    let staging = scratch.staging_at_least(device, span)?;
    let base = detile::page_base(&kernel_table.1, plane, mip)?;
    states.to(list, &staging, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    detile::record_staged(list, kernel_table, &staging, footprint)?;
    states.to(list, &staging, D3D12_RESOURCE_STATE_COPY_SOURCE);
    states.to(list, pages, D3D12_RESOURCE_STATE_COPY_DEST);
    for range in written {
        // SAFETY: both buffers are live and held by the recording; the range
        // lies inside the mip's page-order bytes (`Table::written`), which
        // the pages hold from the page base and staging, at least `span`
        // long, from 0.
        unsafe { list.CopyBufferRegion(pages, base + range.start, &staging, range.start, range.end - range.start) };
    }
    Ok(staging)
}
