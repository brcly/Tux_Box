//! Guest attributes which Win32 cannot represent. Windows still owns the
//! reservation lifetime, current commitment and CPU access to each page.
use std::{
    collections::BTreeMap,
    sync::{LazyLock, Mutex},
};
use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION};

pub(super) const TAG: u64 = 0xffffff00_00000000;
pub(super) const PAGES_64K: u32 = 0x2040_0000;
pub(super) const PAGES_2M: u32 = 0x2000_0000;

pub(super) fn page_bytes(bits: u32) -> usize {
    match bits {
        PAGES_2M => 2 << 20,
        PAGES_64K => 64 << 10,
        _ => 4096,
    }
}

pub(super) fn page_bits(bytes: usize) -> u32 {
    match bytes {
        0x200000 => PAGES_2M,
        0x10000 => PAGES_64K,
        _ => 0,
    }
}

pub(super) fn query_tag(flags: u64) -> u64 {
    let code = flags >> 40;
    if code == 0 {
        return 0;
    }
    let mut text = [0; 4];
    for (i, byte) in text.iter_mut().rev().enumerate() {
        let value = ((code >> (6 * i)) & 63) as u8;
        *byte = match value {
            0..=25 => b'a' + value,
            26..=51 => b'A' + (value - 26),
            52..=61 => b'0' + (value - 52),
            62 => b'$',
            _ => b'*',
        };
    }
    code | (u64::from(u32::from_le_bytes(text)) << 32)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Attributes {
    pub base: usize,
    pub reservation_end: Option<usize>,
    pub flags: u64,
    pub page: u32,
    pub allocation_protect: u32,
    pub host_allocation_protect: u32,
    pub protect: u32,
    pub watch: bool,
    pub aperture: bool,
}

type Regions = BTreeMap<usize, (usize, Attributes)>;
static REGIONS: LazyLock<Mutex<Regions>> = LazyLock::new(Default::default);

fn replace(regions: &mut Regions, start: usize, end: usize, value: Option<Attributes>) {
    // Split only intervals crossing an endpoint. This keeps commits into
    // long reservations proportional to the number of guest runs touched.
    for at in [start, end] {
        if let Some((&lo, &(hi, old))) = regions.range(..at).next_back()
            && hi > at
        {
            regions.insert(lo, (at, old));
            regions.insert(at, (hi, old));
        }
    }
    while let Some((&lo, _)) = regions.range(start..end).next() {
        regions.remove(&lo);
    }
    let Some(value) = value else { return };
    let mut lo = start;
    let mut hi = end;
    if let Some((&prev, &(prev_end, prev_value))) = regions.range(..start).next_back()
        && prev_end == start
        && prev_value == value
    {
        lo = prev;
        regions.remove(&prev);
    }
    if let Some(&(next_end, next_value)) = regions.get(&end)
        && next_value == value
    {
        hi = next_end;
        regions.remove(&end);
    }
    regions.insert(lo, (hi, value));
}

pub(super) fn record(start: usize, end: usize, value: Attributes) {
    replace(&mut REGIONS.lock().unwrap_or_else(|e| e.into_inner()), start, end, Some(value));
}

pub(super) fn forget(base: usize, bytes: usize) {
    if let Some(regions) = LazyLock::get(&REGIONS) {
        replace(&mut regions.lock().unwrap_or_else(|e| e.into_inner()), base, base + bytes, None);
    }
}

pub(super) fn lookup(address: usize, host: &MEMORY_BASIC_INFORMATION) -> Option<(usize, Attributes)> {
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if host.State == MEM_FREE {
        let base = host.BaseAddress.addr();
        replace(&mut regions, base, base + host.RegionSize, None);
        return None;
    }
    let (&start, &(end, mut attrs)) = regions.range(..=address).next_back()?;
    if end <= address {
        return None;
    }
    let live = if attrs.aperture {
        // A live aperture may be split into separately mapped host views.
        crate::physical_pages::is_live_aperture(address)
    } else {
        crate::title_memory::tracks_virtual(attrs.base)
            && host.AllocationBase.addr() == attrs.base
            && host.AllocationProtect == attrs.host_allocation_protect
            && attrs.reservation_end.is_none_or(|expected_end| {
                let queried_end = host.BaseAddress.addr() + host.RegionSize;
                queried_end == expected_end
                    || (queried_end < expected_end
                        && crate::shared_pages::region(expected_end - 1).is_ok_and(|tail| {
                            tail.AllocationBase.addr() == attrs.base
                                && tail.BaseAddress.addr() + tail.RegionSize == expected_end
                        }))
            })
    };
    if live {
        if host.State == MEM_RESERVE && attrs.flags & TAG != 0 {
            // An intervening VirtualFree(MEM_DECOMMIT) removes the commit tag.
            attrs.flags &= !TAG;
            replace(
                &mut regions,
                start.max(host.BaseAddress.addr()),
                end.min(host.BaseAddress.addr() + host.RegionSize),
                Some(attrs),
            );
        }
        return Some((end, attrs));
    }
    // VirtualFree is called directly by titles; retire a range once its
    // release is visible, before the address can acquire another meaning.
    regions.remove(&start);
    None
}
