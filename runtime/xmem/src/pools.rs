//! Xbox suballocation pools retain whole 4 MiB blocks for future allocations.
use core::{ffi::c_void, ptr};
use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};
use windows_sys::Win32::Foundation::{
    ERROR_BAD_LENGTH, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const BLOCK: usize = 1 << 22;
const ARENA: usize = 1 << 31;

// Keys are byte offsets and values are rounded sizes within a committed block.
type Block = BTreeMap<usize, usize>;

struct Pool {
    base: usize,
    blocks: Vec<Option<Block>>,
    target: u32,
    graphics: bool,
    commits: u32,
    decommits: u32,
}

impl Pool {
    fn empty_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.as_ref().is_some_and(Block::is_empty)).count()
    }

    fn commit(&mut self) -> Option<usize> {
        if !super::options::can_demote_pages() {
            // Our reserved arena commits ordinary host pages. A strict pool
            // cannot silently satisfy this request with smaller backing pages.
            crate::set_last_error(ERROR_NOT_SUPPORTED);
            return None;
        }
        let index = self.blocks.iter().position(Option::is_none).unwrap_or(self.blocks.len());
        if index == ARENA / BLOCK {
            crate::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return None;
        }
        if self.base == 0 {
            self.base =
                // SAFETY: a new reservation at an address the OS picks.
                unsafe { VirtualAlloc(ptr::null(), ARENA, MEM_RESERVE, PAGE_READWRITE) }.addr();
            if self.base == 0 {
                return None;
            }
            super::virtual_memory::forget_heap_range(self.base, ARENA);
        }
        let address = self.base + index * BLOCK;
        // SAFETY: block `index < ARENA / BLOCK` (checked above) lies inside this pool's own reservation.
        if unsafe { VirtualAlloc(address as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return None;
        }
        if index == self.blocks.len() {
            self.blocks.push(Some(Block::new()));
        } else {
            self.blocks[index] = Some(Block::new());
        }
        self.commits = self.commits.wrapping_add(1);
        super::title_memory::charge(BLOCK);
        if self.graphics {
            super::title_memory::charge_optimal(BLOCK);
        }
        Some(index)
    }

    fn trim(&mut self) {
        let mut excess = self.empty_blocks().saturating_sub(self.target as usize);
        for (index, block) in self.blocks.iter_mut().enumerate().rev() {
            if excess == 0 {
                break;
            }
            if block.as_ref().is_some_and(Block::is_empty) {
                let address = (self.base + index * BLOCK) as *mut c_void;
                // SAFETY: `address` is an empty block of this pool's reservation (checked above), so no
                // allocation lives in it.
                if unsafe { VirtualFree(address, BLOCK, MEM_DECOMMIT) } != 0 {
                    *block = None;
                    self.decommits = self.decommits.wrapping_add(1);
                    super::title_memory::release(BLOCK);
                    if self.graphics {
                        super::title_memory::release_optimal(BLOCK);
                    }
                    excess -= 1;
                }
            }
        }
    }
}

static POOLS: LazyLock<[Mutex<Pool>; 32]> = LazyLock::new(|| {
    std::array::from_fn(|index| {
        let graphics = matches!(index & 15, 1..=6 | 10..=12);
        Mutex::new(Pool {
            graphics,
            target: if graphics { 16 } else { 2 },
            base: 0,
            blocks: Vec::new(),
            commits: 0,
            decommits: 0,
        })
    })
});

/// The reservation base of every pool arena the title has used.
pub(crate) fn bases(out: &mut Vec<usize>) {
    for pool in POOLS.iter() {
        let base = pool.lock().unwrap_or_else(|e| e.into_inner()).base;
        if base != 0 {
            out.push(base);
        }
    }
}

// Free template pools on explicit DLL unload. At this point there are no
// in-flight XMem API calls and allocation ownership has returned to the DLL.
pub(super) fn unload() {
    if let Some(pools) = LazyLock::get(&POOLS) {
        for pool in pools {
            let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.base != 0 {
                // SAFETY: the DLL is unloading (`DllMain`), so nothing uses the pool's reservation again;
                // clearing `base` releases it once.
                unsafe { VirtualFree(pool.base as *mut c_void, 0, MEM_RELEASE) };
                pool.base = 0;
            }
            drop(std::mem::take(&mut pool.blocks));
        }
    }
}

fn pool(kind: u32, large: i32) -> Option<std::sync::MutexGuard<'static, Pool>> {
    if kind >= 16 {
        crate::set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    super::options::initialize_pool();
    let index = kind as usize + if large != 0 { 16 } else { 0 };
    Some(POOLS[index].lock().unwrap_or_else(|e| e.into_inner()))
}

#[unsafe(export_name = "XMemGetAllocationHysteresis")]
extern "system" fn get_hysteresis(kind: u32, large: i32) -> usize {
    let Some(pool) = pool(kind, large) else {
        return usize::MAX;
    };
    crate::set_last_error(0);
    pool.target.wrapping_shl(22) as usize
}

#[unsafe(export_name = "XMemSetAllocationHysteresis")]
extern "system" fn set_hysteresis(kind: u32, large: i32, bytes: usize) -> i32 {
    let Some(mut pool) = pool(kind, large) else {
        return 0;
    };
    pool.target = u32::try_from(bytes.wrapping_add(BLOCK - 1) >> 22).unwrap_or(u32::MAX);
    pool.trim();
    crate::set_last_error(0);
    1
}

#[unsafe(export_name = "XMemPreallocateFreeSpace")]
extern "system" fn preallocate(kind: u32, large: i32) -> i32 {
    let Some(mut pool) = pool(kind, large) else {
        return 0;
    };
    for _ in pool.empty_blocks()..pool.target as usize {
        if !pool_kind(kind) {
            crate::set_last_error(ERROR_NOT_SUPPORTED);
            return 0;
        }
        if pool.commit().is_none() {
            return 0;
        }
    }
    crate::set_last_error(0);
    1
}

#[repr(C)]
struct Statistics {
    size: u32,
    reserved: u32,
    extent: u64,
    cached: u64,
    commits: u32,
    decommits: u32,
}

/// # Safety
///
/// `out` must be null or point to a record whose 4-byte size field is readable, and all 32 bytes of it
/// writable when that size is 32.
#[unsafe(export_name = "XMemGetAllocationStatistics")]
unsafe extern "system" fn statistics(kind: u32, large: i32, out: *mut Statistics) -> i32 {
    // SAFETY: `out` is non-null (checked first) and starts with its 4-byte size field (`# Safety`); the read
    // is unaligned.
    if out.is_null() || unsafe { out.cast::<u32>().read_unaligned() } != 32 {
        crate::set_last_error(ERROR_BAD_LENGTH);
        return 0;
    }
    let Some(pool) = pool(kind, large) else {
        return 0;
    };
    // The DWORD following Size is caller-owned padding.
    // SAFETY: `out` is non-null and its size field says 32 (checked above), so all 32 bytes are writable (`#
    // Safety`); the writes are unaligned.
    unsafe {
        (&raw mut (*out).extent).write_unaligned((pool.blocks.len() * BLOCK) as u64);
        (&raw mut (*out).cached).write_unaligned((pool.empty_blocks() * BLOCK) as u64);
        (&raw mut (*out).commits).write_unaligned(pool.commits);
        (&raw mut (*out).decommits).write_unaligned(pool.decommits);
    }
    crate::set_last_error(0);
    1
}

pub(super) fn arena_kind(base: usize) -> Option<u32> {
    if base == 0 {
        return None;
    }
    (0_u32..)
        .zip(LazyLock::get(&POOLS)?)
        .find_map(|(index, pool)| (pool.lock().unwrap_or_else(|e| e.into_inner()).base == base).then_some(index % 16))
}

fn pool_kind(kind: u32) -> bool {
    matches!(kind, 0..=6 | 10..=12)
}

pub(super) fn eligible(kind: u32, bytes: usize, attr: u64) -> bool {
    pool_kind(kind) && bytes <= 0x20000 && (attr >> 24) & 31 <= 16 && (attr >> 14) & 3 < 2 && attr & (1 << 33) == 0
}

pub(super) fn allocate(kind: u32, bytes: usize, attr: u64) -> *mut c_void {
    let exponent = ((attr >> 24) & 31) as u32;
    let large = bytes > 0xf00 || exponent > 12;
    let granularity = if large { 4096 } else { 256 };
    let alignment = granularity.max(1 << exponent);
    let length = bytes.next_multiple_of(granularity);
    let mut pool = pool(kind, i32::from(large)).expect("validated pool kind");
    let base = pool.base;
    for (index, block) in pool.blocks.iter_mut().enumerate() {
        let Some(block) = block else { continue };
        let mut offset = block.last_key_value().map_or(0, |(&start, &size)| (start + size).next_multiple_of(alignment));
        if offset + length > BLOCK {
            offset = 0;
            for (&start, &size) in block.iter() {
                if offset + length <= start {
                    break;
                }
                offset = (start + size).next_multiple_of(alignment);
            }
        }
        if offset + length <= BLOCK {
            block.insert(offset, length);
            return (base + index * BLOCK + offset) as *mut c_void;
        }
    }
    let Some(index) = pool.commit() else {
        return ptr::null_mut();
    };
    pool.blocks[index].as_mut().expect("commit returned a committed block").insert(0, length);
    (pool.base + index * BLOCK) as *mut c_void
}

pub(super) fn release(kind: u32, address: usize) -> bool {
    for large in [0, 1] {
        let mut pool = pool(kind, large).expect("validated pool kind");
        let Some(offset) = address.checked_sub(pool.base) else {
            continue;
        };
        if let Some(Some(block)) = pool.blocks.get_mut(offset / BLOCK)
            && block.remove(&(offset % BLOCK)).is_some()
        {
            if block.is_empty() {
                pool.trim();
            }
            return true;
        }
    }
    false
}
