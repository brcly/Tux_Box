//! Desktop title memory shares the process partition. CPU physical-page
//! allocations draw on host memory; working-set queries report the provider's
//! title ledger, and memory relinquished to the OS only raises the host guard.
use core::{mem::size_of, ptr};
use windows_sys::Wdk::Foundation::OBJECT_ATTRIBUTES;
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, ERROR_OBJECT_NOT_FOUND, HANDLE, OBJ_CASE_INSENSITIVE, OBJ_INHERIT,
    RtlNtStatusToDosError, UNICODE_STRING,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};

const PAGE_SHIFT: u32 = 12;
pub(super) const TITLE_PAGE_STRIDE: u64 = 65536 >> PAGE_SHIFT;

fn failure(e: u32) -> i32 {
    crate::set_last_error(e);
    0
}

/// The Xbox driver returns the first title PFN and a topology boundary in
/// 4 KiB units. They coincide in a single memory pool and are distinct on
/// Series X in Advanced title memory mode.
///
/// # Safety
///
/// `out` must be null or writable for two `u64`s.
#[unsafe(export_name = "XMemGetPhysicalMemoryLayout")]
unsafe extern "system" fn physical_layout(out: *mut [u64; 2]) -> i32 {
    if out.is_null() {
        return failure(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `out` is non-null (checked above) and writable for two `u64`s (`# Safety`); the write is
    // unaligned.
    unsafe { out.write_unaligned(super::physical_pages::physical_bounds()) };
    1
}

#[unsafe(export_name = "XMemTransferMemory")]
extern "system" fn transfer(direction: u32, size: usize) -> i32 {
    if matches!(direction, 1 | 2) {
        return failure(ERROR_NOT_SUPPORTED);
    }
    if size == 0 {
        return 1;
    }
    if direction != 0 {
        return failure(ERROR_INVALID_PARAMETER);
    }
    let Some(bytes) = size.checked_next_multiple_of(2 << 20) else {
        return failure(windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
    };
    match super::physical_pages::relinquish(bytes as u64) {
        Ok(()) => 1,
        Err(e) => failure(e),
    }
}

pub(super) fn title_partition_id() -> Option<u16> {
    let mut region = MEMORY_BASIC_INFORMATION::default();
    let address = ptr::addr_of!(region).cast();
    // SAFETY: VirtualQuery only reads the address space map; it asks about a local's page, and `region` is a
    // local of the size passed.
    let bytes = unsafe { VirtualQuery(address, &mut region, size_of::<MEMORY_BASIC_INFORMATION>()) };
    (bytes != 0).then_some(region.PartitionId)
}

/// A requested handle must be an actual memory partition handle. Wine hosts
/// without this object type can still answer ID and presence queries.
///
/// # Safety
///
/// `handle` and `id` must each be null or writable.
#[unsafe(export_name = "XMemGetPartitionHandleAndId")]
unsafe extern "system" fn partition_info(kind: u32, handle: *mut HANDLE, id: *mut u32) -> u8 {
    if kind > 2 {
        return u8::from(failure(ERROR_INVALID_PARAMETER) != 0);
    }
    if kind == 2 {
        return u8::from(failure(ERROR_OBJECT_NOT_FOUND) != 0);
    }
    let partition_id = if kind == 0 {
        0
    } else if let Some(id) = title_partition_id() {
        u32::from(id)
    } else {
        return 0;
    };
    if !handle.is_null() {
        // Resolve at runtime because stock Proton does not export NtOpenPartition.
        type OpenPartition = unsafe extern "system" fn(*mut HANDLE, u32, *const OBJECT_ATTRIBUTES) -> i32;
        // SAFETY: a NUL-terminated literal; ntdll is always loaded, and the handle only goes to
        // `GetProcAddress`.
        let ntdll = unsafe { GetModuleHandleW(windows_sys::w!("ntdll.dll")) };
        // SAFETY: `ntdll` is loaded and the name a NUL-terminated literal.
        let Some(open) = (unsafe { GetProcAddress(ntdll, c"NtOpenPartition".as_ptr().cast()) }) else {
            return u8::from(failure(ERROR_OBJECT_NOT_FOUND) != 0);
        };
        let mut name: Vec<u16> = format!("\\KernelObjects\\MemoryPartition{partition_id}").encode_utf16().collect();
        let len = u16::try_from(name.len() * 2).expect("a short object path");
        let path = UNICODE_STRING { Length: len, MaximumLength: len, Buffer: name.as_mut_ptr() };
        let attributes = OBJECT_ATTRIBUTES {
            Length: u32::try_from(size_of::<OBJECT_ATTRIBUTES>()).expect("a small record"),
            ObjectName: &path,
            Attributes: OBJ_CASE_INSENSITIVE | OBJ_INHERIT,
            ..Default::default()
        };
        let mut result = ptr::null_mut();
        // SAFETY: `NtOpenPartition` has the `OpenPartition` signature.
        let open: OpenPartition = unsafe { core::mem::transmute(open) };
        // Query access only. The host owns the underlying memory partition.
        // SAFETY: `result` is a local output, and `attributes` a local whose name points at the local `path`;
        // both outlive the call.
        let status = unsafe { open(&mut result, 1, &attributes) };
        if status < 0 {
            // SAFETY: it only maps a status code to an error code.
            return u8::from(failure(unsafe { RtlNtStatusToDosError(status) }) != 0);
        }
        // SAFETY: `handle` is non-null (checked above) and writable (`# Safety`); the write is unaligned.
        unsafe { handle.write_unaligned(result) };
    }
    if !id.is_null() {
        // SAFETY: `id` is non-null (checked above) and writable (`# Safety`); the write is unaligned.
        unsafe { id.write_unaligned(partition_id) };
    }
    1
}
