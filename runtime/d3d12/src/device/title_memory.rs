use core::ffi::c_void;
use windows::Win32::Foundation::{E_NOTIMPL, E_OUTOFMEMORY};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::core::{Result, s, w};

type Free = unsafe extern "system" fn(*mut c_void, u64);

pub(super) struct GuestMemory {
    attributes: u64,
    pub(super) address: usize,
    free: Free,
}
impl Drop for GuestMemory {
    fn drop(&mut self) {
        // SAFETY: `address` is the block `allocate` got from `XMemAlloc` with these attributes, freed once
        // here.
        unsafe { (self.free)(self.address as _, self.attributes) };
    }
}

impl GuestMemory {
    pub(super) fn allocate(bytes: usize, attributes: u64) -> Result<Self> {
        type Alloc = unsafe extern "system" fn(usize, u64) -> *mut c_void;
        // SAFETY: the title imports xmem, so it is loaded, and it exports `XMemAlloc` and `XMemFree` with
        // these signatures; the names are NUL-terminated literals.
        unsafe {
            #[cfg(test)]
            if GetModuleHandleW(w!("xmem.dll")).is_err() {
                return Self::without_xmem(bytes, attributes);
            }
            let module = GetModuleHandleW(w!("xmem.dll"))?;
            let alloc: Alloc = core::mem::transmute(GetProcAddress(module, s!("XMemAlloc")).ok_or(E_NOTIMPL)?);
            let free: Free = core::mem::transmute(GetProcAddress(module, s!("XMemFree")).ok_or(E_NOTIMPL)?);
            let address = alloc(bytes, attributes).addr();
            if address == 0 {
                return Err(E_OUTOFMEMORY.into());
            }
            Ok(Self { address, free, attributes })
        }
    }

    /// Unit tests have no title to load XMem, and loading it in their process
    /// would change what every later test finds there: committed memory of
    /// the process stands in.
    #[cfg(test)]
    fn without_xmem(bytes: usize, attributes: u64) -> Result<Self> {
        use windows::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe extern "system" fn free(address: *mut c_void, _: u64) {
            // SAFETY: `address` is the start of a `VirtualAlloc` reservation, released once.
            let _ = unsafe { VirtualFree(address, 0, MEM_RELEASE) };
        }
        // SAFETY: the call takes values only.
        let address = unsafe { VirtualAlloc(None, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.addr();
        if address == 0 {
            return Err(E_OUTOFMEMORY.into());
        }
        Ok(Self { address, free, attributes })
    }
}
