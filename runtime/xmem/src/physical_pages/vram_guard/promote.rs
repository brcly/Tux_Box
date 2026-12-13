//! Copies for pages that GPU tiles already bind (`TuxBoxVramPromote`).
//!
//! A page whose copy ended stays in host memory, and its tiles bind it
//! there. Once the CPU leaves it alone for a while, the D3D12 layer may give
//! it a copy again. GPU work queued before may still write the page, so the
//! CPU cannot fill the copy: the D3D12 layer fills it on the GPU, after that
//! work and before its tiles bind the copy, and sets an event once it has.
//! Until then the page holds its own bytes, and a touch opens it with
//! nothing brought in; after, the page is guarded as any other.
use super::{Record, State, guard, install, lock, own_event};
use crate::physical_pages::POOL;
use std::os::windows::io::{AsRawHandle, OwnedHandle};
use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::WaitForSingleObject;

/// Guards the 64 KiB page at XMem's view `host` (a GPU tile's address) as
/// `TuxBoxVramGuard` does, with `copy` the CPU's mapping of its copy in
/// video memory, which the GPU fills from the page and then sets `event`.
/// Returns 1, or 0 when the page cannot be guarded; then nothing changed.
#[unsafe(export_name = "TuxBoxVramPromote")]
pub extern "system" fn promote_export(host: u64, copy: u64, event: HANDLE) -> i32 {
    let (Ok(host), Ok(copy)) = (usize::try_from(host), usize::try_from(copy)) else { return 0 };
    let Some(event) = own_event(event) else { return 0 };
    install();
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut guards = lock();
    let made = guard(&pool, guards.get_or_insert_with(Default::default), host, copy, Some(event)).is_ok();
    super::COUNTS[usize::from(!made)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    i32::from(made)
}

/// Whether the GPU has filled a copy.
pub(super) fn filled(event: &OwnedHandle) -> bool {
    // SAFETY: the handle is live while `event` is; a zero wait only polls it.
    unsafe { WaitForSingleObject(event.as_raw_handle() as HANDLE, 0) == WAIT_OBJECT_0 }
}

impl Record {
    /// A page whose copy the GPU has filled is guarded as any other.
    pub(super) fn settle(&mut self) {
        if self.fill.as_deref().is_some_and(filled) {
            self.fill = None;
        }
        if matches!(self.state, State::Promoting(_)) && self.fill.is_none() {
            self.state = State::Guarded;
        }
    }
}
