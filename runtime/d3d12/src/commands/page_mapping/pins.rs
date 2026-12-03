//! Invalidate cached host imports when XMem changes their CPU backing.
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::core::Result;

#[derive(Default)]
struct State {
    imports: HashMap<usize, (Range<u64>, Arc<AtomicBool>)>,
    next_import: usize,
}

#[derive(Default)]
pub(crate) struct Registry(Mutex<State>);

pub(crate) static GPU_APERTURE: LazyLock<Registry> = LazyLock::new(Registry::default);

pub(crate) struct ImportPin {
    key: usize,
    live: Arc<AtomicBool>,
}
impl ImportPin {
    #[cfg(test)]
    pub(crate) fn key(&self) -> usize {
        self.key
    }

    pub(crate) fn live_flag(&self) -> Arc<AtomicBool> {
        self.live.clone()
    }

    pub(crate) fn is_live(&self) -> bool {
        self.live.load(Ordering::Acquire)
    }
}
impl Drop for ImportPin {
    fn drop(&mut self) {
        self.live.store(false, Ordering::Release);
        GPU_APERTURE.0.lock().unwrap_or_else(|e| e.into_inner()).imports.remove(&self.key);
    }
}

impl Registry {
    pub(crate) fn pin(&self, address: u64, bytes: u64) -> Result<ImportPin> {
        let end = address.checked_add(bytes).ok_or(E_INVALIDARG)?;
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let key = state.next_import;
        state.next_import = key.checked_add(1).ok_or(E_OUTOFMEMORY)?;
        let live = Arc::new(AtomicBool::new(true));
        state.imports.insert(key, (address..end, live.clone()));
        Ok(ImportPin { key, live })
    }

    #[cfg(test)]
    pub(crate) fn retire_pin_for_test(&self, key: usize) {
        if let Some((_, live)) = self.0.lock().unwrap_or_else(|e| e.into_inner()).imports.remove(&key) {
            live.store(false, Ordering::Release);
        }
    }

    fn retire_range(&self, address: u64, bytes: u64) {
        let Some(end) = address.checked_add(bytes) else { return };
        self.0.lock().unwrap_or_else(|e| e.into_inner()).imports.retain(|_, (import, live)| {
            let overlaps = address < end && import.start < end && address < import.end;
            if overlaps {
                live.store(false, Ordering::Release);
            }
            !overlaps
        });
    }
}

/// # Safety
///
/// Called by XMem with the address range whose CPU backing changed.
pub(crate) unsafe extern "system" fn retire_from_xmem(address: u64, bytes: u64) {
    GPU_APERTURE.retire_range(address, bytes);
}
