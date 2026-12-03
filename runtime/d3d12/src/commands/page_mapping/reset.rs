//! XMem resets GPU overrides when a title explicitly maps or unmaps its CPU pages.
//! The callback only posts ranges. Native queue calls belong to the D3D12 side.
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

static DEVICES: Mutex<Vec<Weak<Changes>>> = Mutex::new(Vec::new());

#[derive(Default)]
pub(super) struct Changes {
    pending: AtomicBool,
    ranges: Mutex<Vec<Range<u64>>>,
}

impl Changes {
    pub(super) fn subscribe() -> Arc<Self> {
        let changes = Arc::new(Self::default());
        let mut devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        devices.retain(|device| device.strong_count() != 0);
        devices.push(Arc::downgrade(&changes));
        changes
    }

    pub(super) fn pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    pub(super) fn take(&self) -> Vec<Range<u64>> {
        let mut ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.store(false, Ordering::Release);
        std::mem::take(&mut *ranges)
    }
}

/// # Safety
///
/// XMem supplies integer addresses and calls after dropping its page pool lock.
pub(crate) unsafe extern "system" fn reset_from_xmem(address: u64, bytes: u64) {
    let Some(end) = address.checked_add(bytes) else { return };
    if address == end {
        return;
    }
    for changes in DEVICES.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade) {
        let mut ranges = changes.ranges.lock().unwrap_or_else(|e| e.into_inner());
        let mut range = address..end;
        ranges.retain(|other| {
            if range.start <= other.end && other.start <= range.end {
                range.start = range.start.min(other.start);
                range.end = range.end.max(other.end);
                false
            } else {
                true
            }
        });
        ranges.push(range);
        changes.pending.store(true, Ordering::Release);
    }
}
