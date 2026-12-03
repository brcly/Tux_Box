//! Queue work that sits behind a title fence label wait. Another queue must not
//! be made to wait for it: the label may be written by that other queue, so the
//! two would wait on each other until the title's GPU watchdog fired. The title
//! orders this work itself with its labels and fences.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::core::Interface;

/// The label waits of one batch that are not yet released.
pub(crate) type Waits = Arc<AtomicUsize>;

/// Reader fence, the first value behind the waits, and the waits.
static HELD: Mutex<Vec<(usize, u64, Waits)>> = Mutex::new(Vec::new());

pub(super) fn register(reader: &ID3D12Fence, tick: u64, waits: &Waits) {
    HELD.lock().unwrap_or_else(|e| e.into_inner()).push((reader.as_raw().addr(), tick, waits.clone()));
}

/// Whether `reader` reaching `value` needs a label wait to be released.
pub(super) fn blocked(reader: &ID3D12Fence, value: u64) -> bool {
    let key = reader.as_raw().addr();
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|(_, _, waits)| waits.load(Ordering::Acquire) != 0);
    let blocked = held.iter().any(|(fence, tick, _)| *fence == key && value >= *tick);
    if blocked {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 8 || count.is_power_of_two() {
            crate::diagnostics::log(&format!(
                "texture dependency on work behind a label wait left to the title (#{count})"
            ));
        }
    }
    blocked
}
