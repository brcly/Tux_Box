//! How much of a GPU reservation one shared view buffer covers.
//!
//! A read-only view of a GPU reservation shares a sparse buffer with the other
//! views near it (`gpu_buffer_for_view`). A buffer that ends at the 4 MiB
//! boundary after the view is too short for a root SRV, which has no size: a
//! console shader reads title memory as far past it as the title placed data
//! (the profiled title's mesh programs read tens of KiB past theirs), so a
//! root bound just below a boundary is read past the end of its buffer. On the
//! host that is whatever the driver placed at the next address, or an MMU
//! fault that loses the device when nothing is mapped there (NVIDIA Xid 13).
//!
//! So a window spans two boundaries, as a root window of committed memory
//! does, and a root asks for its whole reach of the reservation.
use std::ops::Range;

/// The boundary shared buffers start on.
pub(super) const VIEW_WINDOW: u64 = 4 << 20;

const PAGE: u64 = 0x1_0000;

/// `reach` in the GPU reservations XMem reports.
pub(crate) fn gpu_reach(address: u64, most: u64) -> u64 {
    reach(address, most, &super::gpu_reservation)
}

/// The bytes from `address`, `most` at the most, inside the GPU reservation
/// that holds it, ending on a 64 KiB page unless all of `most` fits.
/// `owner(address, bytes)` names the reservation that holds that whole range,
/// 0 when none does. 0 when no reservation holds `address`.
pub(crate) fn reach(address: u64, most: u64, owner: &dyn Fn(u64, u64) -> u64) -> u64 {
    let id = owner(address, 1);
    if id == 0 || most == 0 {
        return 0;
    }
    let fits = |bytes: u64| owner(address, bytes) == id;
    if fits(most) {
        return most;
    }
    let page = address & !(PAGE - 1);
    let to = |pages: u64| page.saturating_add(pages.saturating_mul(PAGE)) - address;
    // `fits` holds up to `low` pages from the address's own and fails at `high`.
    let (mut low, mut high) = (0, (address - page).saturating_add(most).div_ceil(PAGE));
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(to(middle)) {
            low = middle;
        } else {
            high = middle;
        }
    }
    if low == 0 { 1 } else { to(low) }
}

/// The title addresses the shared buffer for a read-only view of `bytes` at
/// `address` covers: from the boundary below the view to two boundaries on, or
/// to the boundary after the view's end if that is further, and no further
/// than the reservation goes. `None` when one reservation does not hold the
/// view and everything from the boundary below it; the view then gets a buffer
/// of its own.
pub(super) fn window(address: u64, bytes: u64, owner: &dyn Fn(u64, u64) -> u64) -> Option<Range<u64>> {
    let end = address.checked_add(bytes)?;
    let start = address & !(VIEW_WINDOW - 1);
    let id = owner(address, bytes);
    if id == 0 || owner(start, end - start) != id {
        return None;
    }
    let most = end.checked_next_multiple_of(VIEW_WINDOW)?.max(start.checked_add(2 * VIEW_WINDOW)?) - start;
    Some(start..start + reach(start, most, owner))
}

#[cfg(test)]
#[path = "../../tests/device/heap_view_window.rs"]
mod tests;
