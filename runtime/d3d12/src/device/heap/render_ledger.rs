//! The ledger's render-heap line.
//!
//! A render heap is charged until its last image goes. When the title places
//! a larger image over part of one, a new heap covers both ranges and the old
//! one leaves the map but stays under its images, so the charged total can
//! exceed the title memory the heaps stand for.
use super::RenderHeaps;

impl RenderHeaps {
    /// The heaps new images can still use, and the title memory they cover.
    pub(in crate::device) fn text(&self) -> String {
        let heaps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let bytes: u64 = heaps.iter().map(|(&base, heap)| heap.end - base).sum();
        format!("render heaps in use: {}, {} MiB", heaps.len(), bytes >> 20)
    }
}

#[cfg(test)]
#[path = "../../tests/device/heap_render_ledger.rs"]
mod tests;
