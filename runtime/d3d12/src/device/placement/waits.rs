//! Coalesce eligible waits on monotonic private timelines within one batch.
//! Callers must filter completed, self and label-blocked dependencies first.

use super::{Texture, held, lock};
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::core::Interface;

pub(super) trait Timeline: Clone {
    fn same(&self, other: &Self) -> bool;
}

impl Timeline for ID3D12Fence {
    /// Whether these are one fence. `==` on interfaces asks both objects for
    /// `IUnknown` when the pointers differ, which over every reader of every
    /// texture costs far more than the rest. These fences are created here and
    /// only ever cloned, so one fence has one pointer.
    fn same(&self, other: &Self) -> bool {
        self.as_raw() == other.as_raw()
    }
}

pub(super) fn include<F: Timeline>(waits: &mut Vec<(F, u64)>, fence: &F, tick: u64) {
    if let Some((_, previous)) = waits.iter_mut().find(|(f, _)| f.same(fence)) {
        *previous = (*previous).max(tick);
    } else {
        waits.push((fence.clone(), tick));
    }
}

/// The latest upload any of `textures` waits for.
pub(super) fn latest_upload(textures: &[Arc<Texture>]) -> u64 {
    textures.iter().map(|texture| lock(&texture.order).uploaded).max().unwrap_or(0)
}

/// Notes that `reader` reads `textures` until it reaches `tick`.
pub(super) fn note_readers(textures: &[Arc<Texture>], reader: &ID3D12Fence, tick: u64) {
    // A handful of queues read tens of thousands of textures: ask each fence
    // how far it has got once, not once per texture.
    let mut reached: Vec<(ID3D12Fence, u64)> = Vec::new();
    let frame = super::FRAME.load(std::sync::atomic::Ordering::Relaxed) + 1;
    for texture in textures {
        let mut order = lock(&texture.order);
        order.used = frame;
        order.readers.retain(|(fence, value)| {
            if fence.same(reader) {
                return false;
            }
            let completed = match reached.iter().find(|(known, _)| known.same(fence)) {
                Some((_, completed)) => *completed,
                None => {
                    // SAFETY: the fence is live; the call only reads its value.
                    let completed = unsafe { fence.GetCompletedValue() };
                    reached.push((fence.clone(), completed));
                    completed
                }
            };
            completed < *value
        });
        order.readers.push((reader.clone(), tick));
    }
}

/// What a batch of the queue with fence `reader` waits for before it writes
/// `writes`: the other queues' reads of them that are still to finish.
pub(super) fn other_readers(writes: &[Arc<Texture>], reader: &ID3D12Fence) -> Vec<(ID3D12Fence, u64)> {
    let mut reader_waits = Vec::new();
    for texture in writes {
        for (fence, value) in &lock(&texture.order).readers {
            if !fence.same(reader)
                // SAFETY: the fence is live; the call only reads its value.
                && unsafe { fence.GetCompletedValue() } < *value
                && !held::blocked(fence, *value)
            {
                include(&mut reader_waits, fence, *value);
            }
        }
    }
    reader_waits
}

#[cfg(test)]
#[path = "../../tests/device/placement/waits.rs"]
mod tests;
