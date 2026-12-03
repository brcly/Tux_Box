//! The last guest operation under a queue's submission lock.
use super::Queue;
use std::sync::atomic::Ordering;
use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::Result;

pub(in crate::commands) enum QueueActivity {
    Idle,
    Work,
    Checkpoint(u64),
}

impl QueueActivity {
    fn at_head(
        &mut self,
        signal: impl FnOnce() -> Result<u64>,
        completed: impl FnOnce(u64) -> Result<u64>,
    ) -> Result<bool> {
        let value = match *self {
            Self::Idle => return Ok(true),
            Self::Work => {
                let value = signal()?;
                *self = Self::Checkpoint(value);
                value
            }
            Self::Checkpoint(value) => value,
        };
        let completed = completed(value)?;
        if completed == u64::MAX {
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        }
        if completed < value {
            return Ok(false);
        }
        *self = Self::Idle;
        Ok(true)
    }

    pub(in crate::commands) fn retired(&mut self, queue: &Queue) -> Result<bool> {
        self.at_head(
            || checkpoint(queue),
            |_| {
                let timeline = queue.state.retire_fence(&queue.native)?;
                // SAFETY: the queue retains its private fence.
                Ok(unsafe { timeline.fence.GetCompletedValue() })
            },
        )
        .inspect_err(|error| super::super::submit::reject(queue, error.code()))
    }
}

/// Called with the queue submission lock held. A marker before a guest Signal
/// lets a completed title fence prove that earlier work has retired, even if
/// the driver processes fresh signals asynchronously.
pub(in crate::commands) fn checkpoint(queue: &Queue) -> Result<u64> {
    let timeline = queue.state.retire_fence(&queue.native)?;
    let value = timeline
        .next
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1).filter(|&value| value != u64::MAX)
        })
        .map_err(|_| E_OUTOFMEMORY)?
        + 1;
    // SAFETY: the queue and its fence are live; the submission lock orders signals.
    unsafe { queue.native.Signal(&timeline.fence, value)? };
    Ok(value)
}

/// Leave a private checkpoint after the native wait. The guest fence may later
/// be rewound, so its current value cannot certify that this queue crossed it.
pub(in crate::commands) fn note_guest_gate(queue: &Queue) -> Result<()> {
    let checkpoint = checkpoint(queue).inspect_err(|e| super::super::submit::reject(queue, e.code()))?;
    queue.state.guest_gate.store(checkpoint, Ordering::Release);
    Ok(())
}

pub(in crate::commands) fn guest_gate_open(queue: &Queue) -> Result<bool> {
    let gate = queue.state.guest_gate.load(Ordering::Acquire);
    if gate == 0 {
        return Ok(true);
    }
    let timeline = queue.state.retire_fence(&queue.native)?;
    // SAFETY: the live queue owns this private, monotonic fence.
    let completed = unsafe { timeline.fence.GetCompletedValue() };
    if completed == u64::MAX {
        return Err(DXGI_ERROR_DEVICE_REMOVED.into());
    }
    if completed < gate {
        return Ok(false);
    }
    // All callers hold this queue's submission lock.
    queue.state.guest_gate.store(0, Ordering::Release);
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_order.rs"]
mod tests;
