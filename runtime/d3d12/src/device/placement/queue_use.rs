//! Order access to one native image when several guest queues gather its pages.
//! Only batches that have reached the fronts of their queues compete for images.
//! A future title fence can therefore release an earlier submitted batch.
use super::{QueueAccess, Texture, lock, queue_copies::QueuedCopies, remapped};
use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::{Interface, Result};

#[derive(Default)]
pub(super) struct Images {
    busy: Mutex<HashSet<usize>>,
    released: Condvar,
}

impl Images {
    /// Take `images` exclusively when `hold` is set. A batch whose copies are
    /// all fresh (nothing to copy) skips the exclusivity entirely: no one is
    /// copying the images, so nobody needs to hold them, and two queues never
    /// wait on each other.
    fn at_head(
        &self,
        images: &[usize],
        hold: bool,
        arrive: impl FnOnce() -> Result<()>,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        arrive()?;
        if !hold {
            return run();
        }
        let mut busy = self
            .released
            .wait_while(lock(&self.busy), |busy| images.iter().any(|image| busy.contains(image)))
            .unwrap_or_else(|error| error.into_inner());
        busy.extend(images);
        drop(busy);
        let result = run();
        let mut busy = lock(&self.busy);
        for key in images {
            busy.remove(key);
        }
        self.released.notify_all();
        result
    }
}

struct Job {
    /// The native queue this job's images belong to, for the wedge-moment report.
    queue: usize,
    fence: ID3D12Fence,
    images: Vec<usize>,
    /// Whether this job copies anything. A batch whose reads are all fresh may
    /// skip the exclusivity, but it still holds the images alive.
    hold: bool,
    writes: bool,
    // Keep the recording, scratch, mapped buffers and tile heaps alive until completion.
    _copies: Arc<Vec<QueuedCopies>>,
    /// Gathers recorded again after a label wait (`Batch::execute`).
    _regathers: Arc<std::sync::Mutex<Vec<QueuedCopies>>>,
}

pub(super) struct Worker(mpsc::Sender<Job>);

fn wait(waiter: &crate::diagnostics::WorkerFenceWait, fence: &ID3D12Fence, value: u64) -> Result<()> {
    let _ = waiter.wait("queued texture copy", fence, value);
    loop {
        // SAFETY: the worker owns the fence until its queue has finished this recording.
        let reached = unsafe { fence.GetCompletedValue() };
        if reached == u64::MAX {
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        }
        if reached >= value {
            return Ok(());
        }
        // A failure registering an event does not prove the GPU has retired.
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

impl Worker {
    fn for_queue<'a>(access: &'a QueueAccess, images: &Arc<Images>, failed: &Arc<AtomicI32>) -> Result<&'a Self> {
        if let Some(worker) = access.copies.get() {
            return Ok(worker);
        }
        let (sender, jobs) = mpsc::channel::<Job>();
        let images = images.clone();
        let errors = [access.error.clone(), failed.clone()];
        std::thread::Builder::new()
            .name("TuxBox queued texture copies".into())
            .spawn(move || {
                let waiter = crate::diagnostics::WorkerFenceWait::new();
                let remember = |result: Result<()>| {
                    if let Err(error) = &result {
                        for slot in &errors {
                            let _ = slot.compare_exchange(S_OK.0, error.code().0, Ordering::AcqRel, Ordering::Acquire);
                        }
                        crate::diagnostics::recording_error(format_args!("queued texture copy failed: {error}"));
                    }
                    result
                };
                for job in jobs {
                    super::worker_report::note_copy(
                        job.queue,
                        super::worker_report::CopyPhase::Waiting,
                        job.hold,
                        &job.fence,
                        &job.images,
                    );
                    let done = images.at_head(
                        &job.images,
                        job.hold,
                        || wait(&waiter, &job.fence, 1),
                        || {
                            super::worker_report::note_copy(
                                job.queue,
                                super::worker_report::CopyPhase::Holding,
                                job.hold,
                                &job.fence,
                                &job.images,
                            );
                            // SAFETY: this private fence releases only this recording on its native queue.
                            let _ = remember(unsafe { job.fence.Signal(2).or_else(|_| job.fence.Signal(2)) });
                            wait(&waiter, &job.fence, 3)?;
                            if job.writes {
                                remapped::PUBLICATIONS.fetch_add(1, Ordering::Release);
                            }
                            Ok(())
                        },
                    );
                    super::worker_report::clear_copy(job.queue);
                    if remember(done).is_ok() {
                        // SAFETY: later title signals must observe the CPU cache invalidation above.
                        let _ = remember(unsafe { job.fence.Signal(4).or_else(|_| job.fence.Signal(4)) });
                    }
                }
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        Ok(access.copies.get_or_init(|| Self(sender)))
    }
}

pub(super) struct Batch {
    pub(super) reads: Vec<Arc<Texture>>,
    pub(super) writes: Vec<Arc<Texture>>,
}

fn copy_views<T: Clone>(
    reads: impl Iterator<Item = T>,
    writes: impl Iterator<Item = T>,
    native: impl Fn(&T) -> usize,
) -> (Vec<T>, Vec<T>) {
    let mut seen = HashSet::new();
    let writes: Vec<_> = writes.filter(|view| seen.insert(native(view))).collect();
    // The gather and scatter must use the same representative view of a writer.
    let reads = writes.iter().cloned().chain(reads.filter(|view| seen.insert(native(view)))).collect();
    (reads, writes)
}

impl Batch {
    pub(super) fn new(textures: &[Arc<Texture>], writers: &[Arc<Texture>]) -> Self {
        let reads = textures.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let writes = writers.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let (reads, writes) = copy_views(reads, writes, |texture| texture.native.as_raw().addr());
        Self { reads, writes }
    }

    pub(super) fn execute(
        &self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        access: &QueueAccess,
        memory: &super::PlacementMemory,
        phases: &[Batch],
        pending_remaps: impl Fn() -> Vec<Range<u64>>,
        execute: impl FnOnce(&[super::Handoff], super::AroundWait<'_>) -> Result<()>,
    ) -> Result<()> {
        if self.reads.is_empty() {
            return execute(&[], &mut |_| Ok(()));
        }
        // SAFETY: queue and device are live; both calls take values or read a description.
        let (kind, fence): (_, ID3D12Fence) =
            unsafe { (queue.GetDesc().Type, device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?) };
        // Record all transfers before issuing the first guest list. A later
        // recording failure must not submit a prefix of the guest's batch.
        let record = |part: &Batch, pending: Option<&[Range<u64>]>| {
            QueuedCopies::record(device, kind, &access.scratch, &part.reads, &part.writes, pending)
        };
        let ordered = !phases.is_empty();
        // A later phase follows a handoff inside this submission: an earlier
        // phase may write its pages, and that write is not yet in flight when
        // the skip is decided here, so the image is always gathered there.
        let copies = Arc::new(if ordered {
            let pending = pending_remaps();
            phases
                .iter()
                .enumerate()
                .map(|(index, part)| record(part, (index == 0).then_some(pending.as_slice())))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![record(self, Some(pending_remaps().as_slice()))?]
        });
        let handoffs = if ordered { super::handoffs::lists(&copies) } else { Vec::new() };
        let worker = Worker::for_queue(access, &memory.queue_images, &memory.failed)?;
        let keys: Vec<usize> = self.reads.iter().map(|texture| texture.native.as_raw().addr()).collect();
        let regathers = Arc::new(std::sync::Mutex::new(Vec::new()));
        // Take the images for the commands up to the next label wait or the
        // end: the queue signals 1 on arrival and waits for 2, which the
        // worker gives once no other queue holds them; the segment ends at 3,
        // and the worker gives 4 once it has let them go.
        // Nothing to copy means nobody needs the image exclusivity: no one is
        // copying the images, so two queues never wait on each other. The
        // copies are still recorded and held the same way, so the images stay
        // alive through the fence.
        let nothing_to_copy =
            !ordered && copies[0].before.is_empty() && copies[0].after.is_empty() && self.writes.is_empty();
        let queue_key = queue.as_raw().addr();
        let open = |fence: &ID3D12Fence, hold: bool| -> Result<()> {
            let job = Job {
                queue: queue_key,
                fence: fence.clone(),
                images: keys.clone(),
                hold,
                writes: !self.writes.is_empty(),
                _copies: copies.clone(),
                _regathers: regathers.clone(),
            };
            // SAFETY: the queue signals arrival behind prior GPU work, then waits for exclusive image access.
            unsafe {
                queue.Signal(fence, 1)?;
                queue.Wait(fence, 2)?;
            }
            if worker.0.send(job).is_err() {
                // SAFETY: no native list was issued; release the gate already added to the queue.
                unsafe { fence.Signal(2)? };
                return Err(E_FAIL.into());
            }
            Ok(())
        };
        let close = |fence: &ID3D12Fence| -> Result<()> {
            // SAFETY: fence 3 releases native resources even if a guest list failed to submit.
            unsafe {
                queue.Signal(fence, 3).or_else(|_| queue.Signal(fence, 3))?;
                queue.Wait(fence, 4)
            }
        };
        open(&fence, !nothing_to_copy)?;
        if !ordered {
            for list in &copies[0].before {
                // SAFETY: each closed list matches this queue; the worker retains its backing through fence 3.
                unsafe { access.trace.list(queue, "texture gather", list, fence.as_raw().addr() as u64) };
            }
        }
        // A label wait inside the batch lets another queue remap or refill the
        // pages after the gather. Return what the commands before the wait
        // wrote, and gather again once the queue has waited, so the commands
        // after it read what the pages hold then. Ordered phases carry their
        // own handoffs and have no waits (`submit`).
        //
        // The images are also let go across the wait. The work that releases
        // it may be another queue's, using the same images: held through the
        // wait, each queue waited for the other and the GPU stopped.
        let mut current = fence;
        let mut around = |point: super::WaitPoint| -> Result<()> {
            if ordered {
                return Ok(());
            }
            match point {
                super::WaitPoint::Before => {
                    for list in &copies[0].after {
                        // SAFETY: the scatter list matches this queue; the worker retains its recording.
                        unsafe { access.trace.list(queue, "texture scatter", list, current.as_raw().addr() as u64) };
                    }
                    close(&current)?;
                }
                super::WaitPoint::After => {
                    // SAFETY: `device` is live, and the call takes values only.
                    let next: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                    open(&next, true)?;
                    current = next;
                    // The wait let the title write the pages and another queue
                    // queue a remap after this gather, so ask the skip question
                    // again here, at the wait: `unchanged` says per image whether
                    // the gather still holds what its pages hold now, and a remap
                    // queued over an image's pages since then gathers that image
                    // again. A write XMem has not marked yet reaches the next
                    // batch, as for the first gather.
                    let again = record(self, Some(pending_remaps().as_slice()))?;
                    for list in &again.before {
                        // SAFETY: a fresh gather for this queue, retained with the segment's job.
                        unsafe { access.trace.list(queue, "texture regather", list, current.as_raw().addr() as u64) };
                    }
                    regathers.lock().unwrap_or_else(|e| e.into_inner()).push(again);
                }
            }
            Ok(())
        };
        let result = execute(&handoffs, &mut around);
        if !ordered && result.is_ok() {
            for list in &copies[0].after {
                // SAFETY: scatter follows the guest lists and the worker retains the recording.
                unsafe { access.trace.list(queue, "texture scatter", list, current.as_raw().addr() as u64) };
            }
        }
        close(&current)?;
        result
    }
}

#[cfg(test)]
#[path = "../../tests/device/placement/queue_use.rs"]
mod tests;
