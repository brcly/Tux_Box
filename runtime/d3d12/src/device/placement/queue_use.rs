//! Order access to one native image when several guest queues gather its pages.
//! Only batches that have reached the fronts of their queues compete for images.
//! A future title fence can therefore release an earlier submitted batch.
use super::queue_copies::{Deferral, QueuedCopies, gpu_hosts};
use super::{QueueAccess, Texture, ahead, gpu_writes, lock, remapped};
use crate::submit_profile::{Step, Tally};
use std::collections::HashSet;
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
    fence: ID3D12Fence,
    images: Vec<usize>,
    /// Whether this job copies anything. A batch whose reads are all fresh may
    /// skip the exclusivity, but it still holds the images alive.
    hold: bool,
    writes: bool,
    // Keep the recording, scratch, mapped buffers and tile heaps alive until completion.
    _copies: Arc<Vec<QueuedCopies>>,
    /// The gather to record once the queue has passed a label wait.
    regather: Option<Box<dyn FnOnce() -> Result<QueuedCopies> + Send>>,
}

pub(super) struct Worker(mpsc::Sender<Job>);

/// Opens the gate (`fence` to 2) of a queue that has passed a label wait,
/// once what its images' pages hold now is gathered. Recorded here rather
/// than at submission, the gather can skip an image nothing wrote during the
/// wait: by now each write the wait ordered is in title memory or the
/// provider's records. The copies run on a queue of the worker's own, made by
/// `queue` the first time there are any, and the gate opens behind them.
/// The result keeps them alive until the gated queue's segment ends.
fn regather(
    fence: &ID3D12Fence,
    record: impl FnOnce() -> Result<QueuedCopies>,
    queue: impl FnOnce() -> Result<ID3D12CommandQueue>,
) -> Result<QueuedCopies> {
    let run = || -> Result<QueuedCopies> {
        let copies = record()?;
        if copies.before.is_empty() {
            return Ok(copies);
        }
        let queue = queue()?;
        let lists: Vec<Option<ID3D12CommandList>> = copies.before.iter().cloned().map(Some).collect();
        // SAFETY: the lists are closed recordings of the queue's type, kept
        // alive by `copies`; the fence is the gated queue's private one.
        unsafe {
            queue.ExecuteCommandLists(&lists);
            queue.Signal(fence, 2)?;
        }
        Ok(copies)
    };
    let result = run();
    if result.as_ref().is_ok_and(|copies| copies.before.is_empty()) || result.is_err() {
        // A queue held forever stops the title; a failure is reported instead.
        // SAFETY: this private fence releases only the gated queue.
        unsafe { fence.Signal(2).or_else(|_| fence.Signal(2))? };
    }
    result
}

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
    fn for_queue<'a>(
        access: &'a QueueAccess,
        images: &Arc<Images>,
        failed: &Arc<AtomicI32>,
        device: &ID3D12Device,
        kind: D3D12_COMMAND_LIST_TYPE,
    ) -> Result<&'a Self> {
        if let Some(worker) = access.copies.get() {
            return Ok(worker);
        }
        let (sender, jobs) = mpsc::channel::<Job>();
        let images = images.clone();
        let errors = [access.error.clone(), failed.clone()];
        let device = device.clone();
        let mut own: Option<ID3D12CommandQueue> = None;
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
                for mut job in jobs {
                    let mut _kept = None;
                    let done = images.at_head(
                        &job.images,
                        job.hold,
                        || wait(&waiter, &job.fence, 1),
                        || {
                            if let Some(record) = job.regather.take() {
                                let queue = || -> Result<ID3D12CommandQueue> {
                                    if let Some(queue) = &own {
                                        return Ok(queue.clone());
                                    }
                                    let desc = D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() };
                                    // SAFETY: `device` is live; the description is a local.
                                    let made: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&desc)? };
                                    Ok(own.insert(made).clone())
                                };
                                match regather(&job.fence, record, queue) {
                                    Ok(copies) => _kept = Some(copies),
                                    Err(error) => {
                                        let _ = remember(Err(error));
                                    }
                                }
                            } else {
                                // SAFETY: this private fence releases only this recording on its native queue.
                                let _ = remember(unsafe { job.fence.Signal(2).or_else(|_| job.fence.Signal(2)) });
                            }
                            wait(&waiter, &job.fence, 3)?;
                            if job.writes {
                                remapped::PUBLICATIONS.fetch_add(1, Ordering::Release);
                            }
                            Ok(())
                        },
                    );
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
    /// What gates the scatters of writers the batch only may write.
    pub(super) gates: Arc<super::queue_copies::Gates>,
}

fn copy_views<T: Clone>(
    reads: impl Iterator<Item = T>,
    writes: impl Iterator<Item = T>,
    native: impl Fn(&T) -> usize,
    known: impl Fn(&T) -> bool,
) -> (Vec<T>, Vec<T>) {
    let writes: Vec<_> = writes.collect();
    let known: HashSet<usize> = writes.iter().filter(|view| known(view)).map(&native).collect();
    let mut seen = HashSet::new();
    let mut writes: Vec<_> = writes.into_iter().filter(|view| seen.insert(native(view))).collect();
    // Writers scatter in this order, so where two share pages the later one's
    // bytes stay. An image the batch only may write puts back the bytes it
    // gathered when the batch began; an image it is known to write goes after.
    writes.sort_by_key(|view| known.contains(&native(view)));
    // The gather and scatter must use the same representative view of a writer.
    let reads = writes.iter().cloned().chain(reads.filter(|view| seen.insert(native(view)))).collect();
    (reads, writes)
}

impl Batch {
    /// `known` names the writers the batch is known to write, rather than
    /// only may write; they scatter last.
    pub(super) fn new(
        textures: &[Arc<Texture>],
        writers: &[Arc<Texture>],
        known: impl Fn(&Texture) -> bool,
        gates: super::queue_copies::Gates,
    ) -> Self {
        let reads = textures.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let writes = writers.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let (reads, writes) = copy_views(reads, writes, |texture| texture.native.as_raw().addr(), |t| known(t));
        Self { reads, writes, gates: Arc::new(gates) }
    }

    pub(super) fn execute(
        &self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        access: &QueueAccess,
        memory: &super::PlacementMemory,
        phases: &[Batch],
        bindings: &crate::commands::page_mapping::PendingBindings,
        force: &[Arc<Texture>],
        tally: &mut Tally,
        execute: impl FnOnce(&[super::Handoff], super::AroundWait<'_>) -> Result<()>,
    ) -> Result<()> {
        // Textures ahead of pages this batch reads, or that must land now.
        let deferring = ahead::enabled();
        let begin = tally.begin();
        let plan = if deferring {
            memory.ahead.plan(&self.reads, force, gpu_writes::imports_since, gpu_hosts)
        } else {
            ahead::Plan::default()
        };
        tally.add(begin, Step::CopiesPlan, self.reads.len() as u64, 0);
        if self.reads.is_empty() && plan.publish.is_empty() {
            let begin = tally.begin();
            let result = execute(&[], &mut |_| Ok(()));
            tally.add(begin, Step::CopiesGuest, 1, 0);
            return result;
        }
        let begin = tally.begin();
        // SAFETY: queue and device are live; both calls take values or read a description.
        let (kind, fence): (_, ID3D12Fence) =
            unsafe { (queue.GetDesc().Type, device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?) };
        // Record all transfers before issuing the first guest list. A later
        // recording failure must not submit a prefix of the guest's batch.
        let ordered = !phases.is_empty();
        let mut record = |part: &Batch, may_skip, first: bool| {
            // Phases hand images to each other inside the submission, so
            // their writers scatter as before.
            let deferral = Deferral {
                publish: if first { &plan.publish } else { &[] },
                current: &plan.current,
                defer: deferring && !ordered,
            };
            QueuedCopies::record(
                device,
                kind,
                &access.scratch,
                &part.reads,
                &part.writes,
                &part.gates,
                may_skip,
                &deferral,
                tally,
            )
        };
        // A later phase follows a handoff inside this submission: an earlier
        // phase may write its pages, and that write is not yet in flight when
        // the skip is decided here, so the image is always gathered there.
        let copies = Arc::new(if ordered {
            phases
                .iter()
                .enumerate()
                .map(|(index, part)| record(part, (index == 0).then_some(bindings), index == 0))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![record(self, Some(bindings), true)?]
        });
        if deferring && ordered {
            for part in phases {
                memory.ahead.published(&part.writes);
            }
        } else if deferring {
            memory.ahead.mark(&self.writes, gpu_writes::any_import_overlaps, gpu_hosts);
        }
        let handoffs = if ordered { super::handoffs::lists(&copies) } else { Vec::new() };
        let worker = Worker::for_queue(access, &memory.queue_images, &memory.failed, device, kind)?;
        let mut keys: Vec<usize> =
            self.reads.iter().chain(&plan.publish).map(|texture| texture.native.as_raw().addr()).collect();
        keys.sort_unstable();
        keys.dedup();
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
        tally.add(begin, Step::CopiesRecord, self.reads.len() as u64, 0);
        let open = |fence: &ID3D12Fence,
                    hold: bool,
                    regather: Option<Box<dyn FnOnce() -> Result<QueuedCopies> + Send>>|
         -> Result<()> {
            let job = Job {
                fence: fence.clone(),
                images: keys.clone(),
                hold,
                writes: !self.writes.is_empty(),
                _copies: copies.clone(),
                regather,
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
        open(&fence, !nothing_to_copy, None)?;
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
                super::WaitPoint::Before { issued } => {
                    // With no guest command since the gather (or the last
                    // wait's regather), every image still holds what its
                    // pages hold: copying it back changes nothing.
                    if issued {
                        for list in &copies[0].after {
                            // SAFETY: the scatter list matches this queue; the worker retains its recording.
                            unsafe {
                                access.trace.list(queue, "texture scatter", list, current.as_raw().addr() as u64)
                            };
                        }
                    }
                    close(&current)?;
                }
                super::WaitPoint::After => {
                    // SAFETY: `device` is live, and the call takes values only.
                    let next: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
                    // The wait lets the title write the pages after this is
                    // submitted, so the worker records this gather once the
                    // queue has passed it (`regather`).
                    let (device, scratch, bindings) = (device.clone(), access.scratch.clone(), bindings.clone());
                    // Only the gather runs: the batch's scatter is the one
                    // recorded with it. A writer here is one more image to read.
                    let (reads, gates) = (self.reads.clone(), self.gates.clone());
                    // A texture ahead of its pages keeps its image, and one
                    // ahead of pages another image reads lands first.
                    let ahead = memory.ahead.clone();
                    let again = move || {
                        let plan = if deferring {
                            ahead.plan(&reads, &[], gpu_writes::imports_since, gpu_hosts)
                        } else {
                            ahead::Plan::default()
                        };
                        let deferral = Deferral { publish: &plan.publish, current: &plan.current, defer: false };
                        QueuedCopies::record(
                            &device,
                            kind,
                            &scratch,
                            &reads,
                            &[],
                            &gates,
                            Some(&bindings),
                            &deferral,
                            &mut Tally::default(),
                        )
                    };
                    open(&next, true, Some(Box::new(again)))?;
                    current = next;
                }
            }
            Ok(())
        };
        let begin = tally.begin();
        let result = execute(&handoffs, &mut around);
        tally.add(begin, Step::CopiesGuest, 1, 0);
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
