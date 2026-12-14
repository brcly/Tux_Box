//! Order access to one native image when several guest queues gather its pages.
//! Only batches that have reached the fronts of their queues compete for images.
//! A future title fence can therefore release an earlier submitted batch.
use super::queue_copies::{Deferral, QueuedCopies, gpu_hosts_into};
use super::{QueueAccess, Texture, ahead, gpu_writes, lock, remapped, tracking};
use crate::submit_profile::{Step, Tally};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::{Interface, Result};

/// The images segments hold now: those copied, and how many segments write
/// each of the others.
#[derive(Default)]
struct Busy {
    copied: HashSet<usize>,
    written: HashMap<usize, usize>,
}

impl Busy {
    fn contains(&self, image: &usize) -> bool {
        self.copied.contains(image) || self.written.contains_key(image)
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.copied.is_empty() && self.written.is_empty()
    }

    fn blocks(&self, lease: &Lease) -> bool {
        lease.copied.iter().any(|image| self.contains(image))
            || lease.written.iter().any(|image| self.copied.contains(image))
    }

    fn take(&mut self, lease: &Lease) {
        self.copied.extend(&lease.copied);
        for image in &lease.written {
            *self.written.entry(*image).or_default() += 1;
        }
    }

    fn give(&mut self, lease: &Lease) {
        for image in &lease.copied {
            self.copied.remove(image);
        }
        for image in &lease.written {
            if let Some(count) = self.written.get_mut(image) {
                *count -= 1;
                if *count == 0 {
                    self.written.remove(image);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Images {
    busy: Mutex<Busy>,
    released: Condvar,
}

impl Images {
    /// Take `images` when `hold` is set: a copied image waits until no other
    /// segment holds it, a written one until no other segment copies it. A
    /// batch whose copies are all fresh (nothing to copy) skips the
    /// exclusivity entirely: no one is copying the images, so nobody needs to
    /// hold them, and two queues never wait on each other.
    #[cfg(test)]
    fn at_head(
        &self,
        images: &Lease,
        hold: bool,
        arrive: impl FnOnce() -> Result<()>,
        run: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.at_head_then(images, hold, None, arrive, |_| run())
    }

    /// As `at_head`, and once `run` calls the function it is given, which it
    /// does when the segment's copies are done, only `guest` stays held: the
    /// images the segment writes or scatters later (`Lease::after_copies`).
    fn at_head_then(
        &self,
        images: &Lease,
        hold: bool,
        guest: Option<&Lease>,
        arrive: impl FnOnce() -> Result<()>,
        run: impl FnOnce(&dyn Fn()) -> Result<()>,
    ) -> Result<()> {
        arrive()?;
        if !hold {
            return run(&|| {});
        }
        let mut busy = self
            .released
            .wait_while(lock(&self.busy), |busy| busy.blocks(images))
            .unwrap_or_else(|error| error.into_inner());
        busy.take(images);
        drop(busy);
        let downgraded = std::cell::Cell::new(false);
        let copies_done = || {
            if let Some(guest) = guest.filter(|_| !downgraded.get()) {
                let mut busy = lock(&self.busy);
                busy.give(images);
                busy.take(guest);
                downgraded.set(true);
                drop(busy);
                self.released.notify_all();
            }
        };
        let result = run(&copies_done);
        let held = if downgraded.get() { guest.unwrap_or(images) } else { images };
        lock(&self.busy).give(held);
        self.released.notify_all();
        result
    }
}

struct Job {
    fence: ID3D12Fence,
    images: Lease,
    /// Whether this job copies anything. A batch whose reads are all fresh may
    /// skip the exclusivity, but it still holds the images alive.
    hold: bool,
    writes: bool,
    /// The images the batch may write, and those its copies scatter after
    /// it: what stays held once the segment's copies are done.
    writers: Arc<[usize]>,
    scattered: Arc<[usize]>,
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
    trace: &crate::diagnostics::copy_trace::QueueTrace,
) -> Result<QueuedCopies> {
    let run = || -> Result<QueuedCopies> {
        let copies = record()?;
        if copies.before.is_empty() {
            return Ok(copies);
        }
        let queue = queue()?;
        let lists: Vec<Option<ID3D12CommandList>> = copies.before.iter().cloned().map(Some).collect();
        let first = copies.before[0].as_raw().addr();
        let mut executed = Ok(());
        trace.around(&queue, "texture regather", first, lists.len() as u64, Vec::new, || {
            // SAFETY: the lists are closed recordings of the queue's type, kept alive by `copies`.
            executed = crate::device::gpu_order::execute(&queue, || unsafe { queue.ExecuteCommandLists(&lists) });
        });
        executed?;
        // The fence is the gated queue's private one.
        crate::device::gpu_order::queue_signal(&queue, fence, 2)?;
        Ok(copies)
    };
    let result = run();
    if result.as_ref().is_ok_and(|copies| copies.before.is_empty()) || result.is_err() {
        // A queue held forever stops the title; a failure is reported instead.
        // SAFETY: this private fence releases only the gated queue.
        crate::device::gpu_order::cpu_signal(|| unsafe { fence.Signal(2).or_else(|_| fence.Signal(2)) })?;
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
        // The regathers' own queue, traced like the guest queues.
        let trace = crate::diagnostics::copy_trace::QueueTrace::default();
        std::thread::Builder::new()
            .name("TuxBox queued texture copies".into())
            .spawn(move || {
                let waiter = crate::diagnostics::WorkerFenceWait::new();
                let lane = crate::diagnostics::queue_time::Lane::of(kind.0);
                let note = |what, since: std::time::Instant| {
                    let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    if let Some(lane) = lane {
                        crate::diagnostics::queue_time::note(lane, what, ns);
                    }
                };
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
                    // A regather is recorded once its queue has passed the
                    // wait, before taking images: it then holds only those it
                    // copies, besides the batch's own.
                    let mut gathered = None;
                    let mut held = std::borrow::Cow::Borrowed(&job.images);
                    let arrived = match job.regather.take() {
                        Some(record) => wait(&waiter, &job.fence, 1).map(|()| {
                            let begin = std::time::Instant::now();
                            let copies = record();
                            note("regather recorded while its queue waits", begin);
                            held = std::borrow::Cow::Owned(regather_images(&job.images, &copies));
                            gathered = Some(copies);
                        }),
                        None => wait(&waiter, &job.fence, 1),
                    };
                    let asked = std::time::Instant::now();
                    let guest = held.after_copies(&job.writers, &job.scattered);
                    let done = arrived.and_then(|()| {
                        images.at_head_then(
                            &held,
                            job.hold,
                            Some(&guest),
                            || Ok(()),
                            |copies_done| {
                                note("lease held by another queue", asked);
                                if let Some(copies) = gathered.take() {
                                    let record = move || copies;
                                    let queue = || -> Result<ID3D12CommandQueue> {
                                        if let Some(queue) = &own {
                                            return Ok(queue.clone());
                                        }
                                        let desc = D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() };
                                        // SAFETY: `device` is live; the description is a local.
                                        let made: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&desc)? };
                                        Ok(own.insert(made).clone())
                                    };
                                    match regather(&job.fence, record, queue, &trace) {
                                        Ok(copies) => _kept = Some(copies),
                                        Err(error) => {
                                            let _ = remember(Err(error));
                                        }
                                    }
                                } else {
                                    // SAFETY: this private fence releases only this recording on its native queue.
                                    let _ = remember(crate::device::gpu_order::cpu_signal(|| unsafe {
                                        job.fence.Signal(2).or_else(|_| job.fence.Signal(2))
                                    }));
                                }
                                // Past its copies the segment holds only
                                // what it writes or scatters later.
                                wait(&waiter, &job.fence, 3)?;
                                copies_done();
                                wait(&waiter, &job.fence, 4)?;
                                if job.writes {
                                    remapped::PUBLICATIONS.fetch_add(1, Ordering::Release);
                                }
                                Ok(())
                            },
                        )
                    });
                    if remember(done).is_ok() {
                        // SAFETY: later title signals must observe the CPU cache invalidation above.
                        let _ = remember(crate::device::gpu_order::cpu_signal(|| unsafe {
                            job.fence.Signal(5).or_else(|_| job.fence.Signal(5))
                        }));
                    }
                }
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        Ok(access.copies.get_or_init(|| Self(sender)))
    }
}

/// The images a segment takes (`Images::at_head`), sorted and distinct.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Lease {
    /// Images its copies gather, scatter or publish: no other segment may
    /// use them meanwhile.
    pub(super) copied: Vec<usize>,
    /// Images it may write and does not copy. Other such segments may write
    /// them too, as the title ordered; only a copy must wait.
    pub(super) written: Vec<usize>,
}

impl Lease {
    /// What a segment still holds once its copies are done: an image it
    /// scatters after its commands stays copied, one it may write is held as
    /// written, and one it only reads is let go, as an image it reads without
    /// copying is never held (`held_images`).
    pub(super) fn after_copies(&self, writes: &[usize], scattered: &[usize]) -> Lease {
        let copied: Vec<usize> = self.copied.iter().copied().filter(|key| scattered.contains(key)).collect();
        let written = self.copied.iter().copied().filter(|key| writes.contains(key) && !scattered.contains(key));
        held_images(copied, written.chain(self.written.iter().copied()))
    }
}

/// What a batch's first segment takes. An image it only reads stays free, as
/// for a batch with nothing to copy (`Images::at_head`): a copy elsewhere into
/// an image this batch reads was never held off when this batch copied
/// nothing, and holding every image a bindless batch reaches made each queue
/// wait for the others' whole segments (run 210: thousands of images a take,
/// 5–11 s of waiting per 10 s). Two queues that both may write an image
/// without copying it waited for each other too (run 212: 2–4 s per 10 s).
pub(super) fn held_images(moved: impl IntoIterator<Item = usize>, writes: impl IntoIterator<Item = usize>) -> Lease {
    let mut copied: Vec<usize> = moved.into_iter().collect();
    copied.sort_unstable();
    copied.dedup();
    let mut written: Vec<usize> = writes.into_iter().filter(|key| copied.binary_search(key).is_err()).collect();
    written.sort_unstable();
    written.dedup();
    Lease { copied, written }
}

/// Runs `plan` once XMem's marks of the title's CPU writes made before now
/// have arrived, and gives the arrival for the recording's own scan, which
/// then has nothing left to do (`tracking::scan_since`). A plan asks whether
/// shared tiles hold their pages' newest bytes by their watches: asked before
/// the scan, a page the CPU had just written looked untouched and its image
/// was not gathered (run 538: about half of the intro video's new frames).
pub(super) fn plan_after_scan<T>(deferring: bool, plan: impl FnOnce() -> T) -> (T, tracking::Arrival) {
    let arrival = tracking::arrival();
    if deferring {
        tracking::scan_since(arrival);
    }
    (plan(), arrival)
}

/// What a segment after a label wait takes: its batch's own (`held_images`)
/// and the images its regather copies. A regather that failed to record copies
/// nothing; the gate opens with the failure reported.
pub(super) fn regather_images(batch: &Lease, copies: &Result<QueuedCopies>) -> Lease {
    let moved = copies.as_ref().map_or(&[][..], |copies| &copies.moved[..]);
    held_images(batch.copied.iter().chain(moved).copied(), batch.written.iter().copied())
}

pub(super) struct Batch {
    /// Label waits re-record this batch. Share the unchanged read list
    /// across the queue worker and every recording.
    pub(super) reads: Arc<[Arc<Texture>]>,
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
        // Title memory may not hold what these hold from now on (`idle`).
        writers.iter().for_each(|texture| texture.residency.note_written());
        let reads = textures.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let writes = writers.iter().filter(|t| t.queue_backing().is_some()).cloned();
        let (reads, writes) = copy_views(reads, writes, |texture| texture.native.as_raw().addr(), |t| known(t));
        Self { reads: reads.into(), writes, gates: Arc::new(gates) }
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
        let (plan, arrival) = plan_after_scan(deferring, || {
            if deferring {
                memory.ahead.plan(&self.reads, force, gpu_writes::imports_since, gpu_hosts_into)
            } else {
                ahead::Plan::default()
            }
        });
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
                arrival: Some(arrival),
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
        let tail = tally.begin();
        if deferring && ordered {
            for part in phases {
                memory.ahead.published(&part.writes);
            }
        } else if deferring {
            memory.ahead.mark(&self.writes, gpu_writes::any_import_overlaps, gpu_hosts_into);
        }
        let handoffs = if ordered { super::handoffs::lists(&copies) } else { Vec::new() };
        let worker = Worker::for_queue(access, &memory.queue_images, &memory.failed, device, kind)?;
        // After a label wait the worker records the regather and adds what it
        // copies (`regather_images`).
        let first_keys = held_images(
            copies.iter().flat_map(|copies| copies.moved.iter().copied()),
            self.writes.iter().map(|texture| texture.native.as_raw().addr()),
        );
        let writers: Arc<[usize]> = self.writes.iter().map(|texture| texture.native.as_raw().addr()).collect();
        // Ordered phases copy between their commands, so their copies are
        // done only at the end: `close` says so then.
        let scattered: Arc<[usize]> = if ordered {
            first_keys.copied.iter().copied().collect()
        } else {
            copies.iter().flat_map(|copies| copies.scattered.iter().copied()).collect()
        };
        // Take the images for the commands up to the next label wait or the
        // end: the queue signals 1 on arrival and waits for 2, which the
        // worker gives once no other queue holds them; its copies are done
        // at 3, past which it holds only what it writes or scatters later
        // (`Lease::after_copies`); the segment ends at 4, and the worker gives
        // 5 once it has let them go.
        // Nothing to copy means nobody needs the image exclusivity: no one is
        // copying the images, so two queues never wait on each other. The
        // copies are still recorded and held the same way, so the images stay
        // alive through the fence.
        let nothing_to_copy =
            !ordered && copies[0].before.is_empty() && copies[0].after.is_empty() && self.writes.is_empty();
        tally.add(tail, Step::RecordTail, 1, 0);
        tally.add(begin, Step::CopiesRecord, self.reads.len() as u64, 0);
        let open = |fence: &ID3D12Fence,
                    hold: bool,
                    regather: Option<Box<dyn FnOnce() -> Result<QueuedCopies> + Send>>|
         -> Result<()> {
            let job = Job {
                fence: fence.clone(),
                images: first_keys.clone(),
                hold,
                writes: !self.writes.is_empty(),
                writers: writers.clone(),
                scattered: scattered.clone(),
                _copies: copies.clone(),
                regather,
            };
            // The queue signals arrival behind prior GPU work, then waits for exclusive image access.
            crate::device::gpu_order::queue_signal(queue, fence, 1)?;
            crate::device::gpu_order::queue_wait(queue, fence, 2)?;
            crate::commands::queue_trace::waited(queue, "image lease", fence, 2);
            if worker.0.send(job).is_err() {
                // SAFETY: no native list was issued; release the gate already added to the queue.
                crate::device::gpu_order::cpu_signal(|| unsafe { fence.Signal(2) })?;
                return Err(E_FAIL.into());
            }
            Ok(())
        };
        // Fence 3 tells the worker the segment's copies are done; an ordered
        // batch's run between its commands, so it signals 3 only at the end.
        let copies_done = |fence: &ID3D12Fence| -> Result<()> {
            crate::device::gpu_order::queue_signal(queue, fence, 3)
                .or_else(|_| crate::device::gpu_order::queue_signal(queue, fence, 3))
        };
        let close = |fence: &ID3D12Fence| -> Result<()> {
            if ordered {
                copies_done(fence)?;
            }
            // Fence 4 releases native resources even if a guest list failed to submit.
            crate::device::gpu_order::queue_signal(queue, fence, 4)
                .or_else(|_| crate::device::gpu_order::queue_signal(queue, fence, 4))?;
            crate::device::gpu_order::queue_wait(queue, fence, 5)?;
            crate::commands::queue_trace::waited(queue, "image lease end", fence, 5);
            Ok(())
        };
        open(&fence, !nothing_to_copy, None)?;
        if !ordered {
            for list in &copies[0].before {
                // SAFETY: each closed list matches this queue; the worker retains its backing through fence 4.
                unsafe { access.trace.list(queue, "texture gather", list, fence.as_raw().addr() as u64) };
            }
            copies_done(&fence)?;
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
                        // Past the scan, so that the plan sees the title's CPU writes.
                        let (plan, arrival) = plan_after_scan(deferring, || {
                            if deferring {
                                ahead.plan(&reads, &[], gpu_writes::imports_since, gpu_hosts_into)
                            } else {
                                ahead::Plan::default()
                            }
                        });
                        let deferral = Deferral {
                            publish: &plan.publish,
                            current: &plan.current,
                            defer: false,
                            arrival: Some(arrival),
                        };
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
                    // The regather ran on the worker's queue before fence 2.
                    copies_done(&next)?;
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
