//! Publish finished GPU copies on a per-queue thread. A native queue wait
//! places that CPU publication before the title's next fence signal.
use super::heap_writes::{Deferred, Pool};
use super::queue_copies::into_title::Baseline;
use super::writeback::Readback;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Result;

/// One batch's publication: the textures it read back itself, and those its
/// heap write bitmaps name, published before one signal of `published`.
struct Job {
    readback: Option<Readback>,
    deferred: Option<Deferred>,
    /// What a publication on the queue left in title memory.
    baseline: Option<Baseline>,
    ready: ID3D12Fence,
    tick: u64,
    /// A copy to compare and not to publish (`narrowed`).
    check: Option<super::narrowed::Held>,
}

pub(super) struct Worker {
    pub(super) published: ID3D12Fence,
    pub(super) spares: Arc<super::writeback::Spares>,
    /// Bitmap readbacks whose copies have completed.
    pub(super) bitmaps: Pool,
    sender: mpsc::Sender<Job>,
}

impl Worker {
    pub(super) fn enqueue(
        &self,
        (readback, deferred, baseline): (Option<Readback>, Option<Deferred>, Option<Baseline>),
        ready: &ID3D12Fence,
        tick: u64,
    ) -> Result<()> {
        self.send(readback, deferred, baseline, ready, tick, None)
    }

    /// Has a copy compared with what its textures `held`. The worker's fence
    /// reaches `tick` once more when it is done, which nothing waits for.
    pub(super) fn check(
        &self,
        readback: Readback,
        held: super::narrowed::Held,
        ready: &ID3D12Fence,
        tick: u64,
    ) -> Result<()> {
        self.send(Some(readback), None, None, ready, tick, Some(held))
    }

    fn send(
        &self,
        readback: Option<Readback>,
        deferred: Option<Deferred>,
        baseline: Option<Baseline>,
        ready: &ID3D12Fence,
        tick: u64,
        check: Option<super::narrowed::Held>,
    ) -> Result<()> {
        let job = Job { readback, deferred, baseline, ready: ready.clone(), tick, check };
        // Losing the worker is fatal to this queue. Keep the recording alive
        // until the driver retires the already-issued work.
        if let Err(error) = self.sender.send(job) {
            let job = error.0;
            // SAFETY: the job's fence is live; the call only reads its value.
            if unsafe { job.ready.GetCompletedValue() } < tick {
                std::mem::forget(job);
            }
            return Err(E_FAIL.into());
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct QueueAccess {
    pub(crate) trace: crate::diagnostics::copy_trace::QueueTrace,
    pub(crate) error: Arc<AtomicI32>,
    pub(super) copies: OnceLock<super::queue_use::Worker>,
    reader: OnceLock<ID3D12Fence>,
    worker: OnceLock<Worker>,
    pub(super) scratch: super::queue_copies::QueueScratch,
    /// Publications on the queue itself (`queue_copies::into_title`): their
    /// scratch, the title memory they import, and those in flight.
    pub(super) title_scratch: super::queue_copies::QueueScratch,
    pub(super) title_targets: super::queue_copies::into_title::Targets,
    pub(super) title_published: super::queue_copies::into_title::InFlight,
    pub(super) title_readbacks: Arc<super::queue_copies::into_title::Readbacks>,
}

impl QueueAccess {
    pub(super) fn reader(&self, device: &ID3D12Device) -> Result<&ID3D12Fence> {
        if let Some(fence) = self.reader.get() {
            return Ok(fence);
        }
        // SAFETY: `device` is live, and the call takes values only.
        let created = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(self.reader.get_or_init(|| created))
    }

    pub(super) fn worker(&self, device: &ID3D12Device, failed: &Arc<AtomicI32>) -> Result<&Worker> {
        if let Some(worker) = self.worker.get() {
            return Ok(worker);
        }
        // SAFETY: `device` is live, and the call takes values only.
        let published: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let gate = published.clone();
        let error = self.error.clone();
        let failed = failed.clone();
        let (sender, jobs) = mpsc::channel::<Job>();
        let native = device.clone();
        std::thread::Builder::new()
            .name("TuxBox texture readback".into())
            .spawn(move || {
                let remember = |result: Result<()>| {
                    if let Err(cause) = result {
                        for slot in [&error, &failed] {
                            let _ = slot.compare_exchange(S_OK.0, cause.code().0, Ordering::AcqRel, Ordering::Acquire);
                        }
                        crate::diagnostics::recording_error(format_args!(
                            "placed texture publication failed: {:?}",
                            cause.code()
                        ));
                    }
                };
                // The worker's copy queue and its readback parts, for the
                // textures heap write bitmaps name (see `heap_writes`).
                let mut copier = None;
                let copy_spares = Arc::<super::writeback::Spares>::default();
                let ready = crate::diagnostics::WorkerFenceWait::new();
                for job in jobs {
                    let _ = ready.wait("texture_readback", &job.ready, job.tick);
                    // Event registration can fail or wake spuriously. Never complete
                    // readback or release the pool buffer while the GPU still owns it.
                    // SAFETY: the job's fence is live; the call only reads its value.
                    while unsafe { job.ready.GetCompletedValue() } < job.tick {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    // SAFETY: the job's fence is live; the call only reads its value.
                    if unsafe { job.ready.GetCompletedValue() } == u64::MAX {
                        crate::diagnostics::gpu_trace::flush_on_device_lost("fence signaled UINT64_MAX (device lost)");
                        remember(Err(E_FAIL.into()));
                    } else if let Some(held) = job.check.as_ref() {
                        if let Some(readback) = job.readback {
                            super::narrowed::complete(&readback, held);
                            readback.recycle();
                        }
                    } else {
                        let mut result = Ok(());
                        if let Some(readback) = job.readback {
                            let bytes = readback.bytes();
                            result = crate::submit_profile::publication(bytes, || readback.complete());
                            readback.recycle();
                            if result.is_ok() {
                                static FIRST_PUBLICATION: std::sync::Once = std::sync::Once::new();
                                crate::diagnostics::log_once(&FIRST_PUBLICATION, || {
                                    "completed GPU writeback for a guest-backed placed texture".into()
                                });
                            }
                        }
                        if let Some(deferred) = job.deferred {
                            let named = deferred.publish(&native, &mut copier, &copy_spares);
                            if result.is_ok() {
                                result = named;
                            }
                        }
                        if let Some(baseline) = job.baseline {
                            let digested = baseline.complete();
                            if result.is_ok() {
                                result = digested;
                            }
                        }
                        remember(result);
                    }
                    // Release this queue's GPU gate even after failed mapping or
                    // publication, so guest fence waiters can observe its error.
                    // SAFETY: the gate is this worker's live fence, and the call takes a value.
                    remember(crate::device::gpu_order::cpu_signal(|| unsafe { gate.Signal(job.tick) }));
                }
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        Ok(self.worker.get_or_init(|| Worker { published, spares: Arc::default(), bitmaps: Pool::default(), sender }))
    }
}
