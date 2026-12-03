//! Finish a queue mapping and release the resources used by its earlier GPU work.
use super::{BufferMapping, Queue};
use crate::device::{GpuTile, InitTransition};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::Result;

#[derive(Default)]
pub(super) struct Holds {
    pub(super) resources: Vec<Arc<BufferMapping>>,
    pub(super) tiles: Vec<GpuTile>,
}

type Publish = Box<dyn FnOnce(&Mutex<Option<InitTransition>>) -> Result<()> + Send>;
pub(super) struct Job {
    fence: ID3D12Fence,
    holds: Holds,
    error: Arc<AtomicI32>,
    publish: Publish,
}

impl Job {
    pub(super) fn new(
        fence: &ID3D12Fence,
        holds: Holds,
        error: Arc<AtomicI32>,
        publish: impl FnOnce(&Mutex<Option<InitTransition>>) -> Result<()> + Send + 'static,
    ) -> Self {
        Self { fence: fence.clone(), holds, error, publish: Box::new(publish) }
    }
}

pub(in crate::commands) struct Retirement(mpsc::Sender<Job>);

impl Retirement {
    pub(super) fn for_queue(queue: &Queue) -> Result<&Self> {
        if let Some(worker) = queue.state.page_retirement.get() {
            return Ok(worker);
        }
        let (sender, jobs) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("TuxBox page mappings".into())
            .spawn(move || {
                let wait = crate::diagnostics::WorkerFenceWait::new();
                let init = Mutex::new(None);
                for job in jobs {
                    let ready = wait.wait("page_mapping", &job.fence, 1);
                    if ready.is_err() {
                        // A failed fence wait cannot establish when the native work retired.
                        std::mem::forget(job.holds);
                    }
                    let result = ready.and_then(|()| {
                        // SAFETY: this live fence returns UINT64_MAX on device removal.
                        if unsafe { job.fence.GetCompletedValue() } == u64::MAX {
                            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
                        }
                        (job.publish)(&init)
                    });
                    if let Err(error) = result {
                        job.error.store(error.code().0, Ordering::Release);
                        crate::diagnostics::recording_error(format_args!(
                            "publishing queue page mappings failed {:?}",
                            error.code()
                        ));
                    }
                    // SAFETY: the live fence belongs to this job and releases its native queue.
                    if let Err(error) = unsafe { job.fence.Signal(2) } {
                        job.error.store(error.code().0, Ordering::Release);
                        crate::diagnostics::recording_error(format_args!(
                            "releasing queue after page mapping failed {:?}",
                            error.code()
                        ));
                    }
                }
            })
            .map_err(|_| E_OUTOFMEMORY)?;
        Ok(queue.state.page_retirement.get_or_init(|| Self(sender)))
    }

    pub(super) fn send(&self, job: Job) -> Result<()> {
        self.0.send(job).map_err(|e| {
            // The earlier native tile commands may still use these objects.
            std::mem::forget(e.0.holds);
            E_FAIL.into()
        })
    }
}
