//! `TUXBOX_ASYNC_PRESENT=1`: issue the swap chain's `Present` on a thread of its own.
//!
//! PresentX holds the queue's submission lock, so a `Present` that waits in the
//! driver for vsync or frame latency also blocks the title's other submissions
//! on that queue. With this on, PresentX still records, executes and fences its
//! copy on the title's queue, then hands `Present` to the thread and returns.
//!
//! At most one present is pending. The next PresentX waits for it to return
//! before it touches the swap chain, so `GetCurrentBackBufferIndex` is never
//! asked while a present is pending, and the buffer it names has already been
//! released by that present in queue order. The two never run at the same time
//! on the chain.
//!
//! A failed present is returned by the next PresentX, once. Success codes such
//! as `DXGI_STATUS_OCCLUDED` are not returned to the title in this mode.

use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, IDXGISwapChain3};
use windows::core::{HRESULT, Result};

/// Off by default: frames reach the screen up to one PresentX later, and
/// PresentX no longer returns DXGI's status codes.
pub(super) fn enabled() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("TUXBOX_ASYNC_PRESENT").as_deref() == Some(std::ffi::OsStr::new("1")));
    *ON
}

/// What the thread presents to. A swap chain, or a fake in the tests.
pub(super) trait Presenter: Send + 'static {
    fn present(&self) -> HRESULT;
}

struct Chain(IDXGISwapChain3);

// SAFETY: DXGI swap chains may be called from any thread. This one only calls
// Present, and `SwapChain` makes no other call on the chain while it runs.
unsafe impl Send for Chain {}

impl Presenter for Chain {
    fn present(&self) -> HRESULT {
        // SAFETY: the chain is live and its back buffer's copy has been executed.
        unsafe { self.0.Present(1, DXGI_PRESENT(0)) }
    }
}

#[derive(Default)]
struct State {
    /// Queued or being presented.
    pending: bool,
    /// The failure of a present, returned once.
    error: Option<HRESULT>,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(super) struct PresentThread {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl PresentThread {
    pub(super) fn for_chain(chain: &IDXGISwapChain3) -> Result<Self> {
        Self::start(Chain(chain.clone()))
    }

    pub(super) fn start(presenter: impl Presenter) -> Result<Self> {
        let shared = Arc::new(Shared::default());
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("TuxBox present".into())
            .spawn(move || run(&worker, &presenter))
            .map_err(|_| E_FAIL)?;
        crate::diagnostics::log("asynchronous present enabled, at most one frame pending");
        Ok(Self { shared, thread: Some(thread) })
    }

    /// Wait until the pending present has returned. Returns its failure once.
    pub(super) fn wait(&self) -> Result<()> {
        let mut state = self.idle()?;
        match state.error.take() {
            Some(error) => Err(error.into()),
            None => Ok(()),
        }
    }

    /// Present the frame just executed. Call `wait` first.
    pub(super) fn submit(&self) {
        let mut state = self.shared.lock();
        debug_assert!(!state.pending);
        state.pending = true;
        self.shared.wake.notify_all();
    }

    fn idle(&self) -> Result<MutexGuard<'_, State>> {
        let mut state = self.shared.lock();
        while state.pending {
            // A thread that is gone, ended at process exit, never finishes its present.
            if self.thread.as_ref().is_none_or(JoinHandle::is_finished) {
                return Err(E_FAIL.into());
            }
            state =
                self.shared.wake.wait_timeout(state, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner()).0;
        }
        Ok(state)
    }
}

impl Drop for PresentThread {
    /// Lets the pending present finish, then releases the thread's chain
    /// reference before `SwapChain` releases its own.
    fn drop(&mut self) {
        // Without a stop, `idle` has found the thread already gone.
        if let Ok(mut state) = self.idle() {
            state.stop = true;
        }
        self.shared.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(shared: &Shared, presenter: &impl Presenter) {
    let mut state = shared.lock();
    loop {
        if state.pending {
            drop(state);
            let status = presenter.present();
            state = shared.lock();
            if status.is_err() && state.error.is_none() {
                state.error = Some(status);
            }
            state.pending = false;
            shared.wake.notify_all();
        } else if state.stop {
            return;
        } else {
            state = shared.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(test)]
#[path = "../tests/present/async_present.rs"]
mod tests;
