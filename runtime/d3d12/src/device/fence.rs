//! A Series fence exposes a stable, CPU-readable address for the completed value.
use super::{Proxy, Slots, child_slots, unwrap};
use std::ffi::c_void;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};
use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, HANDLE, WAIT_FAILED};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
use windows::core::{HRESULT, Interface, Result};

pub(super) type State = OnceLock<Arc<Word>>;
type Fence = Proxy<ID3D12Fence, State>;

pub(super) struct Word {
    native: ID3D12Fence,
    value: AtomicU64,
}

struct Watch {
    word: Weak<Word>,
    target: Option<u64>,
}

struct Monitor {
    watches: Vec<Watch>,
    running: bool,
}

static MONITOR: Mutex<Monitor> = Mutex::new(Monitor { watches: Vec::new(), running: false });
// D3D12 can retain registrations past the release of a guest proxy. Keep the
// one shared notification handle valid for the lifetime of this provider.
static EVENT: LazyLock<Result<OwnedHandle>> = LazyLock::new(|| {
    // SAFETY: no security attributes or name; the event is new.
    let handle = unsafe { CreateEventW(None, false, false, None)? };
    // SAFETY: `handle` is the new event, owned by nothing else.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle.0) })
});

fn event() -> Result<HANDLE> {
    EVENT.as_ref().map(|e| HANDLE(e.as_raw_handle())).map_err(Clone::clone)
}

fn refresh(word: &Word) -> (u64, bool) {
    // SAFETY: the word's fence is live; the call only reads its value.
    let value = unsafe { word.native.GetCompletedValue() };
    // MONITORX waiters can wake on a write of the existing value as well.
    let changed = word.value.load(Ordering::Relaxed) != value;
    if changed {
        word.value.store(value, Ordering::Release);
    }
    (value, changed)
}

fn monitor() {
    let event = event().expect("completion event created before worker");
    loop {
        let mut any_changed = false;
        {
            let mut state = MONITOR.lock().unwrap_or_else(|e| e.into_inner());
            state.watches.retain_mut(|watch| {
                let Some(word) = watch.word.upgrade() else {
                    return false;
                };
                let (value, changed) = refresh(&word);
                any_changed |= changed;
                if let Some(next) = value.checked_add(1)
                    && watch.target != Some(next)
                {
                    // Normal queue progress wakes this thread immediately.
                    // SAFETY: the word's fence is live, and `event` is the provider's process-lifetime event.
                    watch.target = unsafe { word.native.SetEventOnCompletion(next, event) }.ok().map(|()| next);
                }
                true
            });
            if state.watches.is_empty() {
                state.running = false;
                if any_changed {
                    drop(state);
                    crate::commands::memory_wait::notify_waiters();
                }
                return;
            }
        }
        if any_changed {
            crate::commands::memory_wait::notify_waiters();
        }
        // D3D12 also permits rewinding a fence. Such a write cannot satisfy
        // an upward event threshold, so periodically reconcile it as well.
        // SAFETY: `event` is the provider's process-lifetime event.
        if unsafe { WaitForSingleObject(event, 16) } == WAIT_FAILED {
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
    }
}

fn address(this: &Fence) -> Result<*const u64> {
    let event = event()?;
    let mut state = MONITOR.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(word) = this.state.get() {
        let _ = refresh(word);
        return Ok(word.value.as_ptr());
    }
    let word = Arc::new(Word {
        native: this.native.clone(),
        // SAFETY: the native fence is live; the call only reads its value.
        value: AtomicU64::new(unsafe { this.native.GetCompletedValue() }),
    });
    if !state.running {
        std::thread::Builder::new().name("TuxBox fence completion".into()).spawn(monitor).map_err(|_| E_OUTOFMEMORY)?;
        state.running = true;
    }
    state.watches.push(Watch { word: Arc::downgrade(&word), target: None });
    let result = word.value.as_ptr();
    this.state.set(word).map_err(|_| E_FAIL)?;
    // SAFETY: `event` is the provider's process-lifetime event.
    unsafe { SetEvent(event)? };
    Ok(result)
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn cpu_address(this: &Fence) -> *const u64 {
    address(this).unwrap_or_else(|e| crate::proxy::fail_call(format_args!("fence completion address: {:?}", e.code())))
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn completed(this: &Fence) -> u64 {
    // SAFETY: the native fence is live; the call only reads its value.
    unsafe { this.native.GetCompletedValue() }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn on_completion(this: &Fence, value: u64, event: HANDLE) -> HRESULT {
    let host = &this.native;
    stalls::register(host, value);
    // SAFETY: the native fence is live, and the title's value and event pass through unchanged (the proxy
    // contract).
    unsafe { (host.vtable().SetEventOnCompletion)(host.as_raw(), value, event) }
}

/// Survey mode: report fence event registrations that stay incomplete, so a
/// title thread blocked on one can be traced to the fence and value it needs.
mod stalls {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
    use windows::core::Interface;

    struct Pending {
        fence: ID3D12Fence,
        value: u64,
        since: Instant,
        rva: usize,
        reported: bool,
    }
    static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

    pub(super) fn register(fence: &ID3D12Fence, value: u64) {
        if !crate::survey::enabled() {
            return;
        }
        static START: std::sync::Once = std::sync::Once::new();
        START.call_once(|| {
            let _ = std::thread::Builder::new().name("TuxBox fence stalls".into()).spawn(scan);
        });
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if pending.len() < 4096 {
            let rva = crate::survey::title_rva().unwrap_or(0);
            pending.push(Pending { fence: fence.clone(), value, since: Instant::now(), rva, reported: false });
        }
    }

    fn scan() {
        loop {
            std::thread::sleep(Duration::from_secs(5));
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: each pending fence is live; the call only reads its value.
            pending.retain(|p| unsafe { p.fence.GetCompletedValue() } < p.value);
            for p in pending.iter_mut().filter(|p| !p.reported && p.since.elapsed() > Duration::from_secs(10)) {
                p.reported = true;
                // SAFETY: the pending fence is live; the call only reads its value.
                let completed = unsafe { p.fence.GetCompletedValue() };
                let line = format!(
                    "survey: fence {:p} event for value {} still pending after {:?} (completed {completed}), registered from title RVA {:#x}",
                    p.fence.as_raw(),
                    p.value,
                    p.since.elapsed(),
                    p.rva
                );
                crate::diagnostics::log_once(&std::sync::Once::new(), || line);
            }
        }
    }
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
unsafe extern "system" fn signal(this: &Fence, value: u64) -> HRESULT {
    let host = &this.native;
    // A CPU signal can start queue work held at a wait for it, which must not
    // run beside a tile binding.
    // SAFETY: the native fence is live, and the call takes a value.
    let signalled = super::gpu_order::cpu_signal(|| unsafe { (host.vtable().Signal)(host.as_raw(), value) }.ok());
    let hr = signalled.map_or_else(|error| error.code(), |()| windows::Win32::Foundation::S_OK);
    if hr.is_ok() {
        if let Some(word) = this.state.get() {
            let _guard = MONITOR.lock().unwrap_or_else(|e| e.into_inner());
            let _ = refresh(word);
            if let Ok(event) = event() {
                // SAFETY: `event` is the provider's process-lifetime event.
                let _ = unsafe { SetEvent(event) };
            }
        }
        crate::commands::memory_wait::notify_waiters();
    }
    hr
}

pub(super) static TABLE: Slots<16> = {
    let mut slots = child_slots::<ID3D12Fence, State, 16>();
    slots[8] = crate::slot!(completed);
    slots[9] = crate::slot!(on_completion);
    slots[10] = crate::slot!(signal);
    slots[12] = crate::slot!(cpu_address);
    slots
};

/// # Safety
///
/// `object` must be null or a live guest COM object, and `owner` the guest device that would own it.
pub(super) unsafe fn native<'a>(object: *mut c_void, owner: *mut c_void) -> Option<&'a ID3D12Fence> {
    // SAFETY: `object` is null or a live COM object and `owner` the guest device (`# Safety`), and `TABLE` is
    // the fence proxies' table, as `unwrap` requires.
    unsafe { unwrap::<ID3D12Fence, State>(object, owner, &TABLE) }.map(|proxy| &proxy.native)
}
