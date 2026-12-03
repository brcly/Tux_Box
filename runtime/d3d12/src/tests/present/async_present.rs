//! The present thread, driven with a fake swap chain.

use super::{PresentThread, Presenter};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL, S_OK};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::HRESULT;

#[derive(Clone)]
struct Fake {
    delay: Duration,
    statuses: Arc<Mutex<Vec<HRESULT>>>,
    presented: Arc<AtomicUsize>,
    presenting: Arc<AtomicBool>,
    panics: bool,
}

impl Fake {
    fn new(delay_ms: u64) -> Self {
        Self {
            delay: Duration::from_millis(delay_ms),
            statuses: Arc::default(),
            presented: Arc::default(),
            presenting: Arc::default(),
            panics: false,
        }
    }
}

impl Presenter for Fake {
    fn present(&self) -> HRESULT {
        assert!(!self.presenting.swap(true, Ordering::SeqCst), "presents overlap");
        assert!(!self.panics, "the present thread ended");
        std::thread::sleep(self.delay);
        self.presented.fetch_add(1, Ordering::SeqCst);
        self.presenting.store(false, Ordering::SeqCst);
        self.statuses.lock().unwrap().pop().unwrap_or(S_OK)
    }
}

#[test]
fn submit_returns_before_the_present_does() {
    let fake = Fake::new(60);
    let worker = PresentThread::start(fake.clone()).unwrap();
    let started = Instant::now();
    worker.wait().unwrap();
    worker.submit();
    assert!(started.elapsed() < Duration::from_millis(40));
    assert_eq!(fake.presented.load(Ordering::SeqCst), 0);
}

#[test]
fn wait_returns_once_the_pending_present_has() {
    let fake = Fake::new(20);
    let worker = PresentThread::start(fake.clone()).unwrap();
    for frame in 1..=4 {
        worker.wait().unwrap();
        worker.submit();
        worker.wait().unwrap();
        assert_eq!(fake.presented.load(Ordering::SeqCst), frame);
        assert!(!fake.presenting.load(Ordering::SeqCst));
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_failed_present_is_returned_once() {
    let fake = Fake::new(0);
    fake.statuses.lock().unwrap().push(DXGI_ERROR_DEVICE_REMOVED);
    let worker = PresentThread::start(fake).unwrap();
    worker.submit();
    assert_eq!(worker.wait().unwrap_err().code(), DXGI_ERROR_DEVICE_REMOVED);
    worker.wait().unwrap();
}

#[test]
fn status_codes_are_not_failures() {
    let fake = Fake::new(0);
    fake.statuses.lock().unwrap().push(DXGI_STATUS_OCCLUDED);
    let worker = PresentThread::start(fake).unwrap();
    worker.submit();
    worker.wait().unwrap();
}

#[test]
fn drop_finishes_the_present_and_releases_the_chain() {
    let fake = Fake::new(30);
    let worker = PresentThread::start(fake.clone()).unwrap();
    worker.submit();
    drop(worker);
    assert_eq!(fake.presented.load(Ordering::SeqCst), 1);
    // Only this test's reference is left: the thread has dropped its own.
    assert_eq!(Arc::strong_count(&fake.presented), 1);
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_thread_that_ended_mid_present_does_not_hang() {
    let fake = Fake { panics: true, ..Fake::new(0) };
    let worker = PresentThread::start(fake).unwrap();
    worker.submit();
    let started = Instant::now();
    assert_eq!(worker.wait().unwrap_err().code(), E_FAIL);
    drop(worker);
    assert!(started.elapsed() < Duration::from_secs(5));
}
