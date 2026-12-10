use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn counting(made: &Arc<AtomicUsize>, result: Option<u32>) -> Companion<u32> {
    let made = Arc::clone(made);
    Companion::deferred(Box::new(move || {
        made.fetch_add(1, Ordering::SeqCst);
        Ok(result.map(Arc::new))
    }))
}

#[test]
fn a_deferred_page_buffer_is_made_only_when_first_asked_for_and_only_once() {
    let made = Arc::new(AtomicUsize::new(0));
    let companion = counting(&made, Some(7));
    assert!(companion.planned());
    assert_eq!(made.load(Ordering::SeqCst), 0, "planned() must not make the buffer");
    assert_eq!(companion.get().map(|buffer| **buffer), Some(7));
    assert_eq!(companion.get().map(|buffer| **buffer), Some(7));
    assert_eq!(made.load(Ordering::SeqCst), 1);
    assert!(companion.planned());
}

#[test]
#[cfg_attr(miri, ignore = "calls GetErrorInfo, which Miri cannot emulate")]
fn a_deferred_page_buffer_the_host_cannot_give_leaves_the_texture_without_one() {
    let made = Arc::new(AtomicUsize::new(0));
    let absent = counting(&made, None);
    assert!(absent.planned());
    assert!(absent.get().is_none());
    assert!(!absent.planned());
    let failing: Companion<u32> =
        Companion::deferred(Box::new(|| Err(windows::Win32::Foundation::E_OUTOFMEMORY.into())));
    assert!(failing.get().is_none());
    assert!(!failing.planned());
    assert_eq!(made.load(Ordering::SeqCst), 1);
}

#[test]
fn concurrent_first_uses_make_one_page_buffer() {
    let made = Arc::new(AtomicUsize::new(0));
    let companion = Arc::new(counting(&made, Some(1)));
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let companion = Arc::clone(&companion);
            scope.spawn(move || assert!(companion.get().is_some()));
        }
    });
    assert_eq!(made.load(Ordering::SeqCst), 1);
}

#[test]
fn a_page_buffer_made_with_its_texture_is_reported_as_it_is() {
    assert!(Companion::Made(Some(Arc::new(1u32))).planned());
    assert!(!Companion::<u32>::Made(None).planned());
    assert!(Companion::<u32>::Made(None).get().is_none());
}
