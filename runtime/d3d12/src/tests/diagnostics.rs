use super::*;

#[test]
fn reports_each_key_once_and_the_cap_once() {
    let seen = Seen::<String>::new(2);
    assert_eq!(seen.sight("a"), Sighting::New);
    assert_eq!(seen.sight("a"), Sighting::Repeat);
    assert_eq!(seen.sight("b"), Sighting::New);
    assert_eq!(seen.sight("c"), Sighting::Full);
    assert_eq!(seen.sight("d"), Sighting::Repeat);
    assert_eq!(seen.sight("b"), Sighting::Repeat);
}

#[test]
fn wait_until_fence_reached_retries_after_early_wakeup() {
    let values = [10u64, 10, 15, 20];
    let idx = std::cell::Cell::new(0usize);
    let early = std::cell::RefCell::new(Vec::new());
    let waits = std::cell::Cell::new(0u32);
    let res = wait_until_fence_reached::<()>(
        20,
        || {
            let i = idx.get();
            idx.set((i + 1).min(values.len() - 1));
            values[i]
        },
        || {
            waits.set(waits.get() + 1);
            Ok(())
        },
        |after| early.borrow_mut().push(after),
    );
    assert_eq!(res, Ok(()));
    assert_eq!(waits.get(), 2);
    assert_eq!(*early.borrow(), vec![10]);
}

#[test]
fn wait_until_fence_reached_exits_on_device_removed_sentinel() {
    let waits = std::cell::Cell::new(0u32);
    let res = wait_until_fence_reached::<()>(
        20,
        || u64::MAX,
        || {
            waits.set(waits.get() + 1);
            Ok(())
        },
        |_| panic!("should not trigger early wakeup"),
    );
    assert_eq!(res, Ok(()));
    assert_eq!(waits.get(), 0);
}
