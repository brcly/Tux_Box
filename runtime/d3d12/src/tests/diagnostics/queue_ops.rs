use super::*;

#[test]
fn operations_are_totalled_by_kind_and_listed_by_their_busiest_sites() {
    let lease = Location::caller();
    let tail = Location::caller();
    let mut window = Window::default();
    for _ in 0..3 {
        window.add(Op::Signal, lease, 1_000_000, 2_000_000);
    }
    window.add(Op::Signal, tail, 0, 1_000_000);
    window.add(Op::Execute, tail, 500_000, 4_000_000);
    window.add(Op::Wait, lease, 0, 0);

    let totals = window.by_op();
    assert_eq!(totals[0], (Op::Signal, Cost { count: 4, call_ns: 7_000_000, lock_ns: 3_000_000 }));
    assert_eq!(totals.len(), 3);

    let lines = window.lines(10.0, 2);
    assert_eq!(lines.len(), 3, "a totals line and the two busiest sites");
    assert!(lines[0].starts_with("queue ops 10.0s: signal 4 (7 ms, lock 3 ms);"), "{}", lines[0]);
    assert!(lines[0].contains("execute 1 (4 ms, lock 0 ms);"), "{}", lines[0]);
    assert!(lines[1].contains(&format!(":{} signal: 3 (6 ms, lock 3 ms)", lease.line())), "{}", lines[1]);
    assert!(lines.iter().all(|line| line.len() < 250));
}
