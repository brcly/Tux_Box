use super::{Overlap, Span, classify};

#[test]
fn only_a_buffer_that_shares_writable_bytes_needs_a_handoff() {
    let image = Span { from: 0x1000, to: 0x1100, mapped: true, write: false };
    let read = Span { from: 0x1080, to: 0x1090, mapped: false, write: false };
    let writer = Span { write: true, ..read };
    let outside = Span { from: image.to, to: 0x1200, ..writer };
    assert_eq!(classify(vec![image, read], 1, vec![read]), Overlap::Independent);
    assert_eq!(classify(vec![image, outside], 1, vec![writer]), Overlap::QueueBacked);
    assert_eq!(classify(vec![image, writer], 1, vec![read]), Overlap::FixedOrMirroredBuffer);
    // A disjoint fixed descriptor in the same heap cannot turn an image/image
    // alias into a CPU-dependent one.
    assert_eq!(classify(vec![image, Span { write: true, ..image }, outside], 2, vec![]), Overlap::QueueBacked);
}
