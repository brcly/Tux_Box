//! The PIX event entries of both command interfaces. A title that names its
//! work must not abort, and the name must reach the device-lost report.
use super::*;
use crate::commands::{DEVICE11_LIST_SLOTS, DEVICE11_QUEUE_SLOTS, QUEUE_SLOTS};
use crate::diagnostics::gpu_trace;
use core::ptr::NonNull;

type InsertGpuMarker = unsafe extern "system" fn(*mut c_void, u8, *const c_void, u32);
type InsertTimingMarker = unsafe extern "system" fn(*mut c_void, u8);
type QueueEvent = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32);
type QueueEnd = unsafe extern "system" fn(*mut c_void);
type Capture = unsafe extern "system" fn(*mut c_void, u32, *const u16) -> HRESULT;
type EndCapture = unsafe extern "system" fn(*mut c_void) -> HRESULT;

fn entry<F: Copy>(slots: &[crate::proxy::Slot], slot: usize) -> F {
    // SAFETY: the table entry has the signature `F` the caller asked for.
    unsafe { core::mem::transmute_copy(&slots[slot]) }
}

/// One PIX event blob as `InsertGpuMarker` carries it: a header qword with the
/// size in qwords and the event type, the colour, then the NUL-terminated name.
fn event(kind: u8, name: &str) -> Vec<u64> {
    let mut words = vec![0u64, 0x00ff_00ff];
    let mut name = name.as_bytes().to_vec();
    name.push(0);
    while !name.len().is_multiple_of(8) {
        name.push(0);
    }
    for chunk in name.chunks_exact(8) {
        words.push(u64::from_le_bytes(chunk.try_into().expect("eight bytes")));
    }
    let size = words.len() as u64;
    words[0] = size | (u64::from(kind) << 7) | (EVENT_STRING_IS_ANSI << 12);
    words
}

fn send(blob: &[u64]) -> (*const c_void, u32) {
    (blob.as_ptr().cast(), (blob.len() * 8) as u32)
}

#[test]
#[cfg_attr(miri, ignore = "compares function addresses, which Miri makes distinct per use")]
fn both_interfaces_put_markers_in_their_reference_slots() {
    assert_eq!(DEVICE11_LIST_SLOTS[59] as usize, crate::slot!(insert_gpu_marker) as usize);
    assert_eq!(DEVICE11_LIST_SLOTS[60] as usize, crate::slot!(insert_timing_marker) as usize);
    assert_ne!(DEVICE11_LIST_SLOTS[59] as usize, DEVICE11_LIST_SLOTS[61] as usize, "slot 59 is ExecuteIndirect");
    for (slot, entry) in [
        (11, crate::slot!(queue_set_marker)),
        (12, crate::slot!(queue_begin_event)),
        (13, crate::slot!(queue_end_event)),
        (14, crate::slot!(insert_gpu_marker)),
        (15, crate::slot!(insert_timing_marker)),
        (20, crate::slot!(capture_next_frame)),
        (21, crate::slot!(begin_capture)),
        (22, crate::slot!(end_capture)),
    ] {
        assert_eq!(DEVICE11_QUEUE_SLOTS[slot] as usize, entry as usize, "queue slot {slot}");
    }
    for (slot, entry) in [
        (11, crate::slot!(queue_set_marker)),
        (12, crate::slot!(queue_begin_event)),
        (13, crate::slot!(queue_end_event)),
    ] {
        assert_eq!(QUEUE_SLOTS[slot] as usize, entry as usize, "older queue slot {slot}");
    }
}

#[test]
fn the_decoder_reads_wide_names() {
    let mut words = vec![0u64, 0];
    let mut units: Vec<u16> = "Wide pass".encode_utf16().collect();
    units.push(0);
    while !units.len().is_multiple_of(4) {
        units.push(0);
    }
    for chunk in units.chunks_exact(4) {
        words.push(
            u64::from(chunk[0]) | u64::from(chunk[1]) << 16 | u64::from(chunk[2]) << 32 | u64::from(chunk[3]) << 48,
        );
    }
    let size = words.len() as u64;
    // No "string is ANSI" bit, so the name is UTF-16.
    words[0] = size | (u64::from(EVENT_BEGIN) << 7);
    let event = unsafe { decode_event(words.as_ptr().cast(), (words.len() * 8) as u32) }.expect("wide event");
    assert_eq!(event.kind, EVENT_BEGIN);
    assert_eq!(event.text.as_deref(), Some("Wide pass"));
}

#[test]
fn list_marker_entries_keep_the_title_name_and_survive() {
    let list = NonNull::<u8>::dangling().as_ptr().cast::<c_void>();
    gpu_trace::clear_markers(list.addr());
    let insert: InsertGpuMarker = entry(&DEVICE11_LIST_SLOTS, 59);
    let timing: InsertTimingMarker = entry(&DEVICE11_LIST_SLOTS, 60);

    let blob = event(EVENT_BEGIN, "Shadow pass");

    let (data, size) = send(&blob);
    unsafe { insert(list, EVENT_BEGIN, data, size) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Shadow pass"));

    let blob = event(EVENT_BEGIN, "Light pass");

    let (data, size) = send(&blob);
    unsafe { insert(list, EVENT_BEGIN, data, size) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Light pass"));

    unsafe { timing(list, EVENT_END) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Shadow pass"));

    let blob = event(EVENT_SET_MARKER, "Frame 12");

    let (data, size) = send(&blob);
    unsafe { insert(list, EVENT_SET_MARKER, data, size) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Frame 12"));

    // A blob of an unknown shape still opens and closes its range by opcode.
    let unknown = [u64::MAX, 0];
    unsafe { insert(list, EVENT_BEGIN, unknown.as_ptr().cast(), 16) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Frame 12"));
    unsafe { timing(list, EVENT_END) };
    assert_eq!(gpu_trace::current_marker(list.addr()).as_deref(), Some("Frame 12"));

    unsafe { timing(list, EVENT_END) };
    assert_eq!(gpu_trace::current_marker(list.addr()), None);
    gpu_trace::clear_markers(list.addr());
}

#[test]
fn queue_marker_and_capture_entries_survive() {
    let queue = NonNull::<u64>::dangling().as_ptr().cast::<c_void>();
    gpu_trace::clear_markers(queue.addr());
    let set_marker: QueueEvent = entry(&DEVICE11_QUEUE_SLOTS, 11);
    let begin_event: QueueEvent = entry(&DEVICE11_QUEUE_SLOTS, 12);
    let end_event: QueueEnd = entry(&DEVICE11_QUEUE_SLOTS, 13);
    let insert: InsertGpuMarker = entry(&DEVICE11_QUEUE_SLOTS, 14);
    let timing: InsertTimingMarker = entry(&DEVICE11_QUEUE_SLOTS, 15);

    let blob = event(EVENT_SET_MARKER, "Frame 12");

    let (data, size) = send(&blob);
    unsafe { set_marker(queue, 0, data, size) };
    assert_eq!(gpu_trace::current_marker(queue.addr()).as_deref(), Some("Frame 12"));

    let blob = event(EVENT_BEGIN, "World pass");

    let (data, size) = send(&blob);
    unsafe { begin_event(queue, 0, data, size) };
    assert_eq!(gpu_trace::current_marker(queue.addr()).as_deref(), Some("World pass"));

    unsafe { end_event(queue) };
    assert_eq!(gpu_trace::current_marker(queue.addr()).as_deref(), Some("Frame 12"));

    let blob = event(EVENT_BEGIN, "Sub pass");

    let (data, size) = send(&blob);
    unsafe { insert(queue, EVENT_BEGIN, data, size) };
    assert_eq!(gpu_trace::current_marker(queue.addr()).as_deref(), Some("Sub pass"));
    unsafe { timing(queue, EVENT_END) };
    assert_eq!(gpu_trace::current_marker(queue.addr()).as_deref(), Some("Frame 12"));

    let path = [u32::from(b'x' as u16), 0];
    let next_frame: Capture = entry(&DEVICE11_QUEUE_SLOTS, 20);
    let begin_capture: Capture = entry(&DEVICE11_QUEUE_SLOTS, 21);
    let end_capture: EndCapture = entry(&DEVICE11_QUEUE_SLOTS, 22);
    let mut results = [E_NOTIMPL; 3];
    results[0] = unsafe { next_frame(queue, 0, path.as_ptr().cast()) };
    results[1] = unsafe { begin_capture(queue, 0, path.as_ptr().cast()) };
    results[2] = unsafe { end_capture(queue) };
    for result in results {
        assert_eq!(result, E_NOTIMPL);
    }
    gpu_trace::clear_markers(queue.addr());
}
