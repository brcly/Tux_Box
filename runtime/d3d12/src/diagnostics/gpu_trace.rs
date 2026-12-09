//! `TUXBOX_TRACE_GPU_FAULT=1`: say which draws and dispatches the GPU had
//! started and not finished when the device was lost.
//!
//! Each one is bracketed by two immediate writes into a ring in system memory:
//! one as the command processor reaches it, one once the work before it is done.
//! A fault stops the second from landing, and the memory outlives the device.
//! The driver may not report the loss before a title gives up, so the report is
//! also written when no marker has changed for a while.
//!
//! Titles also name their own passes with PIX events. The innermost name is
//! read when a command is recorded, so the report can print the title's name
//! for the range instead of only TuxBox's kind and shader.
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// Commands kept. A frame of the title records well under this many.
const SLOTS: usize = 1 << 20;
/// Unfinished commands named in the report, oldest first.
const REPORTED: usize = 48;
/// Seconds without a marker changing before the unfinished commands are named.
const QUIET: u32 = 8;
/// Reports of a quiet GPU, in case a long dispatch looks like a hang at first.
const QUIET_REPORTS: u32 = 4;
/// Nested PIX events kept per handle. A title's names are short and shallow.
const MARKER_DEPTH: usize = 32;
/// Characters kept from one PIX event name.
const MARKER_CHARS: usize = 256;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TUXBOX_TRACE_GPU_FAULT").as_deref() == Ok("1"))
}

/// Whether a marker name is worth keeping: tracing names commands, and tests
/// check the names without a GPU.
fn markers_wanted() -> bool {
    enabled() || cfg!(test)
}

/// A pipeline's name for fault tracing or GPU timing, kept only while either is on.
pub(crate) fn name(label: &str) -> Option<Arc<str>> {
    (enabled() || crate::gpu_timing::enabled()).then(|| Arc::from(label))
}

/// The PIX events open on one command list or queue, innermost last. A frame
/// without a decodable name keeps its place with `None`, so `end` closes the
/// range that was opened whatever the text said.
struct MarkerStack {
    owner: usize,
    names: Vec<Option<Arc<str>>>,
}

static MARKERS: Mutex<Vec<MarkerStack>> = Mutex::new(Vec::new());

fn with_markers<R>(owner: usize, change: impl FnOnce(&mut Option<MarkerStack>) -> R) -> R {
    let mut stacks = MARKERS.lock().unwrap_or_else(|poison| poison.into_inner());
    let at = stacks.iter().position(|stack| stack.owner == owner);
    let mut stack = at.map(|at| stacks.remove(at));
    let result = change(&mut stack);
    if let Some(stack) = stack
        && !stack.names.is_empty()
    {
        stacks.push(stack);
    }
    result
}

fn marker_name(name: &str) -> Option<Arc<str>> {
    let name: String = name.trim_matches('\0').chars().take(MARKER_CHARS).collect();
    (!name.is_empty()).then(|| Arc::from(name.as_str()))
}

/// Open a named range on `owner`, as `PIXBeginEvent` does.
pub(crate) fn begin_marker(owner: usize, name: Option<&str>) {
    if !markers_wanted() {
        return;
    }
    let name = name.and_then(marker_name);
    with_markers(owner, |stack| {
        let stack = stack.get_or_insert(MarkerStack { owner, names: Vec::new() });
        if stack.names.len() < MARKER_DEPTH {
            stack.names.push(name);
        }
    });
}

/// Name the range `owner` is in, as `PIXSetMarker` does. Replace the innermost
/// name when a range is open; otherwise keep the name as a standalone one.
pub(crate) fn set_marker(owner: usize, name: Option<&str>) {
    if !markers_wanted() {
        return;
    }
    // A blob this decoder does not know must not erase a name a known one set.
    let Some(name) = name.and_then(marker_name) else { return };
    let name = Some(name);
    with_markers(owner, |stack| {
        let stack = stack.get_or_insert(MarkerStack { owner, names: Vec::new() });
        match stack.names.last_mut() {
            Some(open) => *open = name,
            None => stack.names.push(name),
        }
    });
}

/// Close the innermost range on `owner`, as `PIXEndEvent` does.
pub(crate) fn end_marker(owner: usize) {
    if !markers_wanted() {
        return;
    }
    with_markers(owner, |stack| {
        if let Some(stack) = stack {
            stack.names.pop();
        }
    });
}

/// Forget every range on `owner`, for a list that is being reset.
pub(crate) fn clear_markers(owner: usize) {
    if !markers_wanted() {
        return;
    }
    with_markers(owner, |stack| *stack = None);
}

/// The innermost named range `owner` is in.
pub(crate) fn current_marker(owner: usize) -> Option<Arc<str>> {
    if !markers_wanted() {
        return None;
    }
    let stacks = MARKERS.lock().unwrap_or_else(|poison| poison.into_inner());
    stacks.iter().find(|stack| stack.owner == owner)?.names.iter().rev().flatten().next().cloned()
}

#[derive(Clone, Default)]
struct Command {
    id: u32,
    list: usize,
    native: usize,
    submissions: u8,
    kind: &'static str,
    pipeline: Option<Arc<str>>,
    /// The title's innermost PIX event when the command was recorded.
    marker: Option<Arc<str>>,
}

struct Ring {
    _buffer: ID3D12Resource,
    address: u64,
    /// The persistent mapping: `SLOTS` pairs of started and finished ids.
    words: usize,
    commands: Mutex<Vec<Command>>,
    next: AtomicU32,
}

static RING: OnceLock<Option<Ring>> = OnceLock::new();
static REPORTED_LOST: AtomicBool = AtomicBool::new(false);

/// Report unfinished draws and dispatches immediately when device loss is
/// observed on a submission or publication thread, before the title aborts.
pub(crate) fn flush_on_device_lost(why: &str) {
    if enabled() && !REPORTED_LOST.swap(true, Ordering::AcqRel) {
        let _ = report(why, true);
    }
}

impl Ring {
    /// The two marker words of the slot `id` uses.
    fn slot(&self, id: u32) -> (u32, u32) {
        let words = self.words as *const u32;
        let slot = id as usize % SLOTS;
        // SAFETY: the slot lies in the persistent mapping.
        unsafe { (words.add(2 * slot).read_volatile(), words.add(2 * slot + 1).read_volatile()) }
    }

    /// A value that changes when any marker lands.
    fn fingerprint(&self) -> u64 {
        (0..u32::try_from(SLOTS).expect("2^20 slots")).fold(0u64, |sum, id| {
            let (started, finished) = self.slot(id);
            sum.wrapping_mul(31).wrapping_add(u64::from(started) << 32 | u64::from(finished))
        })
    }
}

fn create(device: &ID3D12Device) -> windows::core::Result<Ring> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (SLOTS * 8) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: D3D12 only borrows the descriptions during creation.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut buffer,
        )?;
    }
    let buffer = buffer.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))?;
    crate::device::charges::committed(device, &buffer, &heap, crate::device::charges::Category::Diagnostics);
    let mut mapped = core::ptr::null_mut();
    // SAFETY: the mapping lasts as long as the ring, which is never dropped.
    unsafe { buffer.Map(0, None, Some(&mut mapped))? };
    // SAFETY: the whole buffer is mapped and no list names it yet.
    unsafe { core::ptr::write_bytes(mapped.cast::<u8>(), 0, SLOTS * 8) };
    Ok(Ring {
        // SAFETY: the resource is live; the call only reads its GPU address.
        address: unsafe { buffer.GetGPUVirtualAddress() },
        _buffer: buffer,
        words: mapped.addr(),
        commands: Mutex::new(vec![Command::default(); SLOTS]),
        next: AtomicU32::new(1),
    })
}

fn watch(device: ID3D12Device) {
    struct Watched(ID3D12Device);
    // SAFETY: D3D12 devices are free-threaded.
    unsafe impl Send for Watched {}
    let watched = Watched(device);
    let spawned = std::thread::Builder::new().name("TuxBox GPU fault trace".into()).spawn(move || {
        let watched = watched;
        // TUXBOX_GPU_SAMPLE=1 samples what the GPU is running instead.
        if std::env::var_os("TUXBOX_GPU_SAMPLE").is_some_and(|v| v == "1") {
            return sample_running(&watched.0);
        }
        let (mut last, mut quiet, mut reports) = (0, 0, 0);
        loop {
            std::thread::sleep(Duration::from_secs(1));
            // SAFETY: the thread holds a reference on the device.
            if let Err(error) = unsafe { watched.0.GetDeviceRemovedReason() } {
                flush_on_device_lost(&format!("device lost ({:#010x})", error.code().0));
                return;
            }
            let Some(Some(ring)) = RING.get() else { continue };
            let now = ring.fingerprint();
            quiet = if now == last { quiet + 1 } else { 0 };
            last = now;
            if quiet == QUIET && reports < QUIET_REPORTS && report(&format!("no marker changed for {QUIET}s"), false) {
                reports += 1;
            }
        }
    });
    if spawned.is_err() {
        crate::diagnostics::log("GPU fault trace: no watching thread");
    }
}

// With TUXBOX_GPU_SAMPLE=1: every 50 ms, count the draws and dispatches started and not finished
// among the newest 65,536, by kind, pipeline and marker; log the top 15 every 5 s.
fn sample_running(device: &ID3D12Device) {
    use std::collections::HashMap;
    const RECENT: u32 = 1 << 16;
    let mut counts: HashMap<String, u32> = HashMap::new();
    let (mut samples, mut busy) = (0u32, 0u32);
    let mut since = std::time::Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: the caller's thread holds a reference on the device.
        if let Err(error) = unsafe { device.GetDeviceRemovedReason() } {
            flush_on_device_lost(&format!("device lost ({:#010x})", error.code().0));
            return;
        }
        let Some(Some(ring)) = RING.get() else { continue };
        let next = ring.next.load(Ordering::Relaxed);
        let first = next.saturating_sub(RECENT).max(1);
        let running = unfinished(first..next, |id| ring.slot(id));
        samples += 1;
        if !running.is_empty() {
            busy += 1;
            let commands = ring.commands.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen = std::collections::HashSet::new();
            for id in running {
                let c = &commands[id as usize % SLOTS];
                if c.id != id {
                    continue;
                }
                let key = format!(
                    "{} {} in \"{}\"",
                    c.kind,
                    c.pipeline.as_deref().unwrap_or("unnamed"),
                    c.marker.as_deref().unwrap_or("")
                );
                if seen.insert(key.clone()) {
                    *counts.entry(key).or_default() += 1;
                }
            }
        }
        if since.elapsed() >= Duration::from_secs(5) {
            let mut top: Vec<_> = counts.drain().collect();
            top.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
            crate::diagnostics::log(&format!("GPU sample: {busy} of {samples} samples had work running"));
            for (key, n) in top.iter().take(15) {
                crate::diagnostics::log(&format!(
                    "GPU sample: {:5.1}% {key}",
                    f64::from(*n) * 100.0 / f64::from(samples)
                ));
            }
            (samples, busy) = (0, 0);
            since = std::time::Instant::now();
        }
    }
}

fn ring(list: &ID3D12GraphicsCommandList) -> Option<&'static Ring> {
    RING.get_or_init(|| {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the list is live while it records.
        unsafe { list.GetDevice(&mut device) }.ok()?;
        let device = device?;
        match create(&device) {
            Ok(ring) => {
                crate::diagnostics::log("GPU fault trace: marking every draw and dispatch");
                watch(device);
                Some(ring)
            }
            Err(error) => {
                crate::diagnostics::log(&format!("GPU fault trace: no marker buffer: {error:?}"));
                None
            }
        }
    })
    .as_ref()
}

fn write(list: &ID3D12GraphicsCommandList2, address: u64, value: u32, mode: D3D12_WRITEBUFFERIMMEDIATE_MODE) {
    let parameter = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: address, Value: value };
    // SAFETY: one parameter and one mode; the address lies in the ring.
    unsafe { list.WriteBufferImmediate(1, &parameter, Some(&mode)) };
}

/// Record `command` between its two markers.
pub(crate) fn around(
    list: &ID3D12GraphicsCommandList,
    owner: usize,
    kind: &'static str,
    pipeline: Option<&Arc<str>>,
    command: impl FnOnce(),
) {
    mark(list, owner, kind, pipeline, command);
}

fn mark(
    list: &ID3D12GraphicsCommandList,
    owner: usize,
    kind: &'static str,
    pipeline: Option<&Arc<str>>,
    command: impl FnOnce(),
) -> u32 {
    let marked = enabled().then(|| ring(list).zip(list.cast::<ID3D12GraphicsCommandList2>().ok())).flatten();
    let Some((ring, markers)) = marked else {
        command();
        return 0;
    };
    let id = ring.next.fetch_add(1, Ordering::Relaxed);
    let slot = id as usize % SLOTS;
    ring.commands.lock().unwrap_or_else(|e| e.into_inner())[slot] = Command {
        id,
        list: owner,
        native: list.as_raw().addr(),
        submissions: 0,
        kind,
        pipeline: pipeline.cloned(),
        marker: current_marker(owner),
    };
    let address = ring.address + (slot * 8) as u64;
    write(&markers, address, id, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
    command();
    write(&markers, address + 4, id, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
    id
}

const RECORDING: windows::core::GUID = windows::core::GUID::from_u128(0x33091cb6_7d25_429f_8d27_68138552aaba);

/// Record boundary markers only on direct and compute lists when both traces are enabled.
pub(crate) fn begin_list(list: &ID3D12GraphicsCommandList, ty: D3D12_COMMAND_LIST_TYPE) -> u32 {
    if enabled()
        && super::copy_trace::enabled()
        && matches!(ty, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
    {
        mark(list, list.as_raw().addr(), "list begin", None, || {})
    } else {
        0
    }
}

pub(crate) fn end_list(list: &ID3D12GraphicsCommandList, first: u32) {
    if first == 0 {
        return;
    }
    let last = mark(list, list.as_raw().addr(), "list end", None, || {});
    let ids = [first, last];
    // SAFETY: SetPrivateData copies both initialized words before returning.
    let _ = unsafe { list.SetPrivateData(&RECORDING, 8, Some(ids.as_ptr().cast())) };
}

#[derive(Clone)]
pub(crate) struct Submitted {
    native: usize,
    first: u32,
    last: u32,
}

pub(crate) fn submitted(list: &ID3D12CommandList) -> Submitted {
    let mut ids = [0u32; 2];
    let mut bytes = 8;
    // SAFETY: the buffer holds eight writable bytes and the caller owns the list.
    if unsafe { list.GetPrivateData(&RECORDING, &mut bytes, Some(ids.as_mut_ptr().cast())) }.is_err() || bytes != 8 {
        ids = [0, 0];
    }
    let [first, last] = ids;
    if last != 0
        && let Some(Some(ring)) = RING.get()
    {
        let mut commands = ring.commands.lock().unwrap_or_else(|e| e.into_inner());
        let tail = &mut commands[last as usize % SLOTS];
        if tail.id == last {
            tail.submissions = tail.submissions.saturating_add(1);
        }
    }
    Submitted { native: list.as_raw().addr(), first, last }
}

fn recording_state(first: u32, last: u32, start: (u32, u32), end: (u32, u32)) -> &'static str {
    if end.1 == last {
        "finished"
    } else if end.0 == last {
        "tail reached"
    } else if start.0 == first {
        "entered"
    } else {
        "unreached"
    }
}

impl Submitted {
    pub(crate) fn report(&self, queue: usize, batch: u64, index: usize) {
        let Self { native, first, last } = *self;
        let mut details = Vec::new();
        let state = if first == 0 || last < first {
            "unmarked"
        } else if let Some(Some(ring)) = RING.get() {
            let commands = ring.commands.lock().unwrap_or_else(|e| e.into_inner());
            let command = |id: u32| &commands[id as usize % SLOTS];
            if command(first).id != first || command(last).id != last || (last - first) as usize >= SLOTS {
                "overwritten"
            } else if command(last).submissions > 1 {
                "replayed"
            } else {
                let state = recording_state(first, last, ring.slot(first), ring.slot(last));
                if state == "entered" || state == "tail reached" {
                    let mut previous = None;
                    let mut next = None;
                    for id in first + 1..last {
                        let c = command(id);
                        if c.id != id || c.native != native {
                            continue;
                        }
                        let (started, finished) = ring.slot(id);
                        if finished == id {
                            previous = Some(c);
                        } else if started == id && details.len() < 8 {
                            details.push(("running", c.clone()));
                        } else if started != id && next.is_none() {
                            next = Some(c);
                        }
                    }
                    for (stage, c) in [("last finished", previous), ("first unreached", next)] {
                        if let Some(c) = c {
                            details.push((stage, c.clone()));
                        }
                    }
                }
                state
            }
        } else {
            "unmarked"
        };
        super::log(&format!(
            "copy trace: queue={queue:#x} #{batch} list[{index}]={native:#x} markers={first}..{last} {state}"
        ));
        for (stage, c) in details {
            super::log(&format!(
                "copy trace: #{batch} list[{index}] {stage} #{} {} {} {}",
                c.id,
                c.kind,
                c.pipeline.as_deref().unwrap_or(""),
                c.marker.as_deref().unwrap_or("")
            ));
        }
    }
}

/// The ids whose slot shows a start and no finish, oldest first. `slot` reads
/// the two marker words of a slot.
pub(crate) fn unfinished(ids: impl Iterator<Item = u32>, slot: impl Fn(u32) -> (u32, u32)) -> Vec<u32> {
    let mut found: Vec<u32> = ids
        .filter(|&id| {
            let (started, finished) = slot(id);
            id != 0 && started == id && finished != id
        })
        .collect();
    found.sort_unstable();
    found
}

/// Pipelines named per list in `lists_of`, most frequent first.
const LIST_PIPELINES: usize = 6;

/// One line per list holding unfinished commands, in the order the lists'
/// oldest commands come: how many, their ids, and each pipeline with how
/// often it ran. `found` is (id, list, kind, pipeline), oldest first. Unlike
/// the named commands, this covers all of them.
pub(crate) fn lists_of<'a>(found: impl IntoIterator<Item = (u32, usize, &'a str, Option<&'a str>)>) -> Vec<String> {
    struct List {
        list: usize,
        first: u32,
        last: u32,
        count: usize,
        pipelines: Vec<(String, usize)>,
    }
    let mut lists: Vec<List> = Vec::new();
    for (id, list, kind, pipeline) in found {
        let name = format!("{kind} {}", pipeline.unwrap_or("unnamed pipeline"));
        let at = match lists.iter().position(|entry| entry.list == list) {
            Some(at) => at,
            None => {
                lists.push(List { list, first: id, last: id, count: 0, pipelines: Vec::new() });
                lists.len() - 1
            }
        };
        let entry = &mut lists[at];
        entry.last = id;
        entry.count += 1;
        match entry.pipelines.iter_mut().find(|(seen, _)| *seen == name) {
            Some((_, count)) => *count += 1,
            None => entry.pipelines.push((name, 1)),
        }
    }
    lists
        .into_iter()
        .map(|mut entry| {
            // Stable, so equal counts keep the order they first ran in.
            entry.pipelines.sort_by_key(|entry| std::cmp::Reverse(entry.1));
            let mut named: Vec<String> =
                entry.pipelines.iter().take(LIST_PIPELINES).map(|(name, count)| format!("{name} x{count}")).collect();
            if entry.pipelines.len() > LIST_PIPELINES {
                named.push(format!("{} more pipelines", entry.pipelines.len() - LIST_PIPELINES));
            }
            format!(
                "list {:#x}: {} unfinished, #{}..#{}: {}",
                entry.list,
                entry.count,
                entry.first,
                entry.last,
                named.join(", ")
            )
        })
        .collect()
}

/// Name the unfinished commands. Returns whether there were any.
fn report(why: &str, always_log: bool) -> bool {
    let Some(Some(ring)) = RING.get() else { return false };
    let commands = ring.commands.lock().unwrap_or_else(|e| e.into_inner());
    let found = unfinished(commands.iter().map(|command| command.id), |id| ring.slot(id));
    if found.is_empty() {
        if always_log {
            crate::diagnostics::log(&format!(
                "GPU fault trace: {why}; 0 unfinished commands of {} recorded",
                ring.next.load(Ordering::Relaxed).saturating_sub(1)
            ));
        }
        return false;
    }
    crate::diagnostics::log(&format!(
        "GPU fault trace: {why}; {} commands started and not finished, of {} recorded",
        found.len(),
        ring.next.load(Ordering::Relaxed) - 1
    ));
    for id in found.iter().take(REPORTED) {
        let command = &commands[*id as usize % SLOTS];
        let marker = command.marker.as_deref().map_or_else(String::new, |name| format!(" in \"{name}\""));
        crate::diagnostics::log(&format!(
            "GPU fault trace: #{id} list {:#x} {} {}{marker}",
            command.list,
            command.kind,
            command.pipeline.as_deref().unwrap_or("unnamed pipeline")
        ));
    }
    let all = found.iter().map(|id| {
        let command = &commands[*id as usize % SLOTS];
        (*id, command.list, command.kind, command.pipeline.as_deref())
    });
    for line in lists_of(all) {
        crate::diagnostics::log(&format!("GPU fault trace: {line}"));
    }
    true
}

#[cfg(test)]
#[path = "../tests/diagnostics/gpu_trace.rs"]
mod tests;
