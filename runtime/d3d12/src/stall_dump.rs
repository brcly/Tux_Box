//! Where the title's threads spend their time, for finding what holds a frame
//! back. `perf` cannot attach inside Proton's container, so this samples from
//! inside the process.
//!
//! - `TUXBOX_STACK_SAMPLE=1`: every 50 ms, suspend each thread and walk its
//!   stack with its own `.pdata` lookup (walking after resume crashed the
//!   title), and log each thread's six commonest stacks every 10 s
//!   (`TUXBOX_STACK_SAMPLE_TOP` for more). A stack
//!   is keyed by its innermost frames, the title's innermost frame and up to
//!   ten TuxBox frames as module offsets; name those with a link map of the
//!   same DLL.
//! - `TUXBOX_STALL_DUMP=1`: when no frame is presented for 4 s, or for
//!   `TUXBOX_STALL_DUMP_MS`, log every thread's stack and what each queue
//!   still has to run (at most 20 times).
#![allow(clippy::undocumented_unsafe_blocks, clippy::cast_possible_truncation, missing_docs)]

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FLAGS, GetThreadContext, RtlPcToFileHeader, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

const CONTEXT_FULL_AMD64: u32 = 0x0010_000B;

pub(crate) fn start() {
    if std::env::var("TUXBOX_STACK_SAMPLE").ok().as_deref() == Some("1") {
        static SAMPLING: std::sync::Once = std::sync::Once::new();
        SAMPLING.call_once(|| {
            let _ = std::thread::Builder::new().name("tuxbox-stack-sample".into()).spawn(sample_loop);
        });
    }
    if std::env::var("TUXBOX_STALL_DUMP").ok().as_deref() != Some("1") {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("tuxbox-stall-dump".into()).spawn(|| {
            let threshold = Duration::from_millis(
                std::env::var("TUXBOX_STALL_DUMP_MS").ok().and_then(|ms| ms.trim().parse().ok()).unwrap_or(4000),
            );
            let mut last = 0;
            let mut since = Instant::now();
            let mut dumps = 0;
            loop {
                std::thread::sleep(Duration::from_millis(100));
                let frame = crate::device::placement::FRAME.load(Ordering::Relaxed);
                if frame != last {
                    last = frame;
                    since = Instant::now();
                    continue;
                }
                if frame > 100 && since.elapsed() >= threshold && dumps < 20 {
                    crate::diagnostics::log(&format!(
                        "stall dump: no present for {} ms after frame {frame}",
                        since.elapsed().as_millis()
                    ));
                    dump();
                    crate::commands::queue_trace_report();
                    for line in crate::device::gpu_order::report() {
                        crate::diagnostics::log(&line);
                    }
                    dumps += 1;
                    since = Instant::now();
                }
            }
        });
    });
}

#[repr(C, align(16))]
struct Aligned(CONTEXT);

fn threads() -> Vec<u32> {
    let me = unsafe { GetCurrentThreadId() };
    let pid = unsafe { GetCurrentProcessId() };
    let Ok(snapshot) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) }) else { return Vec::new() };
    let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
    let mut ids = Vec::new();
    if unsafe { Thread32First(snapshot, &mut entry) }.is_ok() {
        loop {
            if entry.th32OwnerProcessID == pid && entry.th32ThreadID != me {
                ids.push(entry.th32ThreadID);
            }
            if unsafe { Thread32Next(snapshot, &mut entry) }.is_err() {
                break;
            }
        }
    }
    let _ = unsafe { CloseHandle(snapshot) };
    ids
}

/// A loaded module's code range and its unwind table (`.pdata`), read before
/// any thread is suspended so the walk itself takes no lock.
struct Module {
    base: u64,
    end: u64,
    table: u64,
    count: usize,
}

fn modules() -> Vec<Module> {
    use windows::Win32::System::Diagnostics::ToolHelp::{
        MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
    };
    let Ok(snapshot) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0) }) else { return Vec::new() };
    let mut entry = MODULEENTRY32W { dwSize: size_of::<MODULEENTRY32W>() as u32, ..Default::default() };
    let mut found = Vec::new();
    if unsafe { Module32FirstW(snapshot, &mut entry) }.is_ok() {
        loop {
            let base = entry.modBaseAddr as u64;
            let end = base + u64::from(entry.modBaseSize);
            // SAFETY: a loaded image starts with DOS and PE32+ headers.
            unsafe {
                let nt = base + u64::from((base as *const u8).add(0x3c).cast::<u32>().read_unaligned());
                // Optional header at nt+24; data directory 3 (exception) at offset 112 + 3*8.
                let dir = (nt + 24 + 112 + 24) as *const u32;
                let (rva, size) = (dir.read_unaligned(), dir.add(1).read_unaligned());
                if rva != 0 && size >= 12 {
                    found.push(Module { base, end, table: base + u64::from(rva), count: size as usize / 12 });
                }
            }
            if unsafe { Module32NextW(snapshot, &mut entry) }.is_err() {
                break;
            }
        }
    }
    let _ = unsafe { CloseHandle(snapshot) };
    found
}

/// The unwind entry covering `pc`, by binary search in its module's table.
fn lookup(modules: &[Module], pc: u64) -> Option<(u64, u64)> {
    let module = modules.iter().find(|m| (m.base..m.end).contains(&pc))?;
    let rva = (pc - module.base) as u32;
    let (mut lo, mut hi) = (0usize, module.count);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = module.table + mid as u64 * 12;
        // SAFETY: the entry lies in the module's mapped exception directory.
        let (begin, end) =
            unsafe { ((entry as *const u32).read_unaligned(), (entry as *const u32).add(1).read_unaligned()) };
        if rva < begin {
            hi = mid;
        } else if rva >= end {
            lo = mid + 1;
        } else {
            return Some((module.base, entry));
        }
    }
    None
}

/// Walk `id`'s stack while it is suspended: no allocation and no loader lock, so a
/// thread suspended while holding the heap or loader lock cannot block the walk.
fn stack_of(id: u32, modules: &[Module], frames: &mut [u64; 24]) -> usize {
    let Ok(thread) =
        (unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, false, id) })
    else {
        return 0;
    };
    let mut context = Aligned(CONTEXT { ContextFlags: CONTEXT_FLAGS(CONTEXT_FULL_AMD64), ..Default::default() });
    let mut count = 0;
    unsafe {
        if SuspendThread(thread) != u32::MAX {
            if GetThreadContext(thread, &mut context.0).is_ok() {
                let c = &mut context.0;
                while count < frames.len() {
                    let pc = c.Rip;
                    if pc == 0 {
                        break;
                    }
                    frames[count] = pc;
                    count += 1;
                    match lookup(modules, pc) {
                        Some((base, entry)) => {
                            let mut handler = core::ptr::null_mut();
                            let mut frame = 0u64;
                            RtlVirtualUnwind(
                                UNW_FLAG_NHANDLER,
                                base,
                                pc,
                                entry as *const _,
                                c,
                                &mut handler,
                                &mut frame,
                                None,
                            );
                        }
                        None => {
                            // A leaf, or code without unwind data: only a leaf is safe to step.
                            if !modules.iter().any(|m| (m.base..m.end).contains(&pc)) {
                                break;
                            }
                            let Some(ret) = read_u64(c.Rsp) else { break };
                            c.Rip = ret;
                            c.Rsp += 8;
                        }
                    }
                    if c.Rip == pc {
                        break;
                    }
                }
            }
            ResumeThread(thread);
        }
        let _ = CloseHandle(thread);
    }
    count
}

/// Every 50 ms, a short key per thread: two innermost frames, the first title frame and the
/// first TuxBox frame. Every 10 s, each thread with a title frame logs its four commonest keys.
fn sample_loop() {
    use std::collections::HashMap;
    let mut counts: HashMap<u32, HashMap<String, u32>> = HashMap::new();
    let mut ids = Vec::new();
    let mut listed = Instant::now() - Duration::from_secs(10);
    let mut since = Instant::now();
    let mut rounds = 0u32;
    let mut loaded = Vec::new();
    let mut frames = [0u64; 24];
    // Stacks logged per thread every 10 s: `TUXBOX_STACK_SAMPLE_TOP`, or the
    // commonest 6. Work spread over many stacks needs more to show.
    let top = std::env::var("TUXBOX_STACK_SAMPLE_TOP").ok().and_then(|text| text.parse().ok()).unwrap_or(6);
    // Keep out of the start-up burst of thread creation.
    while crate::device::placement::FRAME.load(Ordering::Relaxed) < 300 {
        std::thread::sleep(Duration::from_secs(1));
    }
    crate::diagnostics::log("stack sample: started");
    loop {
        std::thread::sleep(Duration::from_millis(50));
        if listed.elapsed() >= Duration::from_secs(2) {
            // Only threads seen in two listings in a row: none is still starting.
            let now = threads();
            ids = now
                .iter()
                .copied()
                .filter(|id| ids.contains(id) || listed.elapsed() > Duration::from_secs(9))
                .collect();
            if ids.is_empty() {
                ids = now;
            }
            loaded = modules();
            listed = Instant::now();
        }
        rounds += 1;
        for &id in &ids {
            let count = stack_of(id, &loaded, &mut frames);
            if count == 0 {
                continue;
            }
            let names: Vec<String> = frames[..count].iter().map(|&pc| name(pc)).collect();
            // Also TuxBox's workers and the driver's queue threads, which hold
            // no title frame but are what a stalled frame often waits on.
            let worker = names.iter().any(|n| n.starts_with("d3d12_xs.dll+") || n.starts_with("d3d12core.dll+"));
            let title = match names.iter().find(|n| n.starts_with("game_scarlett")) {
                Some(title) => title.as_str(),
                None if worker => "-",
                None => continue,
            };
            // Every TuxBox frame, innermost first, by module offset only.
            let ours: Vec<&str> = names.iter().filter_map(|n| n.strip_prefix("d3d12_xs.dll+")).take(10).collect();
            let ours = if ours.is_empty() { "-".to_owned() } else { ours.join(",") };
            let inner = names.iter().take(2).cloned().collect::<Vec<_>>().join(" ");
            let key = format!("{inner} | {title} | {ours}");
            *counts.entry(id).or_default().entry(key).or_default() += 1;
        }
        if since.elapsed() >= Duration::from_secs(10) {
            let mut busiest: Vec<_> = counts.drain().collect();
            busiest.sort_by_key(|(id, _)| *id);
            crate::diagnostics::log(&format!("stack sample: {rounds} rounds"));
            for (id, keys) in busiest {
                let mut keys: Vec<_> = keys.into_iter().collect();
                keys.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                for (key, n) in keys.iter().take(top) {
                    crate::diagnostics::log(&format!(
                        "stack sample tid {id:04x} {:5.1}% {key}",
                        f64::from(*n) * 100.0 / f64::from(rounds)
                    ));
                }
            }
            rounds = 0;
            since = Instant::now();
        }
    }
}

fn dump() {
    let loaded = modules();
    let mut frames = [0u64; 24];
    for id in threads() {
        let count = stack_of(id, &loaded, &mut frames);
        if count == 0 {
            continue;
        }
        let names: Vec<String> = frames[..count].iter().map(|&pc| name(pc)).collect();
        for (part, chunk) in names.chunks(6).enumerate() {
            crate::diagnostics::log(&format!("stall dump tid {id:04x} [{part}]: {}", chunk.join(" ")));
        }
    }
}

fn read_u64(at: u64) -> Option<u64> {
    // A thread's own stack stays mapped while it lives.
    (at != 0 && at.is_multiple_of(8)).then(|| unsafe { core::ptr::read_volatile(at as *const u64) })
}

fn name(pc: u64) -> String {
    let mut base = core::ptr::null_mut();
    unsafe { RtlPcToFileHeader(pc as *const _, &mut base) };
    if base.is_null() {
        return format!("{pc:#x}");
    }
    let mut buffer = [0u16; 260];
    let length = unsafe { GetModuleFileNameW(Some(windows::Win32::Foundation::HMODULE(base)), &mut buffer) } as usize;
    let path = String::from_utf16_lossy(&buffer[..length]);
    let module = path.rsplit(['\\', '/']).next().unwrap_or("?").to_owned();
    format!("{module}+{:#x}", pc - base as u64)
}
