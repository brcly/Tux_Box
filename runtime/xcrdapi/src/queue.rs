use super::*;
use crate::access::{BackingRun, acquire_physical_access, copy_to_runs};
use crate::{decode, diag};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::os::windows::io::{FromRawHandle, IntoRawHandle, OwnedHandle};
use std::sync::Condvar;
use std::sync::atomic::AtomicBool;
use std::thread::{self, JoinHandle};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows::Win32::System::Threading::{CreateEventW, GetCurrentProcess, ResetEvent, SetEvent};

#[implement(IQueue2)]
struct Queue {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    name: Option<CString>,
    source_type: u64,
    priority: i8,
    manual: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    capacity: usize,
    priority: usize,
    error_event: OwnedHandle,
}

struct State {
    entries: VecDeque<Entry>,
    ready: usize,
    processing: bool,
    closed: bool,
    error_count: u32,
    first_error: Option<Box<ErrorRecord>>,
    /// Tags and cancel flags of the reads taken off the queue and not yet
    /// finished, so a cancellation still reaches them.
    in_flight: Vec<(u64, Arc<AtomicBool>)>,
}

enum Entry {
    Read(Read),
    Status(Arc<[AtomicI32]>, usize),
    Signal(ID3D12Fence, u64),
    Event(OwnedHandle),
    Invalid(HRESULT, u32),
}

enum Source {
    File(FileRead, u64),
    Memory(usize),
}

struct Read {
    source: Source,
    /// Physical page tokens and the byte offset into the first page.
    pages: Option<(Vec<u64>, usize)>,
    dest: usize,
    capacity: usize,
    size: usize,
    /// Bytes between the zlib and BCPack stages.
    intermediate: usize,
    options: u64,
    tag: u64,
    cancelled: Arc<AtomicBool>,
}

/// Options that need the source staged and decoded before it is written.
const DECODED: u64 = decode::ZLIB | decode::BCPACK;

// Borrowed process buffer addresses are valid until queue completion by the
// DirectStorage contract. The file is retained independently of its COM object.
/// # Safety
///
/// `req` must be null or a readable request whose buffers stay valid until it
/// completes, as DirectStorage requires.
unsafe fn capture(queue_type: u64, req: *const Request) -> Result<Read, HRESULT> {
    // SAFETY: `req` is null or the caller's readable request (the contract).
    let req = unsafe { req.as_ref() }.ok_or(E_POINTER)?;
    const FROM_MEMORY: u64 = 1 << 22;
    // Bit 21: the destination is an array of 64 KiB physical page tokens,
    // written linearly from `page_offset` into the first page.
    const TO_PAGES: u64 = 1 << 21;
    if req.options & !(FROM_MEMORY | TO_PAGES | decode::ZLIB | decode::BCPACK) != 0 || !decode::supported(req.options) {
        return Err(E_NOTIMPL);
    }
    // Snapshot the page array now as a fallback if the title clears or frees
    // it after enqueueing; `page_tokens` reads the array again at run time and
    // prefers every live non-zero entry.
    let pages = if req.options & TO_PAGES != 0 {
        if req.destination.is_null() {
            return Err(E_INVALIDARG);
        }
        let offset = usize::from(req.page_offset);
        let count = (offset + req.destination_size as usize).div_ceil(65536);
        // SAFETY: with bit 21 set, the destination is the title's array of page tokens, one per 64 KiB page
        // of the destination range, valid until the request completes.
        let tokens = unsafe { core::slice::from_raw_parts(req.destination.cast::<u64>(), count) }.to_vec();
        Some((tokens, offset))
    } else {
        None
    };
    let memory = req.options & FROM_MEMORY != 0;
    if memory != (queue_type == 1)
        || req.destination.is_null()
        || req.source.is_null()
        || req.size == 0
        || req.destination_size == 0
        || (req.options & DECODED == 0 && req.size > req.destination_size)
        || (req.options & decode::ZLIB != 0 && req.options & decode::BCPACK != 0 && req.intermediate_size == 0)
    {
        return Err(E_INVALIDARG);
    }
    let source = if memory {
        Source::Memory(req.source as usize)
    } else {
        // SAFETY: for a file request the source is the title's file object or null; `from_raw_borrowed` takes
        // no reference.
        let file = unsafe { IUnknown::from_raw_borrowed(&req.source) }.ok_or(E_POINTER)?;
        let object = file.cast_object_ref::<StorageFile>().map_err(|e| e.code())?;
        Source::File(object.backing.capture()?, req.offset)
    };
    Ok(Read {
        source,
        pages,
        dest: req.destination as usize,
        capacity: req.destination_size as usize,
        size: req.size as usize,
        intermediate: req.intermediate_size as usize,
        options: req.options,
        tag: req.tag,
        cancelled: Arc::new(AtomicBool::new(false)),
    })
}

unsafe extern "system" {
    unsafe fn ReadFile(
        file: *mut c_void,
        output: *mut u8,
        size: u32,
        got: *mut u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    unsafe fn GetOverlappedResult(
        file: *mut c_void,
        overlapped: *const Overlapped,
        transferred: *mut u32,
        wait: i32,
    ) -> i32;
}

fn create_overlapped_event() -> Option<OwnedHandle> {
    // SAFETY: an unnamed manual-reset event with default security; the handle is owned once wrapped.
    unsafe { CreateEventW(None, true, false, None).ok().map(|h| OwnedHandle::from_raw_handle(h.0)) }
}

/// # Safety
///
/// `output` must be valid for `size` writable bytes for the duration of the call.
unsafe fn read_file_chunk_raw(
    file: &FileRead,
    offset: u64,
    output: *mut u8,
    size: usize,
    ov_event: Option<&OwnedHandle>,
) -> Result<usize, HRESULT> {
    let event_raw = if file.overlapped {
        ov_event.map_or(0usize, |h| {
            // SAFETY: `h` is a live event handle the caller owns.
            let _ = unsafe { ResetEvent(HANDLE(h.as_raw_handle())) };
            h.as_raw_handle() as usize
        })
    } else {
        0usize
    };
    let mut ov = Overlapped { offset, event: event_raw, ..Default::default() };
    let mut got = 0u32;
    let raw_handle = file.file.as_raw_handle();
    // SAFETY: `output` is valid for `size` writable bytes (the contract), and `got` and `ov` outlive the
    // call, which waits for an overlapped read below before `ov` goes.
    let success = unsafe {
        ReadFile(
            raw_handle,
            output,
            u32::try_from(size).expect("a request's size is a 32-bit field"),
            &mut got,
            &mut ov,
        )
    };
    if success == 0 {
        // SAFETY: reads this thread's last error; no arguments.
        let err = unsafe { GetLastError() };
        if file.overlapped && err == ERROR_IO_PENDING {
            // SAFETY: waits for the read started on `ov`, which is still alive.
            let waited = unsafe { GetOverlappedResult(raw_handle, &ov, &mut got, 1) };
            if waited == 0 {
                // SAFETY: as for the first `GetLastError`.
                return Err(HRESULT::from_win32(unsafe { GetLastError() }.0));
            }
        } else {
            return Err(HRESULT::from_win32(err.0));
        }
    }
    Ok(got as usize)
}

#[repr(C)]
#[derive(Default)]
struct Overlapped {
    internal: usize,
    bytes: usize,
    offset: u64,
    event: usize,
}

/// Combines the enqueue-time snapshot with the live page array read when a
/// request runs. Every live non-zero token wins (a title may fill a zero
/// array or overwrite stale tokens from a reused array after `EnqueueRequest`
/// and before `Submit`); entries cleared to zero fall back to the snapshot.
fn merge_page_tokens(enqueued: &[u64], live: &mut [u64]) {
    for (now, seen) in live.iter_mut().zip(enqueued) {
        if *now == 0 {
            *now = *seen;
        }
    }
}

impl Read {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Logs why this read failed and returns `hr`.
    fn failure(&self, stage: &str, hr: HRESULT, detail: &str) -> HRESULT {
        let pages = self.pages.as_ref().map(|(tokens, offset)| (tokens.as_slice(), *offset));
        let source = match self.source {
            Source::File(_, offset) => format!("file offset {offset:#x}"),
            Source::Memory(p) => format!("memory {p:#x}"),
        };
        let detail = if self.is_cancelled() { format!("{detail}; cancelled, not reported") } else { detail.to_owned() };
        diag::failure(self.options, stage, hr, &source, self.size, self.capacity, self.intermediate, pages, &detail);
        hr
    }

    /// The page tokens to write. ProjectScarlett enqueues some requests before
    /// it fills their page arrays — including arrays whose memory still holds
    /// an earlier request's non-zero tokens — and fills them before it submits.
    /// Read the live array when the request runs and prefer every live non-zero
    /// entry, falling back to the enqueue snapshot only when an entry was
    /// cleared to zero or the array is no longer readable.
    fn page_tokens<'a>(&self, tokens: &'a [u64]) -> Cow<'a, [u64]> {
        if tokens.is_empty() {
            return Cow::Borrowed(tokens);
        }
        let mut live = vec![0u64; tokens.len()];
        let mut got = 0;
        // ReadProcessMemory fails instead of faulting if the array is gone.
        // SAFETY: ReadProcessMemory checks the source range and fails rather than faulting; the destination
        // is `live`, of the length passed.
        let read = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                self.dest as *const c_void,
                live.as_mut_ptr().cast(),
                live.len() * size_of::<u64>(),
                Some(&mut got),
            )
        };
        if read.is_err() || got != live.len() * size_of::<u64>() {
            return Cow::Borrowed(tokens);
        }
        merge_page_tokens(tokens, &mut live);
        if live.as_slice() == tokens {
            return Cow::Borrowed(tokens);
        }
        let replaced = tokens.iter().zip(&live).any(|(&seen, &now)| seen != 0 && now != seen);
        if replaced {
            diag::replaced_pages(self.dest, tokens, &live);
        } else {
            diag::late_pages(self.dest, tokens, &live);
        }
        Cow::Owned(live)
    }

    fn write_decoded_output(&self, output: &[u8]) -> Result<(), HRESULT> {
        if self.is_cancelled() {
            return Ok(());
        }
        if let Some((tokens, offset)) = &self.pages {
            let tokens = self.page_tokens(tokens);
            return write_pages(&tokens, *offset, output).map_err(|hr| {
                self.failure(
                    "pages",
                    hr,
                    &format!("{} bytes, array {:#x}, tokens at run {}", output.len(), self.dest, diag::tokens(&tokens)),
                )
            });
        }
        if let Some((runs, lead, hold)) = acquire_physical_access(self.dest, output.len()) {
            self.check_runs_writable(&runs, lead, output.len())?;
            // SAFETY: `hold` keeps every resolved backing mapped while `output` is copied.
            unsafe { copy_to_runs(self.dest, &runs, lead, output) };
            drop(hold);
        } else {
            self.check_unwritable(self.dest, output.len())?;
            // SAFETY: `check_unwritable` found the destination committed and writable, and the title keeps it
            // valid until the request completes.
            unsafe { core::ptr::copy_nonoverlapping(output.as_ptr(), self.dest as *mut u8, output.len()) };
        }
        note_write(self.dest, output.len());
        Ok(())
    }

    fn execute(&self, ov_event: Option<&OwnedHandle>) -> Result<(), HRESULT> {
        if self.is_cancelled() {
            return Ok(());
        }
        // Fast path for continuation slices of an already-inflated multi-slice
        // zlib chunk before issuing a disk read.
        if self.options & DECODED == decode::ZLIB
            && let Source::File(file, file_offset) = &self.source
            && let Some(output) = decode::zlib_continuation(file.backing.id, *file_offset, self.size, self.capacity)
        {
            return self.write_decoded_output(&output);
        }
        // The title's staging size bounds one compressed read. Keep the limit,
        // but decode into a per-request buffer so reads can run in parallel.
        if self.options & DECODED != 0
            && matches!(self.source, Source::File(..))
            && let Some((limit, _)) = lock(&STAGING).as_ref()
            && self.size > *limit
        {
            return Err(self.failure("staging", E_OUTOFMEMORY, "source larger than the staging buffer"));
        }
        let mut local = Vec::new();
        let compressed = &mut local;
        let mut plain = Vec::new();
        let plain_access = if self.options & DECODED == 0 && self.pages.is_none() {
            acquire_physical_access(self.dest, self.size)
        } else {
            None
        };
        let target = if self.options & DECODED != 0 {
            compressed.try_reserve_exact(self.size).map_err(|_| self.failure("buffer", E_OUTOFMEMORY, ""))?;
            compressed.spare_capacity_mut().as_mut_ptr().cast::<u8>()
        } else if self.pages.is_some() {
            plain.try_reserve_exact(self.size).map_err(|_| self.failure("buffer", E_OUTOFMEMORY, ""))?;
            plain.resize(self.size, 0);
            plain.as_mut_ptr()
        } else if let Some((runs, lead, _)) = &plain_access {
            if runs.len() == 1 && runs[0].address != 0 {
                (usize::try_from(runs[0].address).expect("64-bit usize") + lead) as *mut u8
            } else {
                plain.try_reserve_exact(self.size).map_err(|_| self.failure("buffer", E_OUTOFMEMORY, ""))?;
                plain.resize(self.size, 0);
                plain.as_mut_ptr()
            }
        } else {
            self.dest as *mut u8
        };
        match &self.source {
            Source::File(file, offset) => {
                {
                    let mut stats = storage_stats();
                    stats.pending_reads += 1;
                    stats.total_reads = stats.total_reads.saturating_add(1);
                }
                let mut got = 0usize;
                let kernel_write = KernelWrite::new(target as usize, self.size);
                // SAFETY: `target` is valid for `self.size` writable bytes: reserved spare capacity, a
                // resized buffer, the single backing run that covers the destination, or the title's
                // destination, valid until completion.
                let result = match unsafe { read_file_chunk_raw(file, *offset, target, self.size, ov_event) } {
                    Ok(n) => {
                        got = n;
                        if n != self.size { Err(HRESULT::from_win32(ERROR_HANDLE_EOF.0)) } else { Ok(()) }
                    }
                    Err(hr) => Err(hr),
                };
                drop(kernel_write);
                let mut stats = storage_stats();
                stats.pending_reads -= 1;
                stats.read_errors = stats.read_errors.saturating_add(u32::from(result.is_err()));
                drop(stats);
                result.map_err(|hr| self.failure("read", hr, &format!("got {got} bytes")))?;
            }
            // SAFETY: as above for `target`; the title's source memory holds `self.size` bytes until the
            // request completes, and `copy` allows the two to overlap.
            Source::Memory(p) => unsafe { core::ptr::copy(*p as *const u8, target, self.size) },
        }
        if self.options & DECODED != 0 {
            // ReadFile or the copy above initialized every reported input byte.
            // SAFETY: the reservation above made room for `self.size` bytes, and a short read is an error
            // before this point, so all of them were written.
            unsafe { compressed.set_len(self.size) };
            {
                let mut stats = storage_stats();
                stats.pending_decodes += 1;
                stats.total_decodes = stats.total_decodes.saturating_add(1);
            }
            let output = match &self.source {
                Source::File(file, file_offset) => {
                    let mut read_at = |off: u64, buf: &mut [u8]| {
                        // SAFETY: `buf` is a live mutable slice, so its pointer is valid for `buf.len()`
                        // writable bytes.
                        unsafe { read_file_chunk_raw(file, off, buf.as_mut_ptr(), buf.len(), ov_event) }.ok()
                    };
                    decode::run(
                        compressed,
                        self.options,
                        self.capacity,
                        self.intermediate,
                        Some(decode::FileSource {
                            file_id: file.backing.id,
                            offset: *file_offset,
                            read_at: &mut read_at,
                        }),
                    )
                }
                Source::Memory(_) => decode::run(compressed, self.options, self.capacity, self.intermediate, None),
            };
            {
                let mut stats = storage_stats();
                stats.pending_decodes -= 1;
                stats.decode_errors = stats.decode_errors.saturating_add(u32::from(output.is_err()));
            }
            let output =
                output.map_err(|why| self.failure("decode", HRESULT::from_win32(ERROR_INVALID_DATA.0), &why))?;
            // A request cancelled while it ran may have lost its destination.
            return self.write_decoded_output(&output);
        } else if let Some((tokens, offset)) = &self.pages {
            if self.is_cancelled() {
                return Ok(());
            }
            let tokens = self.page_tokens(tokens);
            return write_pages(&tokens, *offset, &plain).map_err(|hr| {
                self.failure(
                    "pages",
                    hr,
                    &format!("{} bytes, array {:#x}, tokens at run {}", plain.len(), self.dest, diag::tokens(&tokens)),
                )
            });
        } else {
            if let Some((runs, lead, _)) = &plain_access
                && !(runs.len() == 1 && runs[0].address != 0)
            {
                if self.is_cancelled() {
                    return Ok(());
                }
                self.check_runs_writable(runs, *lead, self.size)?;
                // SAFETY: `plain_access` keeps every resolved backing mapped across the copy.
                unsafe { copy_to_runs(self.dest, runs, *lead, &plain) };
            }
            drop(plain_access);
            // The file was read, or the memory copied, straight to the destination.
            note_write(self.dest, self.size);
        }
        Ok(())
    }
}

fn signal_error(shared: &Shared, entry: &Entry, hr: HRESULT) {
    let mut state = lock(&shared.state);
    state.error_count = state.error_count.saturating_add(1);
    if state.first_error.is_none() {
        // The documented record consists exclusively of pointers, integers
        // and fixed-size strings, for which all-zero is an empty record.
        // SAFETY: `ErrorRecord` holds only raw pointers, integers and fixed-size arrays, for which all zeroes
        // is a valid value.
        let mut r: Box<ErrorRecord> = Box::new(unsafe { core::mem::zeroed() });
        r.hr = hr.0;
        match entry {
            Entry::Read(read) => {
                r.options = read.options;
                r.destination = read.dest;
                r.destination_size = u32::try_from(read.capacity).expect("a request's 32-bit field");
                r.size = u32::try_from(read.size).expect("a request's 32-bit field");
                r.tag = read.tag;
                match read.source {
                    Source::File(_, offset) => r.offset = offset,
                    Source::Memory(p) => r.source = p,
                }
            }
            Entry::Invalid(_, kind) => r.kind = *kind,
            Entry::Status(..) => r.kind = 1,
            Entry::Event(_) => r.kind = 3,
            Entry::Signal(fence, value) => {
                r.kind = 2;
                r.options = fence.as_raw() as u64;
                r.destination = usize::try_from(*value).expect("64-bit usize");
            }
        }
        state.first_error = Some(r);
    }
    // SAFETY: the queue's own error event, open until the queue is dropped.
    let _ = unsafe { SetEvent(HANDLE(shared.error_event.as_raw_handle())) };
}

fn consume(shared: &Shared) {
    let mut last_error = S_OK;
    let ov_event = create_overlapped_event();
    loop {
        let mut state = lock(&shared.state);
        while state.ready == 0 && !state.closed {
            state = shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let Some(entry) = state.entries.pop_front() else {
            return;
        };
        state.ready -= 1;
        state.processing = true;
        // Reads between two status, signal or event entries may complete in
        // any order. Take the ready run of reads and execute it in parallel:
        // the console decompresses in hardware, one thread cannot keep up.
        if matches!(entry, Entry::Read(_)) {
            let mut batch = vec![entry];
            while batch.len() < 256 && state.ready > 0 && matches!(state.entries.front(), Some(Entry::Read(_))) {
                batch.extend(state.entries.pop_front());
                state.ready -= 1;
            }
            for entry in &batch {
                if let Entry::Read(r) = entry {
                    state.in_flight.push((r.tag, Arc::clone(&r.cancelled)));
                }
            }
            drop(state);
            let results = if batch.len() > 1 {
                execute_reads(shared, &batch, ov_event.as_ref())
            } else {
                vec![run_entry(shared, &batch[0], &mut last_error, ov_event.as_ref())]
            };
            for (entry, result) in batch.iter().zip(results) {
                finish(shared, entry, result, &mut last_error);
            }
            let mut state = lock(&shared.state);
            state.in_flight.clear();
            state.processing = false;
            drop(state);
            shared.changed.notify_all();
            continue;
        }
        drop(state);
        let result = run_entry(shared, &entry, &mut last_error, ov_event.as_ref());
        finish(shared, &entry, result, &mut last_error);
        lock(&shared.state).processing = false;
        shared.changed.notify_all();
    }
}

fn read_stats(shared: &Shared, req: &Read, ov_event: Option<&OwnedHandle>) -> Result<(), HRESULT> {
    {
        let mut stats = storage_stats();
        let p = &mut stats.priorities[shared.priority];
        p.pending += 1;
        p.requests = p.requests.saturating_add(1);
        p.source_bytes = p.source_bytes.saturating_add(req.size as u64);
        p.destination_bytes = p.destination_bytes.saturating_add(req.capacity as u64);
    }
    let result = req.execute(ov_event);
    storage_stats().priorities[shared.priority].pending -= 1;
    result
}

struct ReadBatch {
    shared: *const Shared,
    batch: *const [Entry],
    batch_len: usize,
    results: *const [Mutex<Result<(), HRESULT>>],
    next: std::sync::atomic::AtomicUsize,
    active: Mutex<usize>,
    done: Condvar,
}
// SAFETY: the pointers are into data `execute_reads` owns and outlives every worker's use of: it waits until
// `active` falls to zero. Workers only read the entries and lock the results' mutexes.
unsafe impl Send for ReadBatch {}
// SAFETY: as above.
unsafe impl Sync for ReadBatch {}

impl ReadBatch {
    fn run_all(&self, ov_event: Option<&OwnedHandle>) {
        // SAFETY: `ReadBatch` outlives all workers via `active` + `done` barrier in `execute_reads`.
        let shared = unsafe { &*self.shared };
        // SAFETY: as above.
        let batch = unsafe { &*self.batch };
        // SAFETY: as above.
        let results = unsafe { &*self.results };
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(Entry::Read(req)) = batch.get(i) else { break };
            *lock(&results[i]) = read_stats(shared, req, ov_event);
        }
    }
}

struct ReadPool {
    threads: usize,
    queue: Mutex<VecDeque<Arc<ReadBatch>>>,
    wake: Condvar,
}

fn read_pool() -> &'static Arc<ReadPool> {
    static POOL: OnceLock<Arc<ReadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("TUXBOX_STORAGE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| thread::available_parallelism().map_or(4, |n| n.get().min(8)))
            .max(1);
        let pool = Arc::new(ReadPool { threads, queue: Mutex::new(VecDeque::new()), wake: Condvar::new() });
        for i in 0..threads.saturating_sub(1) {
            let pool_ref = Arc::clone(&pool);
            let _ = thread::Builder::new().name(format!("xcrdapi-read-{i}")).spawn(move || {
                let ov_event = create_overlapped_event();
                loop {
                    let batch = {
                        let mut q = lock(&pool_ref.queue);
                        loop {
                            if let Some(b) = q.front() {
                                if b.next.load(Ordering::Relaxed) >= b.batch_len {
                                    q.pop_front();
                                    continue;
                                }
                                let mut active = lock(&b.active);
                                *active += 1;
                                break Arc::clone(b);
                            }
                            q = pool_ref.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    batch.run_all(ov_event.as_ref());
                    {
                        let mut q = lock(&pool_ref.queue);
                        q.retain(|b| !Arc::ptr_eq(b, &batch) || b.next.load(Ordering::Relaxed) < b.batch_len);
                    }
                    let mut active = lock(&batch.active);
                    *active -= 1;
                    if *active == 0 {
                        batch.done.notify_all();
                    }
                }
            });
        }
        pool
    })
}

fn execute_reads(shared: &Shared, batch: &[Entry], ov_event: Option<&OwnedHandle>) -> Vec<Result<(), HRESULT>> {
    let results: Vec<Mutex<Result<(), HRESULT>>> = batch.iter().map(|_| Mutex::new(Ok(()))).collect();
    let pool = read_pool();
    if pool.threads <= 1 {
        for (i, entry) in batch.iter().enumerate() {
            if let Entry::Read(req) = entry {
                *lock(&results[i]) = read_stats(shared, req, ov_event);
            }
        }
        return results.into_iter().map(|r| r.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
    }
    let job = Arc::new(ReadBatch {
        shared,
        batch,
        batch_len: batch.len(),
        results: results.as_slice(),
        next: std::sync::atomic::AtomicUsize::new(0),
        active: Mutex::new(0),
        done: Condvar::new(),
    });
    {
        let mut q = lock(&pool.queue);
        q.push_back(Arc::clone(&job));
        pool.wake.notify_all();
    }
    job.run_all(ov_event);
    {
        let mut q = lock(&pool.queue);
        q.retain(|b| !Arc::ptr_eq(b, &job));
    }
    let mut active = lock(&job.active);
    while *active > 0 {
        active = job.done.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    drop(active);
    results.into_iter().map(|r| r.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

fn finish(shared: &Shared, entry: &Entry, result: Result<(), HRESULT>, last_error: &mut HRESULT) {
    // A cancelled request does not count as a failure, even when it was
    // already running when the title cancelled it.
    if let Entry::Read(read) = entry
        && read.is_cancelled()
    {
        diag::cancelled(read.options, result.is_err());
        return;
    }
    if let Err(hr) = result {
        if let Entry::Read(read) = entry {
            diag::failed(read.options);
        }
        if last_error.is_ok() {
            *last_error = hr;
        }
        {
            let mut stats = storage_stats();
            stats.errors = stats.errors.saturating_add(1);
        }
        signal_error(shared, entry, hr);
    }
}

fn run_entry(
    shared: &Shared,
    entry: &Entry,
    last_error: &mut HRESULT,
    ov_event: Option<&OwnedHandle>,
) -> Result<(), HRESULT> {
    {
        match entry {
            Entry::Read(req) => read_stats(shared, req, ov_event),
            Entry::Status(values, i) => {
                let mut stats = storage_stats();
                let p = &mut stats.priorities[shared.priority];
                p.statuses = p.statuses.saturating_add(1);
                values[*i].store(last_error.0, Ordering::Release);
                *last_error = S_OK;
                Ok(())
            }
            Entry::Signal(fence, value) => {
                {
                    let mut stats = storage_stats();
                    let p = &mut stats.priorities[shared.priority];
                    p.fences = p.fences.saturating_add(1);
                }
                // SAFETY: `fence` is a live ID3D12Fence the title enqueued.
                unsafe { fence.Signal(*value) }.map_err(|e| e.code())
            }
            Entry::Invalid(hr, _) => Err(*hr),
            Entry::Event(event) => {
                // SAFETY: an event handle duplicated when the title enqueued it, and owned by the entry.
                unsafe { SetEvent(HANDLE(event.as_raw_handle())) }.map_err(|e| e.code())
            }
        }
    }
}

/// # Safety
///
/// `desc.name` must be null or a NUL-terminated string.
pub(super) unsafe fn create(desc: &QueueDesc, manual: bool) -> Result<IQueue2, HRESULT> {
    if desc.source_type > 1
        || (desc.source_type == 1 && desc.priority != 2)
        || !(-1..=2).contains(&desc.priority)
        || !(0x80..=0x2000).contains(&desc.capacity)
    {
        return Err(E_INVALIDARG);
    }
    // SAFETY: an unnamed manual-reset event with default security.
    let handle = unsafe { CreateEventW(None, true, false, None) }.map_err(|e| e.code())?;
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            entries: VecDeque::new(),
            ready: 0,
            processing: false,
            closed: false,
            error_count: 0,
            first_error: None,
            in_flight: Vec::new(),
        }),
        changed: Condvar::new(),
        capacity: desc.capacity as usize,
        priority: usize::try_from(desc.priority + 1).expect("a priority of -1 to 1 (checked when the queue was made)"),
        // SAFETY: `handle` was just created and is owned by nothing else.
        error_event: unsafe { OwnedHandle::from_raw_handle(handle.0) },
    });
    let run = Arc::clone(&shared);
    let worker =
        thread::Builder::new().name("TuxBox storage".into()).spawn(move || consume(&run)).map_err(|_| E_OUTOFMEMORY)?;
    let name = if desc.name.is_null() {
        None
    } else {
        // SAFETY: a non-null name is the title's NUL-terminated string, read only here.
        Some(unsafe { CStr::from_ptr(desc.name) }.to_owned())
    };
    {
        let mut stats = storage_stats();
        let p = &mut stats.priorities
            [usize::try_from(desc.priority + 1).expect("a priority of -1 to 1 (checked when the queue was made)")];
        p.queues += 1;
        p.peak_queues = p.peak_queues.max(p.queues);
        p.total_queues = p.total_queues.saturating_add(1);
    }
    Ok(Queue {
        manual,
        shared,
        worker: Mutex::new(Some(worker)),
        name,
        source_type: desc.source_type,
        priority: desc.priority,
    }
    .into())
}

impl Queue {
    fn enqueue(&self, entry: Entry) {
        let mut state = lock(&self.shared.state);
        while !state.closed && state.entries.len() + usize::from(state.processing) >= self.shared.capacity - 1 {
            if !self.manual {
                state.ready = state.entries.len();
                self.shared.changed.notify_all();
            }
            state = self.shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if state.closed {
            return;
        }
        if let Entry::Status(v, i) = &entry {
            v[*i].store(E_PENDING.0, Ordering::Release);
        }
        state.entries.push_back(entry);
        if !self.manual && state.entries.len() - state.ready >= self.shared.capacity / 2 {
            state.ready = state.entries.len();
            self.shared.changed.notify_all();
        }
    }
    fn close(&self) {
        {
            let mut state = lock(&self.shared.state);
            state.closed = true;
            state.ready = state.entries.len();
            self.shared.changed.notify_all();
        }
        if let Some(worker) = lock(&self.worker).take() {
            let _ = worker.join();
            diag::flush();
        }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.close();
        storage_stats().priorities
            [usize::try_from(self.priority + 1).expect("a priority of -1 to 1 (checked when the queue was made)")]
        .queues -= 1;
    }
}

impl IQueue_Impl for Queue_Impl {
    unsafe fn EnqueueRequest(&self, req: *const Request) {
        // SAFETY: `req` is null or a readable request (the COM contract), as `capture` requires.
        let captured = unsafe { capture(self.source_type, req) };
        // SAFETY: as above.
        if let Some(r) = unsafe { req.as_ref() } {
            let refused = captured.as_ref().err().copied();
            diag::request(r.options, r.size, r.destination_size, r.intermediate_size, refused);
        }
        self.enqueue(captured.map_or_else(|e| Entry::Invalid(e, 0), Entry::Read));
    }
    unsafe fn EnqueueStatus(&self, array: *mut c_void, index: u32) {
        // SAFETY: `array` is null or the title's status array object; `from_raw_borrowed` takes no reference.
        let entry = unsafe { IUnknown::from_raw_borrowed(&array) }
            .and_then(|u| u.cast_object_ref::<Status>().ok())
            .filter(|obj| (index as usize) < obj.values.len())
            .map(|obj| Entry::Status(Arc::clone(&obj.values), index as usize))
            .unwrap_or(Entry::Invalid(E_INVALIDARG, 1));
        self.enqueue(entry);
    }
    unsafe fn EnqueueSignal(&self, fence: *mut c_void, value: u64) {
        // SAFETY: `fence` is null or the title's fence object; as above.
        let entry = unsafe { IUnknown::from_raw_borrowed(&fence) }
            .and_then(|u| u.cast::<ID3D12Fence>().ok())
            .map(|f| Entry::Signal(f, value))
            .unwrap_or(Entry::Invalid(E_INVALIDARG, 2));
        self.enqueue(entry);
    }
    unsafe fn Submit(&self) {
        let mut s = lock(&self.shared.state);
        s.ready = s.entries.len();
        self.shared.changed.notify_all();
    }
    unsafe fn CancelRequestsWithTag(&self, mask: u64, value: u64) {
        let state = lock(&self.shared.state);
        let queued = state.entries.iter().filter_map(|e| match e {
            Entry::Read(r) => Some((r.tag, &r.cancelled)),
            Entry::Status(..) | Entry::Signal(..) | Entry::Event(_) | Entry::Invalid(..) => None,
        });
        let running = state.in_flight.iter().map(|(tag, flag)| (*tag, flag));
        for (tag, flag) in queued.chain(running) {
            if tag & mask == value {
                flag.store(true, Ordering::Release);
            }
        }
    }
    unsafe fn Close(&self) {
        self.close()
    }
    unsafe fn GetErrorEvent(&self) -> *mut c_void {
        self.shared.error_event.try_clone().map_or(core::ptr::null_mut(), IntoRawHandle::into_raw_handle)
    }
    unsafe fn RetrieveErrorRecord(&self, record: *mut ErrorRecord) {
        if record.is_null() {
            return;
        }
        let mut s = lock(&self.shared.state);
        if let Some(mut first) = s.first_error.take() {
            first.count = s.error_count;
            // SAFETY: `record` was checked non-null and is the caller's writable error record.
            unsafe { record.write(*first) };
        } else {
            // SAFETY: as above; zeroing it first gives every field a defined value.
            unsafe {
                record.write_bytes(0, 1);
                (*record).kind = u32::MAX;
            }
        }
        s.error_count = 0;
        // SAFETY: the queue's own error event, open until the queue is dropped.
        let _ = unsafe { ResetEvent(HANDLE(self.shared.error_event.as_raw_handle())) };
    }
    unsafe fn Query(&self, info: *mut QueueInfo) {
        if info.is_null() {
            return;
        }
        let s = lock(&self.shared.state);
        let desc = QueueDesc {
            source_type: self.source_type,
            priority: self.priority,
            capacity: u16::try_from(self.shared.capacity).expect("the queue's capacity came from a 16-bit field"),
            name: self.name.as_ref().map_or(core::ptr::null(), |n| n.as_ptr()),
        };
        // SAFETY: `info` was checked non-null and is the caller's writable record.
        unsafe {
            info.write(QueueInfo {
                desc,
                empty: u16::try_from(self.shared.capacity - 1 - s.entries.len() - usize::from(s.processing))
                    .expect("below the queue's 16-bit capacity"),
                until_submit: if self.manual {
                    u16::MAX
                } else {
                    u16::try_from(self.shared.capacity / 2 - (s.entries.len() - s.ready))
                        .expect("below the queue's 16-bit capacity")
                },
            })
        };
    }
}

impl IQueue1_Impl for Queue_Impl {
    unsafe fn EnqueueSetEvent(&self, event: *mut c_void) {
        use std::os::windows::io::BorrowedHandle;
        let entry = if event.is_null() || event as isize == -1 {
            Entry::Invalid(E_INVALIDARG, 3)
        } else {
            // SAFETY: a non-null, valid event handle from the title, borrowed only to duplicate it.
            unsafe { BorrowedHandle::borrow_raw(event) }.try_clone_to_owned().map_or_else(
                |e| Entry::Invalid(HRESULT::from_win32(e.raw_os_error().unwrap_or(1).cast_unsigned()), 3),
                Entry::Event,
            )
        };
        self.enqueue(entry);
    }
}

impl IQueue2_Impl for Queue_Impl {
    unsafe fn Query1(&self, info: *mut QueueInfo1) {
        if info.is_null() {
            return;
        }
        let mut base = std::mem::MaybeUninit::uninit();
        // SAFETY: `Query` writes a whole `QueueInfo` through the pointer, so `base` is initialised before it
        // is read.
        unsafe {
            self.Query(base.as_mut_ptr());
            let base: QueueInfo = base.assume_init();
            info.write(QueueInfo1 {
                desc: QueueDesc1 { desc: base.desc, options: u64::from(self.manual) },
                empty: base.empty,
                until_submit: base.until_submit,
            });
        }
    }
}

pub(crate) fn debug(text: &str) {
    let line = std::ffi::CString::new(format!("{text}\n")).unwrap_or_default();
    // SAFETY: `line` is a NUL-terminated C string.
    unsafe {
        windows::Win32::System::Diagnostics::Debug::OutputDebugStringA(windows::core::PCSTR(line.as_ptr().cast()))
    };
}

/// The first part of `[address, address + bytes)` that is not committed and
/// writable, described for the log, with whether it is committed. None when a
/// store can write the whole range.
fn unwritable(address: usize, bytes: usize) -> Option<(bool, String)> {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualQuery};
    let Some(end) = address.checked_add(bytes) else {
        return Some((false, "the range wraps".to_owned()));
    };
    let mut at = address;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery only writes `info`, of the size given.
        let got = unsafe { VirtualQuery(Some(at as *const c_void), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 {
            return Some((false, format!("no memory information at {at:#x}")));
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        let committed = info.State == MEM_COMMIT;
        // PAGE_READWRITE, PAGE_WRITECOPY and their executable forms.
        let writable = committed
            && info.Protect.0 & PAGE_GUARD.0 == 0
            && matches!(info.Protect.0 & 0xff, 0x04 | 0x08 | 0x40 | 0x80);
        if !writable || region_end <= at {
            return Some((
                committed && region_end > at,
                format!(
                    "{:#x} bytes from offset {:#x} are not writable (state {:#x}, protection {:#x})",
                    region_end.min(end).saturating_sub(at),
                    at - address,
                    info.State.0,
                    info.Protect.0
                ),
            ));
        }
        at = region_end;
    }
    None
}

/// A kernel write XMem was told about. A page it watches by protection is
/// writable from `TuxBoxPrepareKernelWrite` until this is dropped
/// (`TuxBoxFinishKernelWrite`), so a scan meanwhile cannot fail the write.
/// An older XMem lacks the exports and protects nothing.
struct KernelWrite {
    address: usize,
    bytes: usize,
}

type KernelWriteFn = unsafe extern "system" fn(u64, u64);

fn kernel_write_exports() -> Option<(KernelWriteFn, KernelWriteFn)> {
    static EXPORTS: std::sync::OnceLock<Option<(KernelWriteFn, KernelWriteFn)>> = std::sync::OnceLock::new();
    // SAFETY: a module lookup and export lookups by NUL-terminated literal names; xmem exports both functions
    // with the signature `KernelWriteFn` declares.
    *EXPORTS.get_or_init(|| unsafe {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        let prepare = GetProcAddress(module, windows::core::s!("TuxBoxPrepareKernelWrite"))?;
        let finish = GetProcAddress(module, windows::core::s!("TuxBoxFinishKernelWrite"))?;
        Some((
            core::mem::transmute::<unsafe extern "system" fn() -> isize, KernelWriteFn>(prepare),
            core::mem::transmute::<unsafe extern "system" fn() -> isize, KernelWriteFn>(finish),
        ))
    })
}

impl KernelWrite {
    fn new(address: usize, bytes: usize) -> Self {
        if let Some((prepare, _)) = kernel_write_exports()
            && bytes != 0
        {
            // SAFETY: xmem's export, with plain integer arguments.
            unsafe { prepare(address as u64, bytes as u64) };
        }
        Self { address, bytes }
    }
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if let Some((_, finish)) = kernel_write_exports()
            && self.bytes != 0
        {
            // SAFETY: xmem's export, with plain integer arguments.
            unsafe { finish(self.address as u64, self.bytes as u64) };
        }
    }
}

/// Tells XMem that a request wrote `bytes` at `address`, so that a placed
/// texture over XMem pages there is checked at its next use. XMem's write
/// watch sees these stores itself wherever it tracks the pages; this says so
/// for every destination. Other memory is not XMem's to track.
fn note_write(address: usize, bytes: usize) {
    type Note = unsafe extern "system" fn(u64, u64);
    static NOTE: std::sync::OnceLock<Option<Note>> = std::sync::OnceLock::new();
    // SAFETY: a module lookup and an export lookup by NUL-terminated literal names; xmem exports the function
    // with the signature `Note` declares.
    let note = NOTE.get_or_init(|| unsafe {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        let proc = GetProcAddress(module, windows::core::s!("TuxBoxNotePhysicalWrite"))?;
        Some(core::mem::transmute::<unsafe extern "system" fn() -> isize, Note>(proc))
    });
    if let Some(note) = note
        && bytes != 0
    {
        // SAFETY: xmem's export, with plain integer arguments.
        unsafe { note(address as u64, bytes as u64) };
    }
}

/// Write a decoded payload into physical pages through xmem's
/// `TuxBoxWritePhysicalPages`, which owns the page sections.
fn write_pages(tokens: &[u64], offset: usize, data: &[u8]) -> Result<(), HRESULT> {
    type Write = unsafe extern "system" fn(*const u64, usize, usize, *const u8, usize) -> i32;
    static WRITE: std::sync::OnceLock<Option<Write>> = std::sync::OnceLock::new();
    // SAFETY: as for `note_write`, with the signature `Write` declares.
    let write = WRITE.get_or_init(|| unsafe {
        use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let module = GetModuleHandleW(windows::core::w!("xmem.dll")).ok()?;
        let proc = GetProcAddress(module, windows::core::s!("TuxBoxWritePhysicalPages"))?;
        Some(core::mem::transmute::<unsafe extern "system" fn() -> isize, Write>(proc))
    });
    let Some(write) = write else {
        debug("TuxBox xcrdapi: xmem.dll has no TuxBoxWritePhysicalPages; page destinations fail");
        return Err(E_NOTIMPL);
    };
    // SAFETY: xmem's export; `tokens` and `data` are live slices passed with their lengths.
    if unsafe { write(tokens.as_ptr(), tokens.len(), offset, data.as_ptr(), data.len()) } == 0 {
        // SAFETY: reads this thread's last error; no arguments.
        return Err(HRESULT::from_win32(unsafe { GetLastError() }.0));
    }
    Ok(())
}

impl Read {
    fn check_unwritable(&self, address: usize, bytes: usize) -> Result<(), HRESULT> {
        // The title's own memory, written with a plain store. Memory the
        // title has not committed, or has released, would fault the whole
        // process there; an undecoded read into it fails in ReadFile.
        match unwritable(address, bytes) {
            Some((false, gap)) => Err(self.failure(
                "destination",
                HRESULT::from_win32(ERROR_NOACCESS.0),
                &format!("{bytes} bytes at {address:#x}: {gap}"),
            )),
            // Committed but protected: whoever closed the pages may open
            // them on the store, so say what was seen and go on.
            Some((true, gap)) => {
                static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                    debug(&format!("TuxBox xcrdapi: storing {bytes} bytes at {address:#x} although {gap}"));
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn check_runs_writable(&self, runs: &[BackingRun], mut skip: usize, total: usize) -> Result<(), HRESULT> {
        let mut done = 0usize;
        for run in runs {
            if done >= total {
                break;
            }
            let run_bytes = usize::try_from(run.bytes).expect("64-bit usize");
            if skip >= run_bytes {
                skip -= run_bytes;
                continue;
            }
            let chunk = (run_bytes - skip).min(total - done);
            if run.address == 0 {
                self.check_unwritable(self.dest + done, chunk)?;
            }
            done += chunk;
            skip = 0;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/queue.rs"]
mod tests;
