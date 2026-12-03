//! Console-format structures for a title's ray walks, in one buffer.
//!
//! A translated walk reads every scene of the title from one raw buffer and
//! takes each scene's place in it from a block of offsets (xshader
//! `bvh_node`). An offset is a byte address in the buffer, and so is every
//! address a walk forms from it: a scene's instance records name their
//! bottom-level structures by their place in the buffer in 256-byte steps.
//! This is that buffer for one device, `TUXBOX_CONSOLE_STRUCTURES=1`.
//!
//! - Bytes 0 to 511 are zero. A walk tests an address against zero for none,
//!   and offset 256 is the scene of no instance: its root pointer is no node.
//! - A structure or a scene is copied in whole into a place of its own, at a
//!   256-byte step, and only then named in the tables a later build or
//!   dispatch reads.
//! - A place is given up when what it holds is replaced or forgotten: a
//!   scene when the title builds another at its address, a structure when no
//!   address names it any more and no scene that is still seen holds it in
//!   its instance records. A title that builds its moving structures and its
//!   scenes again every frame would otherwise fill any buffer in minutes.
//! - A walk the GPU runs later may still read a place given up, so nothing
//!   else is written there until `REST` more presents have gone by and the
//!   queues have finished what they had been given by then (`Clock`). A list
//!   that waits longer than `REST` presents between its recording and its
//!   queue is not covered: only the list itself could hold what it binds.
//! - The buffer starts at `FIRST_MIB` and is made again at twice the size
//!   when nothing fits, up to `TUXBOX_CONSOLE_HEAP_MB`. Every place keeps its
//!   offset, and the larger buffer begins with a copy of the smaller one, so
//!   a walk reads the same from either. The smaller one is kept, as a place
//!   given up is, for the lists that bound it.
//! - When no place is large enough and the buffer cannot grow, nothing is
//!   placed: that structure or scene is not seen, under any address, and a
//!   line in the log says so.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{LazyLock, Mutex, MutexGuard, Once};
use windows::Win32::Graphics::Direct3D12::*;

/// Whether `TUXBOX_CONSOLE_STRUCTURES=1` asks for the title's structures and
/// scenes to be written for the translated ray walks.
pub(crate) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("TUXBOX_CONSOLE_STRUCTURES").as_deref() == Ok("1");
        if on {
            crate::diagnostics::log(
                "TUXBOX_CONSOLE_STRUCTURES=1: console-format structures and scenes are written for the translated ray walks",
            );
        }
        on
    });
    *ON
}

/// Whether the walk program with this source digest is given the buffer.
/// `TUXBOX_CONSOLE_WALKS` lists the beginnings of the digests of those that
/// are, separated by commas; without it every walk is. A walk left out keeps
/// its own empty buffer. For finding which walk a fault or a wrong picture
/// comes from.
pub(crate) fn walks(digest: &str) -> bool {
    static LISTED: LazyLock<Option<Vec<String>>> = LazyLock::new(|| {
        let listed: Vec<String> = std::env::var("TUXBOX_CONSOLE_WALKS")
            .ok()?
            .split(',')
            .map(|digest| digest.trim().to_ascii_lowercase())
            .filter(|digest| !digest.is_empty())
            .collect();
        crate::diagnostics::log(&format!(
            "TUXBOX_CONSOLE_WALKS: only the walks whose digest begins with one of {listed:?} read the console structures"
        ));
        Some(listed)
    });
    LISTED.as_ref().is_none_or(|listed| listed.iter().any(|begins| digest.starts_with(begins.as_str())))
}

/// Scenes a walk can be given: the words of xshader's `tb_scene_base`.
pub(crate) const SCENES: usize = 8;
/// The scene of no instance.
pub(crate) const EMPTY_SCENE: u32 = 256;
const FIRST: u64 = 512;
/// The step places are counted in, as a length and as an offset.
const STEP_BYTES: usize = 256;
const STEP: u64 = STEP_BYTES as u64;
/// The most the buffer grows to when `TUXBOX_CONSOLE_HEAP_MB` does not say.
const DEFAULT_MIB: u64 = 1024;
/// The buffer's first size.
const FIRST_MIB: u64 = 64;

/// Presents a place rests after it is given up. A list recorded before then
/// may be given to its queue a little later.
const REST: u64 = 4;
/// Presents the GPU must be past before a buffer a larger one replaced is
/// given back. A list binds the buffer by address, so one recorded before
/// the growth and run after it still reads the smaller buffer: it is kept
/// far longer than a place rests, and costs less than the buffer after it.
const LEFT_REST: u64 = 64;

/// The clock places rest by: the presents so far, and the last of them the
/// GPU is past. A place is given up at a present and is free `REST` presents
/// past it, counted on what the GPU has finished: a queue may hold a frame
/// for any length of time.
struct Clock<W> {
    presents: u64,
    /// The presents the GPU may still be working for, oldest first: each
    /// one's count, and what its queues had yet to finish.
    waiting: VecDeque<(u64, W)>,
    finished: u64,
}

impl<W> Clock<W> {
    const fn new() -> Self {
        Self { presents: 0, waiting: VecDeque::new(), finished: 0 }
    }

    /// The title has presented a frame while `pending` was still to run.
    /// `done` says whether what a present waited for has run.
    fn present(&mut self, pending: W, done: impl Fn(&W) -> bool) {
        self.presents += 1;
        self.waiting.push_back((self.presents, pending));
        // A title that places nothing never asks: the presents must not pile up.
        self.finished(done);
    }

    /// The last present the GPU is past: all it waited for has run, and all
    /// the presents before it waited for.
    fn finished(&mut self, done: impl Fn(&W) -> bool) -> u64 {
        while let Some(&(present, _)) = self.waiting.front().filter(|(_, pending)| done(pending)) {
            self.finished = present;
            self.waiting.pop_front();
        }
        self.finished
    }
}

/// What the queues had yet to finish at a present: each one's fence and the
/// value it reaches when they have.
type Pending = Vec<(ID3D12Fence, u64)>;

static CLOCK: Mutex<Clock<Pending>> = Mutex::new(Clock::new());

fn clock() -> MutexGuard<'static, Clock<Pending>> {
    CLOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn reached(pending: &Pending) -> bool {
    // SAFETY: the clock holds each fence. A removed device reports the
    // largest value: nothing more will run.
    pending.iter().all(|(fence, value)| unsafe { fence.GetCompletedValue() } >= *value)
}

/// The title has presented a frame.
pub(crate) fn presented() {
    let pending = crate::commands::queue_trace::pending_fences();
    clock().present(pending, reached);
}

/// Presents so far: when a place is given up.
pub(crate) fn presents() -> u64 {
    clock().presents
}

/// The last present the GPU is past: what places given up have rested to.
pub(crate) fn finished() -> u64 {
    clock().finished(reached)
}

/// Where things go. A place is a multiple of `STEP`, and offsets are 32 bits
/// in a walk. A new place is taken after the last one ever used; a place
/// given up rests, then is free, and the smallest free place that fits is
/// taken before a new one. A place is given up at a present, and taken when
/// the GPU is past another (`Clock`).
#[derive(Debug, PartialEq)]
struct Places {
    next: u64,
    bytes: u64,
    /// Free places and their sizes. No two touch.
    free: BTreeMap<u64, u64>,
    /// Places given up, oldest first: the present each was given up at, the
    /// place and its size.
    resting: VecDeque<(u64, u64, u64)>,
}

impl Places {
    fn new(bytes: u64) -> Self {
        Self { next: FIRST, bytes: Self::reach(bytes), free: BTreeMap::new(), resting: VecDeque::new() }
    }

    /// The part of a buffer of `bytes` bytes that places are taken in: whole
    /// steps, as far as an offset of 32 bits goes.
    fn reach(bytes: u64) -> u64 {
        bytes.min(u64::from(u32::MAX) + 1) / STEP * STEP
    }

    /// The buffer is now `bytes` long. Every place keeps its offset, and what
    /// follows the last place ever used can be taken.
    fn grow(&mut self, bytes: u64) {
        self.bytes = self.bytes.max(Self::reach(bytes));
    }

    /// The place for `bytes` more, if they fit, when the GPU is past present
    /// `finished`.
    fn take(&mut self, bytes: u64, finished: u64) -> Option<u64> {
        let size = bytes.checked_next_multiple_of(STEP).filter(|size| *size != 0)?;
        self.wake(finished);
        let fits = self
            .free
            .iter()
            .filter(|(_, free)| **free >= size)
            .min_by_key(|(_, free)| **free)
            .map(|(&at, &free)| (at, free));
        if let Some((at, free)) = fits {
            self.free.remove(&at);
            if free > size {
                self.free.insert(at + size, free - size);
            }
            return Some(at);
        }
        let at = self.next;
        if at.checked_add(size)? > self.bytes {
            return None;
        }
        self.next = at + size;
        Some(at)
    }

    /// Gives the place of `bytes` bytes up at present `now`.
    fn give(&mut self, at: u64, bytes: u64, now: u64) {
        if let Some(size) = bytes.checked_next_multiple_of(STEP).filter(|size| *size != 0) {
            self.resting.push_back((now, at, size));
        }
    }

    /// Frees the places that have rested.
    fn wake(&mut self, finished: u64) {
        while let Some(&(since, at, size)) = self.resting.front() {
            if finished < since.saturating_add(REST) {
                break;
            }
            self.resting.pop_front();
            self.release(at, size);
        }
    }

    /// Makes a place free, joined to the free places it touches. The last
    /// place of all goes back to what was never used.
    fn release(&mut self, mut at: u64, mut size: u64) {
        if let Some((&before, &length)) = self.free.range(..at).next_back()
            && before + length == at
        {
            self.free.remove(&before);
            at = before;
            size += length;
        }
        if let Some(length) = self.free.remove(&(at + size)) {
            size += length;
        }
        if at + size == self.next {
            self.next = at;
        } else {
            self.free.insert(at, size);
        }
    }

    /// Bytes in places that are taken or resting.
    fn held(&self) -> u64 {
        self.next - FIRST - self.free.values().sum::<u64>()
    }
}

/// The size to make a buffer of `bytes` bytes again at, when `size` more
/// bytes found no place after the first `used`: twice the size until they
/// fit, and no more than `most`. None when it cannot grow to hold them.
fn grown(bytes: u64, used: u64, size: u64, most: u64) -> Option<u64> {
    let needed = used.checked_add(size)?;
    let mut larger = bytes.max(STEP).checked_mul(2)?;
    while larger < needed {
        larger = larger.checked_mul(2)?;
    }
    let larger = larger.min(most);
    (larger > bytes && larger >= needed).then_some(larger)
}

/// The buffer's first size and the most it may grow to, in bytes.
fn sizes() -> (u64, u64) {
    let most = std::env::var("TUXBOX_CONSOLE_HEAP_MB")
        .ok()
        .and_then(|mib| mib.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIB)
        .clamp(1, 4096)
        << 20;
    ((FIRST_MIB << 20).min(most), most)
}

/// An offset in the buffer as an index into its mapping.
fn index(offset: u64) -> usize {
    usize::try_from(offset).expect("64-bit usize")
}

struct Space {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    address: u64,
    bytes: u64,
}

// SAFETY: an upload buffer's mapping is valid on any thread until the buffer
// is released, and every write goes through the heap's lock.
unsafe impl Send for Space {}

impl Space {
    fn new(device: &ID3D12Device, bytes: u64) -> Option<Self> {
        let mib = bytes >> 20;
        let made = super::blas::upload_buffer(device, bytes).and_then(|buffer| {
            let mut mapped = core::ptr::null_mut();
            // SAFETY: an upload buffer may stay mapped for its whole life.
            unsafe { buffer.Map(0, None, Some(&mut mapped)) }?;
            Ok((buffer, mapped.cast::<u8>()))
        });
        match made {
            Ok((buffer, mapped)) if !mapped.is_null() => {
                // SAFETY: the mapping spans the buffer, which is larger than this.
                unsafe { core::ptr::write_bytes(mapped, 0, index(FIRST)) };
                // SAFETY: the buffer was just made and is still held.
                let address = unsafe { buffer.GetGPUVirtualAddress() };
                crate::diagnostics::log(&format!("console structures: a buffer of {mib} MiB at {address:#x}"));
                Some(Self { buffer, mapped, address, bytes })
            }
            Ok(_) => None,
            Err(error) => {
                crate::diagnostics::log(&format!(
                    "console structures: no buffer of {mib} MiB ({:#010x}); what does not fit is not placed",
                    error.code().0
                ));
                None
            }
        }
    }

    /// A buffer of `bytes` bytes that begins as this one does for `used` bytes.
    fn larger(&self, device: &ID3D12Device, bytes: u64, used: u64) -> Option<Self> {
        let larger = Self::new(device, bytes)?;
        let used = used.min(self.bytes).min(larger.bytes);
        // SAFETY: both mappings span `used` bytes, and they are two buffers.
        unsafe { core::ptr::copy_nonoverlapping(self.mapped, larger.mapped, index(used)) };
        Some(larger)
    }

    /// Copies `bytes` to `at`, the place `Places` gave for them.
    fn put(&mut self, at: u64, bytes: &[u8]) {
        let end = at + bytes.len() as u64;
        let padded = end.next_multiple_of(STEP);
        if padded > self.bytes {
            return;
        }
        // SAFETY: the place and the rest of its last step are inside the
        // mapping. What a walk may still read is kept apart by `Places`,
        // which rests a place given up before it is taken again.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.add(index(at)), bytes.len());
            core::ptr::write_bytes(self.mapped.add(index(end)), 0, index(padded - end));
        }
    }

    fn holds(&self, at: u64, bytes: &[u8]) -> bool {
        // SAFETY: `at` and the length come from an earlier `put` of this size.
        at.checked_add(bytes.len() as u64).is_some_and(|end| end <= self.bytes)
            && unsafe { core::slice::from_raw_parts(self.mapped.add(index(at)), bytes.len()) } == bytes
    }
}

/// A bottom-level structure in the buffer: its place and its header, which a
/// scene's instance records are made from.
#[derive(Clone, Copy)]
pub(crate) struct Placed {
    pub(crate) offset: u64,
    pub(crate) header: [u8; 64],
}

/// A scene in the buffer.
#[derive(Debug, PartialEq)]
struct Scene {
    at: u64,
    bytes: usize,
    /// The places of the structures its instance records name, each once.
    structures: Vec<u64>,
}

/// A build whose geometry is read once more, after the GPU has had the frame
/// it was recorded in.
pub(crate) struct Reread {
    /// Which of the builds at its address it is for (`Book::begun`).
    pub(crate) generation: u64,
    /// The present the GPU must be past.
    pub(crate) due: u64,
    /// Of the structure written at the call, 0 when none was.
    pub(crate) digest: u64,
    pub(crate) geometry: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
}

/// What the buffer holds and under which names: the part that needs no
/// device.
struct Book {
    places: Places,
    structures: HashMap<u64, Placed>,
    /// For each address a structure is named at, the bytes of title memory
    /// that structure is sure to cover from there.
    extents: BTreeMap<u64, u64>,
    /// Structures given up because the title built another over them.
    overlapped: u64,
    /// For each address the title has built or rehydrated at, how many times:
    /// a reading taken for one build is of no use once another came there.
    generations: BTreeMap<u64, u64>,
    /// The builds whose geometry is read once more, by their address.
    pending: BTreeMap<u64, Reread>,
    /// For each structure's place, its size and how many hold it: the
    /// addresses that name it and the scenes whose instance records do.
    named: HashMap<u64, (u64, u32)>,
    /// The scene the title built at each address.
    scenes: HashMap<u64, Scene>,
    /// The last block of scene offsets and its place.
    offsets: Option<([u32; SCENES], u64)>,
}

impl Default for Book {
    /// The book of no buffer: no place can be taken.
    fn default() -> Self {
        Self::new(0)
    }
}

impl Book {
    fn new(bytes: u64) -> Self {
        Self {
            places: Places::new(bytes),
            structures: HashMap::new(),
            extents: BTreeMap::new(),
            overlapped: 0,
            generations: BTreeMap::new(),
            pending: BTreeMap::new(),
            named: HashMap::new(),
            scenes: HashMap::new(),
            offsets: None,
        }
    }

    /// Names the structure of `bytes` bytes at `placed` by `addresses`. What
    /// an address named before loses that name, and a place no address names
    /// any more is given up.
    fn name(&mut self, addresses: &[u64], placed: Placed, bytes: u64, now: u64) {
        self.named.entry(placed.offset).or_insert((bytes, 0)).1 += 1;
        for &address in addresses.iter().filter(|address| **address != 0) {
            if let Some(entry) = self.named.get_mut(&placed.offset) {
                entry.1 += 1;
            }
            if let Some(old) = self.structures.insert(address, placed) {
                self.unname(old.offset, now);
            }
        }
        // The count held for the naming itself: without an address the place
        // is given up at once.
        self.unname(placed.offset, now);
    }

    fn unname(&mut self, offset: u64, now: u64) {
        let Some(entry) = self.named.get_mut(&offset) else { return };
        entry.1 = entry.1.saturating_sub(1);
        if entry.1 == 0 {
            let bytes = self.named.remove(&offset).map_or(0, |(bytes, _)| bytes);
            self.places.give(offset, bytes, now);
        }
    }

    /// The title has a structure of at least `extent` bytes at each of
    /// `addresses`. A structure named at an address inside those bytes, or
    /// whose own bytes reach one of the addresses, is one the title has
    /// written over: nothing else says that it dropped it. A reading pending
    /// for a build at an address inside those bytes is for memory the title
    /// has written over too, whether that build placed a structure or not.
    fn claim(&mut self, addresses: &[u64], extent: u64, now: u64) {
        for &address in addresses.iter().filter(|address| **address != 0) {
            let inside = address.checked_add(extent).filter(|_| extent > 1).map(|end| address + 1..end);
            let mut gone: Vec<u64> =
                inside.clone().map_or_else(Vec::new, |inside| self.extents.range(inside).map(|(at, _)| *at).collect());
            let waiting: Vec<u64> =
                inside.map_or_else(Vec::new, |inside| self.generations.range(inside).map(|(at, _)| *at).collect());
            if let Some((&before, &reach)) = self.extents.range(..address).next_back()
                && before.saturating_add(reach) > address
            {
                gone.push(before);
            }
            for at in gone.into_iter().filter(|at| !addresses.contains(at)) {
                self.forget(at, now);
                self.stale(at);
                self.overlapped += 1;
            }
            for at in waiting.into_iter().filter(|at| !addresses.contains(at)) {
                self.stale(at);
            }
            self.extents.insert(address, extent);
        }
    }

    /// What was read, or waits to be read, for the last build at `address`
    /// is no longer wanted.
    fn stale(&mut self, address: u64) {
        self.pending.remove(&address);
        if let Some(generation) = self.generations.get_mut(&address) {
            *generation += 1;
        }
    }

    /// The title builds or rehydrates at `address`: the number of this
    /// build there. A reading pending for an earlier one is dropped.
    fn begun(&mut self, address: u64) -> u64 {
        self.pending.remove(&address);
        let generation = self.generations.entry(address).or_insert(0);
        *generation += 1;
        *generation
    }

    /// Whether build `generation` at `address` is still the last one there
    /// and nothing was built over it.
    fn current(&self, address: u64, generation: u64) -> bool {
        self.generations.get(&address) == Some(&generation)
    }

    /// The geometry of a build at `address` is read once more later, unless
    /// that build is already not the last one there.
    fn read_again(&mut self, address: u64, pending: Reread) {
        if self.current(address, pending.generation) {
            self.pending.insert(address, pending);
        }
    }

    /// The pending readings the GPU is far enough for, taken out.
    fn take_due(&mut self, finished: u64) -> Vec<(u64, Reread)> {
        let due: Vec<u64> =
            self.pending.iter().filter(|(_, pending)| pending.due <= finished).map(|(at, _)| *at).collect();
        due.into_iter().filter_map(|at| self.pending.remove(&at).map(|pending| (at, pending))).collect()
    }

    /// What `address` named is no longer the title's structure.
    fn forget(&mut self, address: u64, now: u64) {
        self.extents.remove(&address);
        if let Some(old) = self.structures.remove(&address) {
            self.unname(old.offset, now);
        }
    }

    /// The title now has a structure of at least `extent` bytes at
    /// `addresses`, placed here or not. What it was built over is given up
    /// either way: the title has written over it whether or not the new
    /// structure found room in the buffer.
    fn built_over(&mut self, addresses: &[u64], placed: Option<Placed>, bytes: u64, extent: u64, now: u64) -> bool {
        self.claim(addresses, extent, now);
        self.structure(addresses, placed, bytes, now)
    }

    /// The structure of `bytes` bytes the title has at `addresses` is at
    /// `placed`, or it found no place: then what those addresses named is no
    /// longer the title's structure, and they name nothing.
    fn structure(&mut self, addresses: &[u64], placed: Option<Placed>, bytes: u64, now: u64) -> bool {
        match placed {
            Some(placed) => self.name(addresses, placed, bytes, now),
            None => addresses.iter().for_each(|&address| self.forget(address, now)),
        }
        placed.is_some()
    }

    /// Whether each of these places still holds a structure. One given up
    /// since its place was read may be written over.
    fn holds(&self, structures: &[u64]) -> bool {
        structures.iter().all(|offset| self.named.contains_key(offset))
    }

    /// The scene the title built at `address` is now the `bytes` bytes at
    /// `at`, and its instance records name the structures at `structures`.
    /// It holds their places for as long as it is seen: a walk reaches them
    /// through it whatever their addresses name by then.
    fn scene(&mut self, address: u64, at: u64, bytes: usize, structures: &[u64], now: u64) {
        let mut structures = structures.to_vec();
        structures.sort_unstable();
        structures.dedup();
        for offset in &structures {
            if let Some(entry) = self.named.get_mut(offset) {
                entry.1 += 1;
            }
        }
        // The new scene holds what both name before the old one lets go.
        let old = self.scenes.insert(address, Scene { at, bytes, structures });
        self.unsee(old, now);
    }

    /// The scene at `address` could not be written again: the one before it
    /// is not what the title has there, so it is no longer seen.
    fn drop_scene(&mut self, address: u64, now: u64) {
        let old = self.scenes.remove(&address);
        self.unsee(old, now);
    }

    /// Gives up the place of a scene no longer seen, and its hold on its
    /// structures: they rest from the same present as the scene.
    fn unsee(&mut self, scene: Option<Scene>, now: u64) {
        let Some(scene) = scene else { return };
        self.places.give(scene.at, scene.bytes as u64, now);
        for offset in scene.structures {
            self.unname(offset, now);
        }
    }

    /// The block of scene offsets last bound is now at `at`.
    fn block(&mut self, offsets: [u32; SCENES], at: u64, now: u64) {
        if let Some((_, old)) = self.offsets.replace((offsets, at)) {
            self.places.give(old, STEP, now);
        }
    }
}

#[derive(Default)]
struct Inner {
    space: Option<Space>,
    /// The buffer could not be made.
    closed: bool,
    /// The most the buffer may grow to, in bytes.
    most: u64,
    /// Buffers left for a larger one, and the present each was left at.
    left: Vec<(u64, Space)>,
    book: Book,
}

impl Inner {
    fn write(&mut self, device: &ID3D12Device, bytes: &[u8]) -> Option<u64> {
        if self.closed {
            return None;
        }
        if self.space.is_none() {
            let (first, most) = sizes();
            self.most = most;
            self.space = Space::new(device, first);
            self.closed = self.space.is_none();
            if let Some(space) = &self.space {
                self.book.places = Places::new(space.bytes);
            }
        }
        let finished = finished();
        // A buffer left for a larger one has rested as a place given up does.
        self.left.retain(|(since, _)| finished < since.saturating_add(LEFT_REST));
        let size = bytes.len() as u64;
        let mut at = self.book.places.take(size, finished);
        if at.is_none() && self.grow(device, size) {
            at = self.book.places.take(size, finished);
        }
        let space = self.space.as_mut()?;
        match at {
            Some(at) => space.put(at, bytes),
            None => {
                static FULL: Once = Once::new();
                let (held, structures, scenes) =
                    (self.book.places.held() >> 20, self.book.structures.len(), self.book.scenes.len());
                crate::diagnostics::log_once(&FULL, || {
                    format!(
                        "console structures: no place for {} bytes with {held} MiB held ({structures} structures, {scenes} scene addresses); it is not placed (TUXBOX_CONSOLE_HEAP_MB)",
                        bytes.len()
                    )
                });
            }
        }
        at
    }

    /// Makes the buffer again, larger, when `size` more bytes found no place.
    /// True when it grew. A buffer that cannot be made larger stays as it is
    /// and is not asked again.
    fn grow(&mut self, device: &ID3D12Device, size: u64) -> bool {
        let Some(space) = self.space.as_ref() else { return false };
        let used = self.book.places.next;
        let size = size.checked_next_multiple_of(STEP);
        let Some(bytes) = size.and_then(|size| grown(space.bytes, used, size, self.most)) else { return false };
        let Some(larger) = space.larger(device, bytes, used) else {
            self.most = space.bytes;
            return false;
        };
        self.book.places.grow(larger.bytes);
        if let Some(smaller) = self.space.replace(larger) {
            self.left.push((presents(), smaller));
        }
        true
    }
}

/// The console-format structures of one device.
#[derive(Default)]
pub(crate) struct ConsoleHeap(Mutex<Inner>);

impl ConsoleHeap {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Places an expanded bottom-level structure and names it by the
    /// addresses the title knows it at. False when it could not be placed:
    /// those addresses then name nothing.
    ///
    /// `extent` is how many bytes of title memory the title's own structure
    /// is sure to cover from each address: what was named inside them is
    /// given up (`Book::claim`), whether or not this structure finds room.
    /// 0 claims nothing.
    pub(crate) fn structure(&self, device: &ID3D12Device, addresses: &[u64], bytes: &[u8], extent: u64) -> bool {
        let mut inner = self.lock();
        let placed = bytes
            .get(..64)
            .and_then(|header| <[u8; 64]>::try_from(header).ok())
            .and_then(|header| Some(Placed { offset: inner.write(device, bytes)?, header }));
        inner.book.built_over(addresses, placed, bytes.len() as u64, extent, presents())
    }

    /// The title builds or rehydrates at `address` (`Book::begun`). 0 names nothing.
    pub(crate) fn begun(&self, address: u64) -> u64 {
        if address == 0 { 0 } else { self.lock().book.begun(address) }
    }

    /// Reads the geometry of a build at `address` once more later (`Book::read_again`).
    pub(crate) fn read_again(&self, address: u64, pending: Reread) {
        self.lock().book.read_again(address, pending);
    }

    /// The readings that are due: the GPU is past the present each waited for.
    pub(crate) fn due(&self) -> Vec<(u64, Reread)> {
        self.lock().book.take_due(finished())
    }

    /// `structure` for a reading taken out by `due`: None, and nothing
    /// placed, when build `generation` is no longer the last one at
    /// `address` or was built over since. The check and the placing are one
    /// step under the buffer's lock, so a build recorded meanwhile on another
    /// list either comes first and makes this reading stale, or comes after
    /// and replaces what it placed.
    pub(crate) fn structure_if_current(
        &self,
        device: &ID3D12Device,
        address: u64,
        generation: u64,
        bytes: &[u8],
        extent: u64,
    ) -> Option<bool> {
        let mut inner = self.lock();
        if !inner.book.current(address, generation) {
            return None;
        }
        let placed = bytes
            .get(..64)
            .and_then(|header| <[u8; 64]>::try_from(header).ok())
            .and_then(|header| Some(Placed { offset: inner.write(device, bytes)?, header }));
        Some(inner.book.built_over(&[address], placed, bytes.len() as u64, extent, presents()))
    }

    /// Structures given up so far because the title built another over them.
    pub(crate) fn overlapped(&self) -> u64 {
        self.lock().book.overlapped
    }

    /// Names a structure without placing bytes, for tests of what reads the names.
    #[cfg(test)]
    pub(crate) fn name(&self, addresses: &[u64], placed: Placed) {
        self.lock().book.name(addresses, placed, 0, 0);
    }

    /// The structure the title knows at `address`, if one was placed.
    pub(crate) fn placed(&self, address: u64) -> Option<Placed> {
        self.lock().book.structures.get(&address).copied()
    }

    /// The title has built something else at `address`: what was named there
    /// is no longer its structure.
    pub(crate) fn forget(&self, address: u64) {
        self.lock().book.forget(address, presents());
    }

    /// Places a scene built at the title's `address` and returns its place.
    /// `structures` are the places its instance records name, as `placed`
    /// gave them: the scene holds them for as long as it is seen. The same
    /// bytes as the scene already there keep its place. A scene that finds
    /// no place, or names a place given up since, is no longer seen at all.
    pub(crate) fn scene(&self, device: &ID3D12Device, address: u64, bytes: &[u8], structures: &[u64]) -> Option<u64> {
        let mut inner = self.lock();
        if let (Some(scene), Some(space)) = (inner.book.scenes.get(&address), inner.space.as_ref())
            && scene.bytes == bytes.len()
            && space.holds(scene.at, bytes)
        {
            return Some(scene.at);
        }
        let at = if inner.book.holds(structures) { inner.write(device, bytes) } else { None };
        let Some(at) = at else {
            inner.book.drop_scene(address, presents());
            return None;
        };
        inner.book.scene(address, at, bytes.len(), structures, presents());
        Some(at)
    }

    /// The place of the scene the title built at `address`.
    pub(crate) fn scene_at(&self, address: u64) -> Option<u64> {
        self.lock().book.scenes.get(&address).map(|scene| scene.at)
    }

    /// The GPU addresses to bind for a walk given these scene offsets: the
    /// buffer, and a block in it that holds the offsets. None while nothing
    /// was placed, when the buffer the walk already has serves.
    pub(crate) fn bind(&self, device: &ID3D12Device, offsets: [u32; SCENES]) -> Option<(ID3D12Resource, u64, u64)> {
        let mut inner = self.lock();
        let block = match inner.book.offsets {
            Some((last, at)) if last == offsets => at,
            _ => {
                let mut words = [0u8; STEP_BYTES];
                for (word, offset) in words.chunks_exact_mut(4).zip(offsets) {
                    word.copy_from_slice(&offset.to_le_bytes());
                }
                let at = inner.write(device, &words)?;
                inner.book.block(offsets, at, presents());
                at
            }
        };
        let space = inner.space.as_ref()?;
        Some((space.buffer.clone(), space.address, space.address + block))
    }

    /// The buffer and its address, taken together: a list that binds the
    /// address holds the buffer, since a larger one may replace it before
    /// that list has run.
    pub(crate) fn buffer_held(&self) -> Option<(ID3D12Resource, u64)> {
        self.lock().space.as_ref().map(|space| (space.buffer.clone(), space.address))
    }

    /// Structures named, scene addresses named, and bytes in places that are
    /// taken or resting.
    pub(crate) fn totals(&self) -> (usize, usize, u64) {
        let inner = self.lock();
        (
            inner.book.structures.len(),
            inner.book.scenes.len(),
            inner.space.as_ref().map_or(0, |_| inner.book.places.held()),
        )
    }
}

#[cfg(test)]
#[path = "../tests/device/console_heap.rs"]
mod tests;
