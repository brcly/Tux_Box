//! What noting a batch as a reader of its textures asks of the fences, and
//! what it costs.
use super::{Setup, chain, color_plane, desc, hardware_device};
use crate::device::heap::backing::TEST_SERIAL;
use crate::device::placement::{Images, Texture, latest_upload, lock, note_readers, other_readers};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;
use windows::Win32::Foundation::{E_NOTIMPL, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
use windows::core::{GUID, HRESULT, Interface};

/// A fence that counts the questions it is asked. Queues do not take it.
#[repr(C)]
struct Counting {
    table: *const [usize; 11],
    refs: AtomicU32,
    queries: AtomicU64,
    values: AtomicU64,
    reached: AtomicU64,
}

impl Counting {
    fn new(reached: u64) -> (ID3D12Fence, &'static Self) {
        let mut table = [unused as *const () as usize; 11];
        table[0] = query as *const () as usize;
        table[1] = add_ref as *const () as usize;
        table[2] = release as *const () as usize;
        table[8] = completed as *const () as usize;
        // Leaked: a test makes a handful.
        let this: &'static Self = Box::leak(Box::new(Self {
            table: Box::leak(Box::new(table)),
            refs: AtomicU32::new(1),
            queries: AtomicU64::new(0),
            values: AtomicU64::new(0),
            reached: AtomicU64::new(reached),
        }));
        (unsafe { ID3D12Fence::from_raw(std::ptr::from_ref(this).cast_mut().cast()) }, this)
    }
}

unsafe extern "system" fn unused() -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn query(this: &Counting, _iid: &GUID, object: &mut *const Counting) -> HRESULT {
    this.queries.fetch_add(1, Ordering::Relaxed);
    this.refs.fetch_add(1, Ordering::Relaxed);
    *object = this;
    S_OK
}

unsafe extern "system" fn add_ref(this: &Counting) -> u32 {
    this.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(this: &Counting) -> u32 {
    this.refs.fetch_sub(1, Ordering::Relaxed) - 1
}

unsafe extern "system" fn completed(this: &Counting) -> u64 {
    this.values.fetch_add(1, Ordering::Relaxed);
    this.reached.load(Ordering::Relaxed)
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn noting_readers_asks_each_other_fence_once() {
    let Some(setup) = Setup::new(&chain(), 8) else { return };
    let fences: Vec<_> = (0..5).map(|_| Counting::new(0)).collect();
    let asked = |of: fn(&Counting) -> &AtomicU64| fences.iter().map(|f| of(f.1).load(Ordering::Relaxed)).sum::<u64>();
    for tick in 1..=2 {
        for (reader, _) in &fences {
            note_readers(&setup.textures, reader, tick);
        }
    }
    assert_eq!(lock(&setup.textures[0].order).readers.len(), 5);
    let values = asked(|f| &f.values);
    note_readers(&setup.textures, &fences[0].0, 3);
    assert_eq!(asked(|f| &f.values) - values, 4, "a batch asks each other queue's fence once");
    assert_eq!(other_readers(&setup.textures, &fences[0].0).len(), 4);
    assert_eq!(asked(|f| &f.queries), 0, "comparing fences asks the objects nothing");
    for (fence, counts) in &fences {
        // One reference per texture, and the test's own.
        assert_eq!(counts.refs.load(Ordering::Relaxed), 9);
        counts.reached.store(3, Ordering::Relaxed);
        assert!(!other_readers(&setup.textures, fence).iter().any(|(other, _)| other == fence));
    }
    note_readers(&setup.textures, &fences[0].0, 4);
    assert_eq!(lock(&setup.textures[0].order).readers.len(), 1, "readers that finished are dropped");
}

/// Opens the gates when a failed test leaves, so that its queues can go.
struct Gates(Vec<ID3D12Fence>);

impl Drop for Gates {
    fn drop(&mut self) {
        for gate in &self.0 {
            unsafe { gate.Signal(u64::MAX) }.unwrap();
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_texture_waits_for_its_readers_on_both_queues() {
    let Some(mut setup) = Setup::new(&chain(), 2) else { return };
    let device = setup.device.clone();
    setup.refresh();
    let fence = || -> ID3D12Fence { unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap() };
    let queues = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE].map(|kind| {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() };
        (unsafe { device.CreateCommandQueue::<ID3D12CommandQueue>(&desc) }.unwrap(), fence(), fence())
    });
    let _gates = Gates(queues.iter().map(|queue| queue.1.clone()).collect());
    let reached = |fence: &ID3D12Fence, value: u64| {
        let begin = Instant::now();
        while unsafe { fence.GetCompletedValue() } < value && begin.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(unsafe { fence.GetCompletedValue() } >= value, "the fence never reached {value}");
    };
    // Each queue's batches stay open until its gate is. The direct queue reads
    // the first texture, and the compute queue both.
    let (direct, compute) = (&queues[0], &queues[1]);
    let batch = |queue: &(ID3D12CommandQueue, ID3D12Fence, ID3D12Fence), textures: &[Arc<Texture>], tick: u64| unsafe {
        queue.0.Wait(&queue.1, tick).unwrap();
        queue.0.Signal(&queue.2, tick).unwrap();
        note_readers(textures, &queue.2, tick);
    };
    batch(direct, &setup.textures[..1], 1);
    batch(compute, &setup.textures, 2);
    batch(direct, &setup.textures[..1], 3);
    let waits = |reader: &ID3D12Fence, textures: &[Arc<Texture>]| -> Vec<_> {
        other_readers(textures, reader).into_iter().map(|(fence, value)| (fence.as_raw(), value)).collect()
    };
    let (d, c) = ((direct.2.as_raw(), 3), (compute.2.as_raw(), 2));
    assert_eq!(waits(&compute.2, &setup.textures), [d], "the latest read of the other queue, and not its own");
    assert_eq!(waits(&direct.2, &setup.textures), [c]);
    assert_eq!(waits(&compute.2, &setup.textures[1..]), [], "only the compute queue reads the second");
    assert_eq!(waits(&fence(), &setup.textures), [c, d], "a third queue waits for both");
    // A changed texture is uploaded after its readers on both queues.
    let before = latest_upload(&setup.textures);
    let change = |setup: &Setup, texture: usize| unsafe {
        *setup.host_byte(setup.textures[texture].address + setup.textures[texture].mips[0].source.start) ^= 255
    };
    change(&setup, 0);
    setup.refresh();
    let uploaded = latest_upload(&setup.textures[..1]);
    assert!(uploaded > before);
    assert_eq!(lock(&setup.textures[0].order).readers.len(), 0, "the upload stands for the reads it waited for");
    assert_eq!(lock(&setup.textures[1].order).readers.len(), 1, "the other texture keeps its own");
    assert_eq!(waits(&direct.2, &setup.textures), [c]);
    unsafe { direct.1.Signal(3) }.unwrap();
    reached(&direct.2, 3);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        unsafe { setup.transfer.fence.GetCompletedValue() } < uploaded,
        "the compute queue still reads the texture"
    );
    unsafe { compute.1.Signal(2) }.unwrap();
    reached(&compute.2, 2);
    reached(&setup.transfer.fence, uploaded);
    assert_eq!(waits(&direct.2, &setup.textures), [], "a finished read is not waited for");
}

/// What one batch over 33,000 textures costs, for a few queues that take
/// turns. Run with `--ignored --nocapture` on a GPU.
#[test]
#[ignore]
fn noting_readers_cost() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let count = 33_000u64;
    let desc = desc(64, DXGI_FORMAT_BC1_UNORM, 0x105, 1);
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.next_multiple_of(plane.alignment);
    let guest = unsafe { VirtualAlloc(None, (stride * (count + 1)) as usize, MEM_RESERVE, PAGE_NOACCESS) };
    let first = (guest as u64).next_multiple_of(plane.alignment);
    let images = Arc::new(Images::default());
    let textures: Vec<_> =
        (0..count).map(|i| Texture::new(&device, &images, first + i * stride, &desc, None).unwrap()).collect();
    let fence = || -> ID3D12Fence { unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap() };
    let per = |begin: Instant, n: u64| begin.elapsed().as_nanos() as f64 / n as f64;
    let (one, other) = (fence(), fence());
    let calls = 1_000_000;
    let begin = Instant::now();
    (0..calls).for_each(|_| drop(std::hint::black_box(&one).clone()));
    println!("AddRef and Release: {:.1} ns", per(begin, calls));
    let begin = Instant::now();
    (0..calls).for_each(|_| drop(std::hint::black_box(&one).cast::<windows::core::IUnknown>().unwrap()));
    println!("QueryInterface and Release: {:.1} ns", per(begin, calls));
    let begin = Instant::now();
    (0..calls).for_each(|_| _ = std::hint::black_box(std::hint::black_box(&one) == &other));
    println!("unequal fences compared: {:.1} ns", per(begin, calls));
    let begin = Instant::now();
    (0..calls).for_each(|_| _ = std::hint::black_box(unsafe { one.GetCompletedValue() }));
    println!("GetCompletedValue: {:.1} ns", per(begin, calls));
    let mut total = 0u64;
    for _ in 0..3 {
        let begin = Instant::now();
        for texture in &textures {
            total += lock(&texture.order).uploaded;
        }
        println!("walk and lock: {:.1} ns per texture ({total})", per(begin, count));
    }
    for queues in 1..=8usize {
        for busy in [true, false] {
            let real: Vec<_> = (0..queues).map(|_| fence()).collect();
            let fake: Vec<_> = (0..queues).map(|_| Counting::new(0)).collect();
            for texture in &textures {
                lock(&texture.order).readers.clear();
            }
            let mut spent = [0f64; 2];
            for tick in 1..=6u64 {
                for (q, reader) in real.iter().enumerate() {
                    let begin = Instant::now();
                    note_readers(&textures, reader, tick);
                    if tick > 2 {
                        spent[0] += begin.elapsed().as_secs_f64() * 1e3 / (4 * queues) as f64;
                    }
                    if !busy {
                        unsafe { real[q].Signal(tick) }.unwrap();
                    }
                }
            }
            for texture in &textures {
                lock(&texture.order).readers.clear();
            }
            let (mut queries, mut values) = (0, 0);
            for tick in 1..=6u64 {
                for (reader, counts) in &fake {
                    let asked = |of: fn(&Counting) -> &AtomicU64| {
                        fake.iter().map(|f| of(f.1).load(Ordering::Relaxed)).sum::<u64>()
                    };
                    let before = (asked(|f| &f.queries), asked(|f| &f.values));
                    let begin = Instant::now();
                    note_readers(&textures, reader, tick);
                    if tick > 2 {
                        spent[1] += begin.elapsed().as_secs_f64() * 1e3 / (4 * queues) as f64;
                    }
                    if !busy {
                        counts.reached.store(tick, Ordering::Relaxed);
                    }
                    queries = asked(|f| &f.queries) - before.0;
                    values = asked(|f| &f.values) - before.1;
                }
            }
            println!(
                "{queues} queues, {}: {:.2} ms per batch (counting fences {:.2} ms), {queries} QueryInterface, {values} GetCompletedValue",
                if busy { "all busy" } else { "all done" },
                spent[0],
                spent[1],
            );
            for texture in &textures {
                lock(&texture.order).readers.clear();
            }
        }
    }
    drop(textures);
    unsafe { VirtualFree(guest, 0, MEM_RELEASE).unwrap() };
}
