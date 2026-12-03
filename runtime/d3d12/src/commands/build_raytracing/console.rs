//! The title's structure calls, answered with console-format structures for
//! its ray walks (`device::console_heap`, `TUXBOX_CONSOLE_STRUCTURES`).
//!
//! - A rehydration expands each packed structure with the geometry the call
//!   names (`packed_structure`, `title_geometry`) and places the result.
//! - A top-level build reads the title's instance records, writes the scene
//!   over the instances whose structure is placed (`tuxbox_bvh_layout`) and
//!   places it under the address the title builds at. The scene holds the
//!   places it names. A walk dispatched later finds it by the address the
//!   title binds.
//!
//! - A bottom-level build is written from the geometry it names
//!   (`console_structure`) when that geometry is final in title memory at the
//!   call: packed positions, which the title streams in. A mesh in float
//!   positions is mostly one the GPU writes after the call, so its structure
//!   is left out and its instances stay out of the scene
//!   (`TUXBOX_CONSOLE_BUILT`).
use super::{Entry, console_structure, packed_structure, title_geometry};
use crate::device::console_heap::{self, ConsoleHeap, Placed, Reread};
use crate::device::{blas, ray_build};
use crate::diagnostics::log;
use std::sync::atomic::{AtomicU64, Ordering};
use tuxbox_bvh_layout::{Bounds, Instance, Structure, header, write_scene};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::IUnknown;

type Build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC;

/// A D3D12 instance record.
const INSTANCE: usize = Instance::BYTES;
/// More instances than this are not read: no scene of the title comes near.
const LIMIT: usize = 1 << 20;
/// A scene of this many instances or more is one of the world's.
const LARGE: usize = 1024;

/// Whether the `count`-th of something is worth a line in the log.
fn told(count: u64) -> bool {
    count <= 16 || count.is_power_of_two()
}

/// The `count` instance records at `address`, and where they are kept.
///
/// # Safety
/// `owner` is the list's controlling guest device.
unsafe fn instance_records(
    owner: &IUnknown,
    address: u64,
    count: usize,
    indirect: bool,
) -> (&'static str, Option<Vec<u8>>) {
    if count > LIMIT {
        return ("too many to read", None);
    }
    let read = |address: u64, out: &mut [u8]| -> Option<&'static str> {
        // SAFETY: as this function's.
        if unsafe { super::read_upload(owner, address, out) }.is_ok() {
            return Some("an upload buffer");
        }
        super::gpu_memory(owner).read_bytes(address, out).then_some("title memory")
    };
    let mut records = vec![0u8; count * if indirect { 8 } else { INSTANCE }];
    let Some(place) = read(address, &mut records) else {
        // SAFETY: as this function's.
        let gpu = unsafe { blas::default_instances(owner, address) }.is_ok();
        return (if gpu { "a buffer only the GPU reads" } else { "memory that cannot be read" }, None);
    };
    if !indirect {
        return (place, Some(records));
    }
    let mut out = vec![0u8; count * INSTANCE];
    for (pointer, record) in records.chunks_exact(8).zip(out.chunks_exact_mut(INSTANCE)) {
        if read(u64::from_le_bytes(core::array::from_fn(|byte| pointer[byte])), record).is_none() {
            return ("pointers to memory that cannot be read", None);
        }
    }
    (if place == "title memory" { "pointers in title memory" } else { "pointers in an upload buffer" }, Some(out))
}

/// The expansion of one entry of a rehydration call.
///
/// # Safety
/// `build` is the title's description, live for the call.
unsafe fn expanded(memory: &super::Buffers, build: &Build, alias: u64) -> Result<Vec<u8>, &'static str> {
    let inputs = &build.Inputs;
    // SAFETY: the title supplies the descriptions for the duration of the call.
    if inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL || !unsafe { ray_build::valid(inputs) }
    {
        return Err("inputs that are not valid bottom-level inputs");
    }
    let packed = [build.SourceAccelerationStructureData, build.DestAccelerationStructureData, alias]
        .into_iter()
        .find_map(|address| title_geometry::structure_at(memory, address))
        .ok_or("the structure cannot be read")?;
    // SAFETY: `ray_build::valid` checked the layout and every pointer.
    let geometry = unsafe { title_geometry::read(memory, inputs) }?;
    packed_structure::unpack(
        &packed,
        &|index, primitive| title_geometry::corners(&geometry, index, primitive),
        &|index| title_geometry::transform(&geometry, index),
    )
}

/// A rehydration call, before anything else is decided about it.
///
/// # Safety
/// `owner` is the list's controlling guest device; `builds` holds the
/// title's descriptions for the call, and `addresses` is null or holds as many.
pub(super) unsafe fn rehydrated(owner: &IUnknown, builds: &[Build], addresses: *const u64) {
    if !console_heap::enabled() {
        return;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static PLACED: AtomicU64 = AtomicU64::new(0);
    static LEFT: AtomicU64 = AtomicU64::new(0);
    // SAFETY: as this function's.
    let (heap, device) = unsafe { blas::console(owner) };
    let mut placed = 0u64;
    for (index, build) in builds.iter().enumerate() {
        // SAFETY: `addresses` is not null here and holds an entry for each build (`# Safety`).
        let alias = if addresses.is_null() { 0 } else { unsafe { addresses.add(index).read_unaligned() } };
        // What the title had built at these addresses is gone: so is its second reading.
        heap.begun(build.DestAccelerationStructureData);
        heap.begun(alias);
        // SAFETY: as this function's.
        let why = match unsafe { expanded(super::gpu_memory(owner), build, alias) } {
            // The expansion is what the title has there, byte for byte: so is its length.
            Ok(bytes)
                if heap.structure(
                    device,
                    &[build.DestAccelerationStructureData, alias],
                    &bytes,
                    bytes.len() as u64,
                ) =>
            {
                placed += 1;
                continue;
            }
            Ok(_) => "the buffer has no room",
            Err(why) => why,
        };
        let left = LEFT.fetch_add(1, Ordering::Relaxed) + 1;
        if told(left) {
            log(&format!(
                "console structures: the structure at {:#x} is not placed: {why} (#{left})",
                build.DestAccelerationStructureData
            ));
        }
    }
    let call = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let total = PLACED.fetch_add(placed, Ordering::Relaxed) + placed;
    if call <= 8 || call.is_power_of_two() {
        let (_, _, used) = heap.totals();
        log(&format!(
            "console structures: rehydration call #{call} placed {placed} of {} structures ({total} placed and {} left out so far, {} MiB used)",
            builds.len(),
            LEFT.load(Ordering::Relaxed),
            used >> 20
        ));
    }
}

/// Which of the structures a title builds while it runs are written.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Built {
    /// None: their instances stay out of the scenes.
    None,
    /// Those whose geometry is final at the call.
    Settled,
    /// Those, and the others read at the call and once more when the GPU is
    /// past the frame: for a host whose GPU works in the title's own memory.
    Late,
    /// Every one the CPU can read at the call, right or not: for comparing pictures.
    All,
}

/// What `TUXBOX_CONSOLE_BUILT` asks for.
fn built_from(asked: Option<&str>) -> Built {
    match asked.map(str::trim) {
        Some("0") => Built::None,
        Some("late") => Built::Late,
        Some("all") => Built::All,
        _ => Built::Settled,
    }
}

fn built_mode() -> Built {
    static MODE: std::sync::LazyLock<Built> = std::sync::LazyLock::new(|| {
        let mode = built_from(std::env::var("TUXBOX_CONSOLE_BUILT").ok().as_deref());
        if mode != Built::Settled {
            log(&format!("TUXBOX_CONSOLE_BUILT: of the structures the title builds, written are {mode:?}"));
        }
        mode
    });
    *MODE
}

/// Why a build in float positions is left out.
const UNSETTLED: &str = "float positions, which the GPU may write after the call";

/// Whether title memory holds a geometry's final positions when its build is
/// called. Packed positions are streamed in with the mesh and stay as they
/// are. Float positions are what a skinned or simulated mesh is written in,
/// by the GPU, after the title has recorded the build: read at the call they
/// are an earlier frame's, or not positions at all.
fn settled(format: DXGI_FORMAT) -> bool {
    format == DXGI_FORMAT_R32G32_FLOAT
}

/// The geometry descriptions of one bottom-level build, copied: what is
/// needed to read its triangles after the call as well.
///
/// # Safety
/// `build` is the title's description, live for the call.
unsafe fn descriptions(build: &Build) -> Result<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>, &'static str> {
    let inputs = &build.Inputs;
    // SAFETY: the title supplies the descriptions for the duration of the call.
    if !unsafe { ray_build::valid(inputs) } {
        return Err("inputs that are not valid");
    }
    let mut out = Vec::new();
    for index in 0..inputs.NumDescs as usize {
        // SAFETY: `ray_build::valid` checked the layout and every pointer.
        let description =
            unsafe { title_geometry::description(inputs, index) }.ok_or("a missing geometry description")?;
        if description.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            return Err("a geometry that is not triangles");
        }
        out.push(description);
    }
    Ok(out)
}

/// The vertex format of a triangle geometry.
fn format(description: &D3D12_RAYTRACING_GEOMETRY_DESC) -> DXGI_FORMAT {
    // SAFETY: `descriptions` keeps triangle geometries only: the discriminant selects Triangles.
    unsafe { description.Anonymous.Triangles.VertexFormat }
}

/// The structure over the triangles the descriptions name, as title memory
/// holds them now.
fn structure_from(
    memory: &super::Buffers,
    descriptions: &[D3D12_RAYTRACING_GEOMETRY_DESC],
) -> Result<Vec<u8>, &'static str> {
    let mut geometry = Vec::new();
    for description in descriptions {
        // SAFETY: as in `format`.
        geometry.push(title_geometry::triangles_of(memory, unsafe { &description.Anonymous.Triangles })?);
    }
    let parts: Vec<(&title_geometry::Geometry, u32)> = geometry
        .iter()
        .zip(descriptions)
        .map(|(geometry, description)| (geometry, description.Flags.0.cast_unsigned()))
        .collect();
    console_structure::build(&parts)
}

/// The bytes of title memory the console's own structure is sure to cover
/// for a structure this writer made: its header, and half a leaf for each
/// triangle, since a console leaf holds two at most. The console's builder
/// writes more than that, never less.
fn least_extent(bytes: &[u8]) -> u64 {
    let leaves = bytes.get(12..16).map_or(0, |word| u32::from_le_bytes(core::array::from_fn(|byte| word[byte])));
    64 + 32 * u64::from(leaves)
}

/// A digest of a structure's bytes, never 0.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3))
        | 1
}

/// The builds whose second reading is due: each is read again and, when the
/// GPU has changed its positions since the call, written anew. A reading
/// whose build is no longer the last one at its address, or was built over,
/// places nothing: the buffer checks that as it places (`structure_if_current`).
fn look_again(memory: &super::Buffers, heap: &ConsoleHeap, device: &ID3D12Device) {
    static READ: AtomicU64 = AtomicU64::new(0);
    static CHANGED: AtomicU64 = AtomicU64::new(0);
    static UNREADABLE: AtomicU64 = AtomicU64::new(0);
    for (destination, look) in heap.due() {
        match structure_from(memory, &look.geometry) {
            Ok(bytes) if digest(&bytes) == look.digest => {}
            Ok(bytes) => {
                let placed =
                    heap.structure_if_current(device, destination, look.generation, &bytes, least_extent(&bytes));
                if placed == Some(true) {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                UNREADABLE.fetch_add(1, Ordering::Relaxed);
            }
        }
        let read = READ.fetch_add(1, Ordering::Relaxed) + 1;
        if told(read) {
            log(&format!(
                "console structures: {read} builds in float positions read again once the GPU was past their frame: {} had changed and were written anew, {} could not be read",
                CHANGED.load(Ordering::Relaxed),
                UNREADABLE.load(Ordering::Relaxed)
            ));
        }
    }
}

/// The bottom-level builds of a build call: each structure the title asks
/// the builder for is written from the geometry the build names, when that
/// geometry is final at the call (`settled`). An update is written anew. A
/// structure that is not written leaves nothing under its address: whatever
/// was placed there is no longer what the title has.
///
/// # Safety
/// `owner` is the list's controlling guest device, and `entries` holds the
/// title's descriptions for the call.
pub(super) unsafe fn built(owner: Option<&IUnknown>, entries: &[Entry]) {
    let Some(owner) = owner.filter(|_| console_heap::enabled()) else { return };
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    static UNSETTLED_LEFT: AtomicU64 = AtomicU64::new(0);
    static LEFT: AtomicU64 = AtomicU64::new(0);
    // SAFETY: as this function's.
    let (heap, device) = unsafe { blas::console(owner) };
    let mode = built_mode();
    if mode == Built::Late {
        look_again(super::gpu_memory(owner), heap, device);
    }
    for entry in entries {
        let build = &entry.build;
        if build.Inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL {
            continue;
        }
        let destination = build.DestAccelerationStructureData;
        let generation = heap.begun(destination);
        if mode == Built::None {
            heap.forget(destination);
            continue;
        }
        // SAFETY: as this function's.
        let described = unsafe { descriptions(build) };
        let floats = described.as_ref().is_ok_and(|descriptions| !descriptions.iter().all(|one| settled(format(one))));
        let bytes = match described.as_deref() {
            Ok(_) if floats && mode == Built::Settled => Err(UNSETTLED),
            Ok(descriptions) => structure_from(super::gpu_memory(owner), descriptions),
            Err(why) => Err(*why),
        };
        if floats
            && mode == Built::Late
            && let Ok(geometry) = described
        {
            let digest = bytes.as_deref().map_or(0, digest);
            heap.read_again(destination, Reread { generation, due: console_heap::presents() + 1, digest, geometry });
        }
        let why = match bytes {
            Ok(bytes) if heap.structure(device, &[destination], &bytes, least_extent(&bytes)) => {
                let written = WRITTEN.fetch_add(1, Ordering::Relaxed) + 1;
                if told(written) {
                    let (_, _, used) = heap.totals();
                    log(&format!(
                        "console structures: {written} structures written from the geometry of their builds; left out: {} in float positions, {} for another reason; {} given up under later structures ({} MiB used)",
                        UNSETTLED_LEFT.load(Ordering::Relaxed),
                        LEFT.load(Ordering::Relaxed),
                        heap.overlapped(),
                        used >> 20
                    ));
                }
                continue;
            }
            Ok(_) => "the buffer has no room",
            Err(why) => why,
        };
        heap.forget(destination);
        if why == UNSETTLED {
            UNSETTLED_LEFT.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let left = LEFT.fetch_add(1, Ordering::Relaxed) + 1;
        if told(left) {
            log(&format!(
                "console structures: the structure built at {destination:#x} is not written: {why} (#{left})"
            ));
        }
    }
}

/// What a scene's instance record takes from a placed structure: its place
/// and, from its header, its root, the word of its leaf frame and its bounds.
fn structure(placed: &Placed) -> Structure {
    let word = |index: usize| u32::from_le_bytes(core::array::from_fn(|byte| placed.header[4 * index + byte]));
    let bound = |index: usize| f32::from_bits(word(header::BOUNDS + index));
    Structure {
        offset: placed.offset,
        root: word(header::ROOT),
        compression: word(header::COMPRESSION),
        bounds: Bounds { min: core::array::from_fn(bound), max: core::array::from_fn(|axis| bound(3 + axis)) },
    }
}

/// The top-level builds of a build call, before anything else is decided
/// about them.
///
/// # Safety
/// `owner` is the list's controlling guest device, and `entries` holds the
/// title's descriptions for the call.
pub(super) unsafe fn scenes(owner: Option<&IUnknown>, entries: &[Entry]) {
    let Some(owner) = owner.filter(|_| console_heap::enabled()) else { return };
    static SCENES: AtomicU64 = AtomicU64::new(0);
    static LARGE_SCENES: AtomicU64 = AtomicU64::new(0);
    // SAFETY: as this function's.
    let (heap, device) = unsafe { blas::console(owner) };
    for entry in entries {
        let build = &entry.build;
        if build.Inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
            continue;
        }
        let number = SCENES.fetch_add(1, Ordering::Relaxed) + 1;
        let (destination, count) = (build.DestAccelerationStructureData, build.Inputs.NumDescs as usize);
        // The scenes of a few instances outnumber the others: the large ones
        // are counted apart, so that the log follows them through a run.
        let large = if count >= LARGE { LARGE_SCENES.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
        let told = |number: u64| told(number) || (large != 0 && told(large));
        let indirect = build.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
        // SAFETY: a top-level build's inputs hold the address of its instances.
        let address = unsafe { build.Inputs.Anonymous.InstanceDescs };
        let (place, records) = if count == 0 {
            ("no instances", Some(Vec::new()))
        } else {
            // SAFETY: as this function's.
            unsafe { instance_records(owner, address, count, indirect) }
        };
        let Some(records) = records else {
            if told(number) {
                log(&format!(
                    "console scene #{number} at {destination:#x}: its {count} instance records are in {place}; the scene is not placed"
                ));
            }
            continue;
        };
        let (records, _) = records.as_chunks::<INSTANCE>();
        let instances: Vec<Instance> = records.iter().map(Instance::read).collect();
        // The places the scene's records name: it holds them while it is seen.
        let mut named = Vec::new();
        let scene = write_scene(&instances, |address| {
            let placed = heap.placed(address)?;
            named.push(placed.offset);
            Some(structure(&placed))
        });
        let bytes: Vec<u8> = scene.words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let at = heap.scene(device, destination, &bytes, &named);
        if told(number) {
            log(&format!(
                "console scene #{number} at {destination:#x}: {count} instances in {place}; {} in the scene, {} inactive, {} without a placed structure, {} that cannot be written; {}",
                scene.active,
                scene.inactive,
                scene.missing,
                scene.refused,
                match at {
                    Some(at) => format!("{} bytes at offset {at:#x}", bytes.len()),
                    None => format!(
                        "{} bytes found no room in the buffer, or a structure was given up meanwhile",
                        bytes.len()
                    ),
                }
            ));
        }
    }
}

#[cfg(test)]
#[path = "../../tests/commands/console.rs"]
mod tests;
