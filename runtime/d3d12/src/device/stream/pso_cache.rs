//! In-process deduplication cache and single-flight coalescing for slot 86
//! pipeline state streams.
//!
//! Titles can resubmit tens of thousands of identical graphics and mesh streams
//! across worker threads. Canonicalizing alignment padding and nested pointers
//! into a shared [`StreamPsoKey`] lets hits reuse the native PSO and concurrent
//! misses wait on a single driver compile.

use super::{AMPLIFICATION_X, MESH_X, layout};
use core::{ffi::c_void, mem::offset_of, slice};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Once, RwLock};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC};
use windows::core::Interface;

const DEFAULT_CACHE_LIMIT: usize = 65_536;

pub(super) type SharedStreamKey = Arc<StreamPsoKey>;

#[derive(Eq, Hash, PartialEq)]
pub(super) struct StreamPsoKey {
    host_ptr: usize,
    ordered_buffer_store: bool,
    root_ptr: usize,
    root_fnv: u64,
    root_len: usize,
    stream: Box<[u8]>,
    stages: Box<[(u8, usize, [u8; 16], u64)]>,
    input_layout: Box<[u8]>,
}

struct CachedNativePso {
    native: ID3D12PipelineState,
    last_used: AtomicU64,
}

// SAFETY: a pipeline state is a free-threaded D3D12 object, and the rest is atomic.
unsafe impl Send for CachedNativePso {}
// SAFETY: a pipeline state is a free-threaded D3D12 object, and the rest is atomic.
unsafe impl Sync for CachedNativePso {}

static STREAM_LRU_CLOCK: AtomicU64 = AtomicU64::new(1);

// Counts boxed key payloads only. Native driver allocations are opaque.
static STREAM_KEY_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Stream PSO cache lookups by title calls: `[hits, misses, misses that waited
/// for a concurrent compile, waits that still required a retry]`.
pub(super) static STREAM_PSO_LOOKUPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

static STREAM_CACHE_LIMIT: LazyLock<usize> =
    LazyLock::new(|| parse_cache_limit(std::env::var("TUXBOX_STREAM_PSO_CACHE_LIMIT").ok().as_deref()));

fn parse_cache_limit(value: Option<&str>) -> usize {
    value.and_then(|text| text.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_CACHE_LIMIT).min(DEFAULT_CACHE_LIMIT)
}

pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn stream_pso_cache() -> &'static RwLock<HashMap<SharedStreamKey, CachedNativePso>> {
    static CACHE: LazyLock<RwLock<HashMap<SharedStreamKey, CachedNativePso>>> = LazyLock::new(Default::default);
    &CACHE
}

fn stream_key_bytes(key: &StreamPsoKey) -> usize {
    key.stream.len() + key.input_layout.len() + std::mem::size_of_val(&*key.stages)
}

pub(super) fn cached_pipeline_stats() -> (usize, usize) {
    let cache = stream_pso_cache().read().unwrap_or_else(|e| e.into_inner());
    (cache.len(), STREAM_KEY_BYTES.load(Ordering::Relaxed))
}

pub(super) fn lookup_stream_pso(key: &StreamPsoKey) -> Option<ID3D12PipelineState> {
    if *STREAM_CACHE_LIMIT == 0 {
        return None;
    }
    let hit = stream_pso_cache().read().unwrap_or_else(|e| e.into_inner()).get(key).map(|entry| {
        entry.last_used.store(STREAM_LRU_CLOCK.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        entry.native.clone()
    });
    if hit.is_some() {
        static FIRST: Once = Once::new();
        crate::diagnostics::log_once(&FIRST, || {
            "deduplicated identical graphics/mesh stream PSO via in-process cache".to_string()
        });
    }
    hit
}

pub(super) fn store_stream_pso(key: SharedStreamKey, native: &ID3D12PipelineState) {
    let limit = *STREAM_CACHE_LIMIT;
    if limit == 0 {
        return;
    }
    let stamp = STREAM_LRU_CLOCK.fetch_add(1, Ordering::Relaxed);
    let evicted = {
        let mut map = stream_pso_cache().write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            existing.last_used.store(stamp, Ordering::Relaxed);
            return;
        }
        let mut evicted = Vec::new();
        if map.len() >= limit {
            let target = (limit * 3) / 4;
            let remove_count = (map.len() - target).max(1);
            let mut order: Vec<(u64, SharedStreamKey)> =
                map.iter().map(|(k, v)| (v.last_used.load(Ordering::Relaxed), k.clone())).collect();
            if remove_count < order.len() {
                order.select_nth_unstable_by_key(remove_count, |(tick, _)| *tick);
                order.truncate(remove_count);
            }
            for (_, victim) in order {
                if let Some(entry) = map.remove(&victim) {
                    STREAM_KEY_BYTES.fetch_sub(stream_key_bytes(&victim), Ordering::Relaxed);
                    evicted.push(entry);
                }
            }
        }
        let bytes = stream_key_bytes(&key);
        map.insert(key, CachedNativePso { native: native.clone(), last_used: AtomicU64::new(stamp) });
        STREAM_KEY_BYTES.fetch_add(bytes, Ordering::Relaxed);
        evicted
    };
    drop(evicted);
}

pub(crate) fn purge_device(device_raw: usize) {
    let removed = {
        let mut map = stream_pso_cache().write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<SharedStreamKey> = map.keys().filter(|k| k.host_ptr == device_raw).cloned().collect();
        let mut removed = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(entry) = map.remove(&key) {
                STREAM_KEY_BYTES.fetch_sub(stream_key_bytes(&key), Ordering::Relaxed);
                removed.push(entry);
            }
        }
        removed
    };
    if !removed.is_empty() {
        let (retained, key_bytes) = cached_pipeline_stats();
        let [hits, misses, waits, retries] = &STREAM_PSO_LOOKUPS;
        crate::diagnostics::log(&format!(
            "purged {} cached stream PSOs on device release (retained={retained} key_payload_bytes={key_bytes} hits={} misses={} waits={} wait_retries={})",
            removed.len(),
            hits.load(Ordering::Relaxed),
            misses.load(Ordering::Relaxed),
            waits.load(Ordering::Relaxed),
            retries.load(Ordering::Relaxed),
        ));
    }
    drop(removed);
}

/// A stream key being compiled by one title call. Concurrent calls with the
/// same key wait for it instead of handing the driver the same pipeline again.
#[derive(Default)]
struct Flight {
    // None while compiling, then the leader's pipeline (None if it failed).
    done: Mutex<Option<Option<CachedNativePso>>>,
    ready: Condvar,
}

fn stream_flights() -> &'static Mutex<HashMap<SharedStreamKey, Arc<Flight>>> {
    static FLIGHTS: LazyLock<Mutex<HashMap<SharedStreamKey, Arc<Flight>>>> = LazyLock::new(Default::default);
    &FLIGHTS
}

pub(super) enum FlightRole {
    Leader(FlightLead),
    /// The pipeline another call compiled or cached; None when that call failed.
    Follower(Option<ID3D12PipelineState>),
}

pub(super) struct FlightLead {
    key: SharedStreamKey,
    flight: Arc<Flight>,
    result: Option<ID3D12PipelineState>,
}

impl FlightLead {
    pub(super) fn finish(mut self, result: Option<&ID3D12PipelineState>) {
        self.result = result.cloned();
    }
}

impl Drop for FlightLead {
    // Runs on every exit, including a panic inside the driver call.
    fn drop(&mut self) {
        let mut flights = stream_flights().lock().unwrap_or_else(|e| e.into_inner());
        if flights.get(&self.key).is_some_and(|f| Arc::ptr_eq(f, &self.flight)) {
            flights.remove(&self.key);
        }
        drop(flights);
        *self.flight.done.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(self.result.take().map(|native| CachedNativePso { native, last_used: AtomicU64::new(0) }));
        self.flight.ready.notify_all();
    }
}

pub(super) fn join_stream_flight(key: &SharedStreamKey) -> FlightRole {
    let mut flights = stream_flights().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(flight) = flights.get(key).cloned() {
        drop(flights);
        let mut done = flight.done.lock().unwrap_or_else(|e| e.into_inner());
        while done.is_none() {
            done = flight.ready.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        STREAM_PSO_LOOKUPS[2].fetch_add(1, Ordering::Relaxed);
        let native = done.as_ref().and_then(|r| r.as_ref()).map(|p| p.native.clone());
        if native.is_none() {
            STREAM_PSO_LOOKUPS[3].fetch_add(1, Ordering::Relaxed);
        }
        return FlightRole::Follower(native);
    }
    let flight = Arc::new(Flight::default());
    // The registry and its removal guard share one copy of the variable-sized key.
    let flight_key = key.clone();
    flights.insert(flight_key.clone(), flight.clone());
    drop(flights);
    let lead = FlightLead { key: flight_key, flight, result: None };
    // A flight that ended between the caller's lookup and this join has
    // already stored its pipeline.
    match lookup_stream_pso(key) {
        Some(hit) => {
            lead.finish(Some(&hit));
            FlightRole::Follower(Some(hit))
        }
        None => FlightRole::Leader(lead),
    }
}

/// Zero the bytes of a translated desktop stream copy that no field owns.
/// Titles assemble streams in uninitialized memory, so subobject alignment
/// gaps, the byte after `StencilWriteMask` and the three after each
/// `RenderTargetWriteMask` hold garbage that would otherwise split cache keys.
/// Stops at the first tag it cannot size and leaves the rest unchanged.
pub(super) fn zero_stream_padding(stream: &mut [u8]) {
    type Blend = D3D12_RENDER_TARGET_BLEND_DESC;
    const NONE: core::ops::Range<usize> = 0..0;
    let mut at = 0;
    while let Some(tag) = stream.get(at..at + 4).map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]])) {
        // Translated AS/MS records carry desktop tags 24/25.
        let tag = if tag == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 { MESH_X } else { tag };
        let Some((payload, bytes)) = layout(tag) else { return };
        if bytes > stream.len() - at {
            return;
        }
        // (payload size, unowned ranges inside the payload)
        let (size, gaps): (usize, [core::ops::Range<usize>; 2]) = match tag {
            0 => (size_of::<*mut c_void>(), [NONE, NONE]),
            1..=6 | AMPLIFICATION_X | MESH_X => (size_of::<D3D12_SHADER_BYTECODE>(), [NONE, NONE]),
            7 => (
                size_of::<D3D12_STREAM_OUTPUT_DESC>(),
                [
                    offset_of!(D3D12_STREAM_OUTPUT_DESC, NumEntries) + 4
                        ..offset_of!(D3D12_STREAM_OUTPUT_DESC, pBufferStrides),
                    NONE,
                ],
            ),
            8 => (size_of::<D3D12_BLEND_DESC>(), [NONE, NONE]),
            9 | 13 | 14 | 16 | 18 | 20 => (size_of::<u32>(), [NONE, NONE]),
            10 => (size_of::<D3D12_RASTERIZER_DESC>(), [NONE, NONE]),
            11 => (
                size_of::<D3D12_DEPTH_STENCIL_DESC>(),
                [
                    offset_of!(D3D12_DEPTH_STENCIL_DESC, StencilWriteMask) + 1
                        ..offset_of!(D3D12_DEPTH_STENCIL_DESC, FrontFace),
                    NONE,
                ],
            ),
            12 => (
                size_of::<D3D12_INPUT_LAYOUT_DESC>(),
                [offset_of!(D3D12_INPUT_LAYOUT_DESC, NumElements) + 4..size_of::<D3D12_INPUT_LAYOUT_DESC>(), NONE],
            ),
            15 => (size_of::<D3D12_RT_FORMAT_ARRAY>(), [NONE, NONE]),
            17 => (size_of::<DXGI_SAMPLE_DESC>(), [NONE, NONE]),
            19 => (size_of::<D3D12_CACHED_PIPELINE_STATE>(), [NONE, NONE]),
            21 => (
                size_of::<D3D12_DEPTH_STENCIL_DESC1>(),
                [
                    offset_of!(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1
                        ..offset_of!(D3D12_DEPTH_STENCIL_DESC1, FrontFace),
                    NONE,
                ],
            ),
            22 => (
                size_of::<D3D12_VIEW_INSTANCING_DESC>(),
                [
                    offset_of!(D3D12_VIEW_INSTANCING_DESC, ViewInstanceCount) + 4
                        ..offset_of!(D3D12_VIEW_INSTANCING_DESC, pViewInstanceLocations),
                    offset_of!(D3D12_VIEW_INSTANCING_DESC, Flags) + 4..size_of::<D3D12_VIEW_INSTANCING_DESC>(),
                ],
            ),
            _ => return,
        };
        let base = at + payload;
        stream[at + size_of::<i32>()..base].fill(0);
        stream[base + size..at + bytes].fill(0);
        for gap in gaps {
            stream[base + gap.start..base + gap.end].fill(0);
        }
        if tag == 8 {
            for target in 0..8 {
                let rt = base + offset_of!(D3D12_BLEND_DESC, RenderTarget) + target * size_of::<Blend>();
                stream[rt + offset_of!(Blend, RenderTargetWriteMask) + 1..rt + size_of::<Blend>()].fill(0);
            }
        }
        at += bytes;
    }
}

/// # Safety
///
/// `output` must hold `size` readable bytes of a pipeline state stream; every record and field pointer must
/// point into it at the subobject it names; and the bytecode, input elements and semantic names it points at
/// must be readable.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn build_stream_pso_key(
    host: &ID3D12Device2,
    output: *const u8,
    size: usize,
    root_record: Option<*mut *mut c_void>,
    root_digest: Option<(u64, usize)>,
    input_layout_offset: Option<usize>,
    fields: &[Option<*mut D3D12_SHADER_BYTECODE>; 8],
    geometry_record: *mut D3D12_SHADER_BYTECODE,
    ordered_buffer_store: bool,
) -> Option<SharedStreamKey> {
    if *STREAM_CACHE_LIMIT == 0 {
        return None;
    }
    // SAFETY: `output` holds `size` readable bytes (`# Safety`).
    let mut stream = unsafe { slice::from_raw_parts(output, size) }.to_vec();
    zero_stream_padding(&mut stream);
    let root_ptr = match root_record {
        // SAFETY: the root record points at a pointer-sized field inside the stream (`# Safety`).
        Some(field) => unsafe { field.read() as usize },
        None => 0,
    };
    let (root_fnv, root_len) = root_digest.unwrap_or((0, 0));

    let stage_count = fields.iter().flatten().count() + usize::from(!geometry_record.is_null() && fields[4].is_none());
    let mut stage_sigs = Vec::with_capacity(stage_count);
    let mut hash_field = |idx: u8, field_ptr: *mut D3D12_SHADER_BYTECODE| -> Option<()> {
        // SAFETY: every field pointer points into the same stream as `output` (`# Safety`).
        let off = unsafe { field_ptr.cast::<u8>().offset_from(output) }.cast_unsigned();
        if off + size_of::<D3D12_SHADER_BYTECODE>() > stream.len() {
            return None;
        }
        // SAFETY: the field lies inside the stream (checked above) and is a shader description (`# Safety`).
        let bc = unsafe { *field_ptr };
        if bc.BytecodeLength == 0 {
            return Some(());
        }
        if bc.pShaderBytecode.is_null() || bc.BytecodeLength > 64 * 1024 * 1024 {
            return None;
        }
        let bytes =
            // SAFETY: the bytecode is non-null with a sane length (checked above) and readable (`# Safety`).
            unsafe { slice::from_raw_parts(bc.pShaderBytecode.cast::<u8>(), bc.BytecodeLength) };
        let (md5, fnv) = if bytes.len() >= 20 && &bytes[..4] == b"DXBC" && bytes[4..20].iter().any(|&b| b != 0) {
            let mut d = [0u8; 16];
            d.copy_from_slice(&bytes[4..20]);
            (d, 0)
        } else {
            ([0u8; 16], fnv1a_64(bytes))
        };
        stage_sigs.push((idx, bytes.len(), md5, fnv));
        // Zero the raw bytecode pointer inside the canonical stream bytes.
        stream[off..off + size_of::<*const c_void>()].fill(0);
        Some(())
    };
    for (i, field) in (0u8..).zip(fields) {
        if let Some(ptr) = field {
            hash_field(i, *ptr)?;
        }
    }
    if !geometry_record.is_null() && fields[4].is_none() {
        hash_field(4, geometry_record)?;
    }

    let mut input_layout = Vec::new();
    if let Some(off) = input_layout_offset {
        if off + size_of::<D3D12_INPUT_LAYOUT_DESC>() > stream.len() {
            return None;
        }
        // SAFETY: the input layout field lies inside the stream (checked above), aligned in it (`# Safety`).
        let il = unsafe { &*output.add(off).cast::<D3D12_INPUT_LAYOUT_DESC>() };
        stream[off..off + size_of::<*const D3D12_INPUT_ELEMENT_DESC>()].fill(0);
        if il.NumElements > 0 {
            if il.pInputElementDescs.is_null() || il.NumElements > 64 {
                return None;
            }
            let elems =
                // SAFETY: the element array is non-null (checked above) and holds `NumElements` entries (`#
                // Safety`).
                unsafe { slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize) };
            for elem in elems {
                if elem.SemanticName.is_null() {
                    return None;
                }
                // SAFETY: each semantic name is non-null (checked above) and NUL-terminated (`# Safety`).
                let name = unsafe { std::ffi::CStr::from_ptr(elem.SemanticName.0.cast()) };
                input_layout.extend_from_slice(name.to_bytes_with_nul());
                input_layout.extend_from_slice(&elem.SemanticIndex.to_le_bytes());
                input_layout.extend_from_slice(&elem.Format.0.to_le_bytes());
                input_layout.extend_from_slice(&elem.InputSlot.to_le_bytes());
                input_layout.extend_from_slice(&elem.AlignedByteOffset.to_le_bytes());
                input_layout.extend_from_slice(&elem.InputSlotClass.0.to_le_bytes());
                input_layout.extend_from_slice(&elem.InstanceDataStepRate.to_le_bytes());
            }
        }
    }

    Some(SharedStreamKey::new(StreamPsoKey {
        host_ptr: host.as_raw() as usize,
        ordered_buffer_store,
        root_ptr,
        root_fnv,
        root_len,
        stream: stream.into_boxed_slice(),
        stages: stage_sigs.into_boxed_slice(),
        input_layout: input_layout.into_boxed_slice(),
    }))
}

#[cfg(test)]
#[path = "../../tests/device/stream_cache.rs"]
mod tests;
