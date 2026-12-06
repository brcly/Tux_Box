//! The hardware decode stages of a request, in the documented order: zlib
//! (RFC 1950), then BCPack. Swizzle is not implemented.
use miniz_oxide::inflate::{TINFLStatus, decompress_to_vec_zlib_with_limit};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use tuxbox_xcrdapi_codec::record::{self, Format};

/// `ZlibDecompress`, bit 0 of the request options.
pub(crate) const ZLIB: u64 = 1;
/// `BcpackMode`, bits 1-4: the BC format number, 0 for none.
pub(crate) const BCPACK: u64 = 0xf << 1;

const ZLIB_CACHE_MAX_ENTRIES: usize = 16;
const ZLIB_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

struct CachedZlib {
    file_id: u64,
    base_offset: u64,
    source_size: usize,
    chunk_step: u64,
    inflated: Arc<Vec<u8>>,
}

static ZLIB_CACHE: OnceLock<Mutex<VecDeque<CachedZlib>>> = OnceLock::new();

fn zlib_cache() -> &'static Mutex<VecDeque<CachedZlib>> {
    ZLIB_CACHE.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Drops any cached inflated chunks belonging to `file_id`.
pub(crate) fn purge_zlib_cache(file_id: u64) {
    if let Some(cache) = ZLIB_CACHE.get() {
        crate::lock(cache).retain(|e| e.file_id != file_id);
    }
}

fn zlib_cache_put(file_id: u64, base_offset: u64, source_size: usize, chunk_step: u64, inflated: Arc<Vec<u8>>) {
    if inflated.is_empty() || inflated.len() > ZLIB_CACHE_MAX_BYTES {
        return;
    }
    let mut cache = crate::lock(zlib_cache());
    if let Some(pos) = cache.iter().position(|e| e.file_id == file_id && e.base_offset == base_offset) {
        cache.remove(pos);
    }
    cache.push_back(CachedZlib { file_id, base_offset, source_size, chunk_step: chunk_step.max(1), inflated });
    let mut total: usize = cache.iter().map(|e| e.inflated.len()).sum();
    while cache.len() > ZLIB_CACHE_MAX_ENTRIES || (total > ZLIB_CACHE_MAX_BYTES && cache.len() > 1) {
        if let Some(evicted) = cache.pop_front() {
            total = total.saturating_sub(evicted.inflated.len());
        } else {
            break;
        }
    }
}

/// Matches an explicit multi-slice zlib continuation before issuing a disk read:
/// slice 0 inflated a chunk at `base_offset` with `source_size` and `chunk_step`,
/// and subsequent slices arrive with the same `source_size` at `base_offset + k * chunk_step`.
pub(crate) fn zlib_continuation(
    file_id: u64,
    file_offset: u64,
    source_size: usize,
    capacity: usize,
) -> Option<Vec<u8>> {
    let cache = crate::lock(zlib_cache());
    for entry in cache.iter().rev() {
        if entry.file_id != file_id || entry.source_size != source_size || file_offset <= entry.base_offset {
            continue;
        }
        let delta = file_offset - entry.base_offset;
        if !delta.is_multiple_of(entry.chunk_step) || delta >= entry.inflated.len() as u64 {
            continue;
        }
        let skip = usize::try_from(delta).expect("below `inflated.len()` (checked above)");
        let avail = (entry.inflated.len() - skip).min(capacity);
        let mut out = vec![0u8; capacity];
        out[..avail].copy_from_slice(&entry.inflated[skip..skip + avail]);
        return Some(out);
    }
    None
}

/// Fallback lookup in `ZLIB_CACHE` when a direct zlib inflate failed (covers
/// non-uniform mip skips inside an already-inflated multi-mip chunk).
fn zlib_cache_covering(file_id: u64, file_offset: u64, source_size: usize, capacity: usize) -> Option<Vec<u8>> {
    let cache = crate::lock(zlib_cache());
    let mut partial: Option<(&CachedZlib, usize, bool)> = None;
    for entry in cache.iter().rev() {
        if entry.file_id != file_id || file_offset < entry.base_offset {
            continue;
        }
        let delta = file_offset - entry.base_offset;
        if delta >= entry.inflated.len() as u64 {
            continue;
        }
        let skip = usize::try_from(delta).expect("below `inflated.len()` (checked above)");
        let full_cover = entry.inflated.len() - skip >= capacity;
        if full_cover && entry.source_size == source_size {
            let mut out = vec![0u8; capacity];
            out.copy_from_slice(&entry.inflated[skip..skip + capacity]);
            return Some(out);
        }
        if partial.as_ref().is_none_or(|(_, _, was_full)| !*was_full && full_cover) {
            partial = Some((entry, skip, full_cover));
        }
    }
    if let Some((entry, skip, _)) = partial {
        let avail = (entry.inflated.len() - skip).min(capacity);
        let mut out = vec![0u8; capacity];
        out[..avail].copy_from_slice(&entry.inflated[skip..skip + avail]);
        return Some(out);
    }
    None
}

/// Backing file coordinates and reader callback for multi-slice / partial zlib recovery.
pub(crate) struct FileSource<'a> {
    pub file_id: u64,
    pub offset: u64,
    pub read_at: &'a mut dyn FnMut(u64, &mut [u8]) -> Option<usize>,
}

/// True when this provider decodes the BCPack mode in `options`: none, BC1,
/// BC3, BC4, BC5, BC6H or BC7. BC2 is refused.
pub(crate) fn supported(options: u64) -> bool {
    let mode = bcpack_mode(options);
    mode == 0 || Format::from_mode(mode).is_some()
}

fn bcpack_mode(options: u64) -> u64 {
    (options & BCPACK) >> 1
}

/// Recovers per-mip partial reads inside a multi-mip zlib chunk: the title
/// encodes `file_offset = chunk_start (0x100-aligned) + uncompressed_skip`,
/// where `source_size` may only cover part of the compressed chunk. Scans
/// backward up to 4 MiB in 0x100 steps for a valid zlib header whose stream
/// inflates past `skip`, then returns `[skip..skip + capacity]` (zero-padded
/// if the chunk ends early).
fn inflate_partial_file_chunk(file: FileSource<'_>, source_size: usize, capacity: usize) -> Option<Vec<u8>> {
    const STEP: usize = 0x100;
    const MAX_BACK: u64 = 4 * 1024 * 1024;
    const EXTRA_READ: usize = 4 * 1024 * 1024;

    let aligned_end = file.offset & !(STEP as u64 - 1);
    let back_limit = aligned_end.min(MAX_BACK);
    let scan_start = aligned_end - back_limit;
    let max_read = (back_limit as usize).saturating_add(source_size).saturating_add(EXTRA_READ).min(16 * 1024 * 1024);
    let mut buf = vec![0u8; max_read];
    let got = (file.read_at)(scan_start, &mut buf).unwrap_or(0);
    if got < 2 {
        return zlib_cache_covering(file.file_id, file.offset, source_size, capacity);
    }
    let data = &buf[..got];
    let rel_offset = usize::try_from(file.offset - scan_start).expect("64-bit usize");

    let try_cand = |cand: usize| -> Option<(Vec<u8>, usize)> {
        if cand + 2 > data.len() {
            return None;
        }
        let cmf = data[cand];
        let flg = data[cand + 1];
        if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 || ((u16::from(cmf) << 8 | u16::from(flg)) % 31) != 0 {
            return None;
        }
        let skip = rel_offset.saturating_sub(cand);
        let need = skip.saturating_add(capacity);
        let limit = need.saturating_add(4 * 1024 * 1024).min(ZLIB_CACHE_MAX_BYTES);
        let inflated = decompress_to_vec_zlib_with_limit(&data[cand..], limit).ok()?;
        if inflated.len() <= skip {
            return None;
        }
        Some((inflated, skip))
    };

    let slice_and_cache = |cand: usize, inflated: Vec<u8>, skip: usize| -> Vec<u8> {
        let avail = (inflated.len() - skip).min(capacity);
        let mut out = vec![0u8; capacity];
        out[..avail].copy_from_slice(&inflated[skip..skip + avail]);
        zlib_cache_put(file.file_id, scan_start + cand as u64, source_size, capacity as u64, Arc::new(inflated));
        out
    };

    // First try the exact offset (handles truncated `source_size` or over-capacity
    // multi-mip chunks whose zlib header starts right at `file.offset`).
    let aligned_rel = usize::try_from(aligned_end - scan_start).expect("64-bit usize");
    if let Some((inflated, skip)) = try_cand(rel_offset) {
        return Some(slice_and_cache(rel_offset, inflated, skip));
    }
    // Next consult the continuation cache before scanning backward (prevents
    // an unrelated adjacent zlib stream between chunk start and `file.offset`
    // from hijacking a continuation slice).
    if let Some(out) = zlib_cache_covering(file.file_id, file.offset, source_size, capacity) {
        return Some(out);
    }
    // Finally scan backward at 0x100 steps (nearest first) for mid-chunk mip skips,
    // preferring a stream that covers the full `[skip..skip + capacity]` range
    // over a shorter unrelated stream.
    let mut cand = if aligned_rel == rel_offset {
        if aligned_rel < STEP {
            return None;
        }
        aligned_rel - STEP
    } else {
        aligned_rel
    };
    let mut partial_fallback: Option<(usize, Vec<u8>, usize)> = None;
    loop {
        if let Some((inflated, skip)) = try_cand(cand) {
            if inflated.len() - skip >= capacity {
                return Some(slice_and_cache(cand, inflated, skip));
            }
            if partial_fallback.is_none() {
                partial_fallback = Some((cand, inflated, skip));
            }
        }
        if cand < STEP {
            break;
        }
        cand -= STEP;
    }
    partial_fallback.map(|(cand, inflated, skip)| slice_and_cache(cand, inflated, skip))
}

/// Runs the stages `options` selects over `input`. `capacity` is the
/// destination size; `intermediate` is the zlib output size when BCPack
/// follows zlib. An error names the stage and why it failed.
pub(crate) fn run<'a>(
    input: &'a [u8],
    options: u64,
    capacity: usize,
    intermediate: usize,
    file: Option<FileSource<'_>>,
) -> Result<Cow<'a, [u8]>, String> {
    let mode = bcpack_mode(options);
    let packed = if options & ZLIB != 0 {
        let limit = if mode == 0 {
            if intermediate != 0 { intermediate.min(capacity) } else { capacity }
        } else {
            intermediate
        };
        match decompress_to_vec_zlib_with_limit(input, limit) {
            Ok(out) => Cow::Owned(out),
            Err(e) => {
                if mode == 0
                    && let Some(file) = file
                {
                    if e.status == TINFLStatus::HasMoreOutput
                        && let Ok(full) = decompress_to_vec_zlib_with_limit(input, ZLIB_CACHE_MAX_BYTES)
                        && full.len() >= limit
                    {
                        let out = full[..limit].to_vec();
                        zlib_cache_put(file.file_id, file.offset, input.len(), capacity as u64, Arc::new(full));
                        return Ok(Cow::Owned(out));
                    }
                    if let Some(out) = inflate_partial_file_chunk(file, input.len(), capacity) {
                        return Ok(Cow::Owned(out));
                    }
                }
                return Err(format!("zlib {:?} after {} of at most {limit} bytes", e.status, e.output.len()));
            }
        }
    } else {
        Cow::Borrowed(input)
    };
    if mode == 0 {
        return Ok(packed);
    }
    let format = Format::from_mode(mode).ok_or_else(|| format!("BCPack mode {mode}"))?;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(capacity).map_err(|_| "out of memory".to_owned())?;
    blocks.resize(capacity, 0);
    record::decode_prefix(format, &packed, &mut blocks)
        .map_err(|e| format!("{format:?} {e:?} from {} bytes", packed.len()))?;
    Ok(Cow::Owned(blocks))
}

#[cfg(test)]
#[path = "tests/decode.rs"]
mod tests;
