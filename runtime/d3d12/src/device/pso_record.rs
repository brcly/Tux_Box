//! Write the state of each created pipeline, so a replay can warm the driver's
//! caches without starting the title. On by default, into the guest's temp
//! directory; `TUXBOX_RECORD_PSOS=<dir>` chooses another folder and
//! `TUXBOX_RECORD_PSOS=0` turns it off.
//!
//! A title creates its pipelines again every launch, and the driver compiles
//! them again whenever their translated shaders change. vkd3d-proton and the
//! driver keep the results in their caches, but nothing can fill those caches
//! before the title asks for the pipeline. Recording the stream lets
//! `tools/pipeline-prep` create them offline.
//!
//! Each record holds the subobject stream exactly as it was handed to
//! `CreatePipelineState`, the bytecode of every stage the stream points at, and
//! where in the stream each of those pointers sits. The pointers in the stream
//! are meaningless in a record; a replay writes its own at the offsets named in
//! `recipe.txt`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INPUT_LAYOUT_DESC, D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_SHADER_BYTECODE, D3D12_STREAM_OUTPUT_DESC,
};

/// Pipelines recorded per run, per kind. A title can create thousands, and the
/// ones that cost a launch time are spread over the whole run rather than
/// clustered where it starts, so a budget low enough to matter would drop most
/// of them. Measured on one ProjectScarlett run: 2,335 pipelines created, of
/// which 674 distinct compute programs took more than a second to compile, for
/// 172 minutes of driver time in total.
const LIMIT: usize = 4096;
const STAGES: [&str; 8] = ["VS", "PS", "DS", "HS", "GS", "CS", "AS", "MS"];

/// Bytes of records kept on disk, and written in one run. A record is only
/// useful until the translator changes and never useful after, so the folder is
/// trimmed to the newest rather than growing for the life of a prefix. It is a
/// byte budget because one record of a large compute program can be a hundred
/// times the size of a small one (15 KiB median, 1.6 MiB seen), so a count
/// would evict either far too much or far too little.
///
/// A run reaches the count limit first: 4096 records of each kind come to a few
/// hundred MiB, so this budget bounds what several runs leave behind. One title
/// reached 18,000 records and 724 MiB within two runs, and every one of them is
/// worth keeping until a translator change, which is cheap against a disk.
const KEPT_BYTES: u64 = 1 << 30;
/// Records written in one run, counted in bytes for the same reason.
static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Where records go: the folder named by `TUXBOX_RECORD_PSOS`, the guest's temp
/// directory by default, or nowhere when it is `0`.
fn directory() -> Option<PathBuf> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let directory = match std::env::var_os("TUXBOX_RECORD_PSOS") {
            Some(value) if value == "0" || value == "off" => return None,
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => std::env::temp_dir().join("tuxbox_pipeline_recipes"),
        };
        trim(&directory);
        Some(directory)
    })
    .clone()
}

/// Keep the newest records and the root-signature cache; drop the rest. Runs
/// once per process, before the first record is written.
fn trim(directory: &Path) {
    trim_to(directory, KEPT_BYTES);
}

fn trim_to(directory: &Path, budget: u64) {
    let Ok(entries) = std::fs::read_dir(directory) else { return };
    let mut records: Vec<(std::time::SystemTime, PathBuf, u64)> = entries
        .flatten()
        .filter(|entry| entry.file_name() != "roots")
        .filter_map(|entry| {
            let modified = entry.metadata().ok()?.modified().ok()?;
            entry.file_type().ok()?.is_dir().then(|| (modified, entry.path(), 0))
        })
        .map(|(modified, path, _)| (modified, path.clone(), size(&path)))
        .collect();
    records.sort_by_key(|record| std::cmp::Reverse(record.0));
    let mut kept = 0u64;
    for (_, path, bytes) in records {
        kept += bytes;
        if kept > budget {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

/// Bytes of files directly inside `folder`, which is what a record holds.
fn size(folder: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(folder) else { return 0 };
    entries
        .flatten()
        .filter_map(|entry| {
            // One `stat` per file: this runs for every record, on the thread
            // that creates pipelines.
            let metadata = entry.metadata().ok()?;
            metadata.is_file().then_some(metadata.len())
        })
        .sum()
}

/// Count a written record against the run's byte budget.
fn charge(folder: &Path) {
    WRITTEN.fetch_add(size(folder), Ordering::Relaxed);
}

/// Whether this process may still write records: under the count limit for its
/// kind and under the byte budget for the run.
fn may_record(recorded: usize) -> bool {
    recorded < LIMIT && WRITTEN.load(Ordering::Relaxed) < KEPT_BYTES
}

/// The parts of a graphics stream that hold addresses a replay cannot reuse.
/// Each carries the offset of the field in the stream that has to point
/// somewhere else, because a replay creates the root and the arrays itself.
#[derive(Default)]
pub(super) struct Graphics<'a> {
    pub root: Option<(&'a [u8], usize)>,
    pub layout: Option<(*const D3D12_INPUT_LAYOUT_DESC, usize)>,
    pub stream_output: Option<(*const D3D12_STREAM_OUTPUT_DESC, usize)>,
    /// Each stage as the title wrote it, before this translator replaced it.
    /// Preparation translates these again, so a record outlives a translator
    /// rebuild; a stage with no entry keeps the translated bytes.
    pub guest: [Option<&'a [u8]>; 8],
    /// Whether the pipeline's root is what a stage was translated against.
    pub rooted: [bool; 2],
}

/// Whether a stage still holds console code: its translation failed and the
/// title's bytecode went to the driver as it was. Such a record fills no cache
/// entry a launch looks up, and replaying it crashed vkd3d-proton, which took
/// every record after it down with the replay.
fn holds_console_code(stages: &[(usize, usize, &[u8])]) -> bool {
    stages.iter().any(|(_, _, bytes)| super::shader_cache::console_code(bytes))
}

/// Record one pipeline. `fields` are the stream's shader subobjects, as the
/// caller found them, so their offsets are read from the pointers themselves.
pub(super) fn capture(
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    fields: &[Option<*mut D3D12_SHADER_BYTECODE>; 8],
    graphics: Graphics<'_>,
) {
    let Some(directory) = directory() else { return };
    static RECORDED: AtomicUsize = AtomicUsize::new(0);
    if !may_record(RECORDED.load(Ordering::Relaxed)) {
        return;
    }
    let base = desc.pPipelineStateSubobjectStream as usize;
    let size = desc.SizeInBytes;
    if base == 0 || size == 0 {
        return;
    }
    // SAFETY: the caller keeps the stream alive until CreatePipelineState
    // returns, and capture runs before that call.
    let stream = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    let mut stages = Vec::new();
    for (index, field) in fields.iter().enumerate() {
        let Some(field) = field else { continue };
        let offset = (*field as usize).wrapping_sub(base);
        if offset >= size {
            continue;
        }
        // SAFETY: the caller wrote this subobject into the stream above.
        let code = unsafe { **field };
        if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
            continue;
        }
        // SAFETY: the bytecode outlives CreatePipelineState in the caller.
        let bytes = unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) };
        stages.push((index, offset, bytes));
    }
    if stages.is_empty() || holds_console_code(&stages) {
        return;
    }
    // The addresses in a stream differ every run, so the name leaves them out:
    // two runs that record the same pipeline then share one record instead of
    // filling the folder with a copy each.
    let mut addresses: Vec<usize> = stages.iter().map(|(_, offset, _)| *offset).collect();
    for at in
        [graphics.root.map(|(_, at)| at), graphics.layout.map(|(_, at)| at), graphics.stream_output.map(|(_, at)| at)]
            .into_iter()
            .flatten()
    {
        addresses.push(at);
    }
    // A record is named after the title's bytecode where it has it, so the name
    // survives a translator rebuild and two runs share one record.
    let identified: Vec<(usize, usize, &[u8])> = stages
        .iter()
        .map(|(index, offset, bytes)| (*index, *offset, graphics.guest[*index].unwrap_or(*bytes)))
        .collect();
    let Some(name) = fingerprint(stream, &identified, &addresses) else { return };
    let folder = directory.join(&name);
    // A record written before `root_used` keeps the title's root even where a
    // reflected root replaced it, and cannot be replayed (dxil-spirv "Failed to
    // remap CBV"). Write it again; anything newer is already right.
    if std::fs::read_to_string(folder.join("recipe.txt")).is_ok_and(|recipe| recipe.contains("root_used 1\n")) {
        return;
    }
    if std::fs::create_dir_all(&folder).is_err() {
        return;
    }
    let written = (|| -> std::io::Result<()> {
        std::fs::write(folder.join("stream.bin"), stream)?;
        let mut recipe = String::new();
        // A stream holds addresses this recorder replaced; one written before it
        // did cannot be replayed, because the device would follow whatever the
        // writing process had at those addresses. Only a marked stream is played.
        recipe.push_str("replayable 1\n");
        // The root below is the one the pipeline was created with.
        recipe.push_str("root_used 1\n");
        recipe.push_str(&format!("size {size}\n"));
        let title = stages.iter().all(|(index, _, _)| graphics.guest[*index].is_some());
        if title {
            recipe.push_str("title 1\n");
        }
        for (index, offset, bytes) in &stages {
            let file = format!("{}.bin", STAGES[*index].to_lowercase());
            // Without the title's bytecode for every stage the record can only
            // hold what the translator emitted, as it always used to.
            let code = if title { graphics.guest[*index].unwrap_or(*bytes) } else { *bytes };
            std::fs::write(folder.join(&file), code)?;
            recipe.push_str(&format!("stage {} {offset} {} {}\n", STAGES[*index], file, code.len()));
            // Keep what this translator emitted beside it. A rebuild reproduces
            // the launch's translation only for a plain vertex/pixel pair; a
            // stencil variant, a linked pixel program or the screen rectangle's
            // generated geometry need grafts that only the runtime makes, so the
            // record falls back to these bytes and warms this build's cache.
            if title {
                let compiled = format!("{}.translated", STAGES[*index].to_lowercase());
                std::fs::write(folder.join(&compiled), bytes)?;
                recipe.push_str(&format!("translated {} {} {}\n", STAGES[*index], compiled, bytes.len()));
            }
        }
        let rooted: Vec<&str> =
            ["VS", "PS"].into_iter().zip(graphics.rooted).filter_map(|(name, rooted)| rooted.then_some(name)).collect();
        if !rooted.is_empty() {
            recipe.push_str(&format!("rooted {}\n", rooted.join(" ")));
        }
        if let Some((bytes, at)) = graphics.root {
            std::fs::write(folder.join("root.bin"), bytes)?;
            recipe.push_str(&format!("root_at {at} {}\n", bytes.len()));
        }
        if let Some((layout, at)) = graphics.layout {
            let bytes = encode_layout(layout);
            std::fs::write(folder.join("layout.bin"), &bytes)?;
            recipe.push_str(&format!("layout_at {at} {}\n", bytes.len()));
        }
        if let Some((output, at)) = graphics.stream_output {
            let bytes = encode_stream_output(output);
            std::fs::write(folder.join("so.bin"), &bytes)?;
            recipe.push_str(&format!("so_at {at} {}\n", bytes.len()));
        }
        let mut handle = std::fs::File::create(folder.join("recipe.txt"))?;
        handle.write_all(recipe.as_bytes())
    })();
    if written.is_err() {
        let _ = std::fs::remove_dir_all(&folder);
        return;
    }
    charge(&folder);
    RECORDED.fetch_add(1, Ordering::Relaxed);
}

/// A name that is the same for the same pipeline and differs otherwise.
/// `addresses` are the pointer fields, which a replay replaces.
fn fingerprint(stream: &[u8], stages: &[(usize, usize, &[u8])], addresses: &[usize]) -> Option<String> {
    // `addresses` are the pointer-sized fields a replay replaces, and they come
    // from the same walk that records them: each is the offset of a
    // `D3D12_SHADER_BYTECODE`, a root handle or a rebuilt descriptor. Zeroing
    // anything else would let two different pipelines share a name, so a new
    // caller must pass offsets of pointer fields only.
    let mut stable = stream.to_vec();
    for at in addresses {
        if let Some(field) = stable.get_mut(*at..*at + size_of::<usize>()) {
            field.fill(0);
        }
    }
    let mut joined = stable;
    for (index, _, bytes) in stages {
        joined.extend_from_slice(&u32::try_from(*index).ok()?.to_le_bytes());
        joined.extend_from_slice(bytes);
    }
    let digest = super::shader_cache::source_digest(&joined)?;
    Some(digest[..16].to_owned())
}

/// The input layout, in the form a replay rebuilds: a count, then each
/// element's semantic name followed by the fields that hold no address.
fn encode_layout(descriptor: *const D3D12_INPUT_LAYOUT_DESC) -> Vec<u8> {
    // SAFETY: the caller keeps the layout and its names alive until
    // CreatePipelineState returns, and capture runs before that call.
    let layout = unsafe { &*descriptor };
    let elements: &[windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC] =
        if layout.pInputElementDescs.is_null() || layout.NumElements == 0 {
            &[]
        } else {
            // SAFETY: the title supplied `NumElements` entries at that address.
            unsafe { std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize) }
        };
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(elements.len()).expect("a short element list").to_le_bytes());
    for element in elements {
        // SAFETY: a semantic name is a NUL-terminated string the title owns.
        let name = unsafe { std::ffi::CStr::from_ptr(element.SemanticName.0.cast()) }.to_bytes();
        push_name(&mut out, name);
        for value in [
            element.SemanticIndex,
            element.Format.0.cast_unsigned(),
            element.InputSlot,
            element.AlignedByteOffset,
            element.InputSlotClass.0.cast_unsigned(),
            element.InstanceDataStepRate,
        ] {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

/// The stream-output declaration, in the same form: the entries with their
/// names, then the buffer strides. The recorded desc keeps the rest.
fn encode_stream_output(descriptor: *const D3D12_STREAM_OUTPUT_DESC) -> Vec<u8> {
    // SAFETY: the caller keeps the declaration alive until CreatePipelineState
    // returns, and capture runs before that call.
    let output = unsafe { &*descriptor };
    let entries = if output.pSODeclaration.is_null() || output.NumEntries == 0 {
        &[][..]
    } else {
        // SAFETY: the title supplied `NumEntries` entries at that address.
        unsafe { std::slice::from_raw_parts(output.pSODeclaration, output.NumEntries as usize) }
    };
    let strides = if output.pBufferStrides.is_null() || output.NumStrides == 0 {
        &[][..]
    } else {
        // SAFETY: the title supplied `NumStrides` strides at that address.
        unsafe { std::slice::from_raw_parts(output.pBufferStrides, output.NumStrides as usize) }
    };
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(entries.len()).expect("a short entry list").to_le_bytes());
    for entry in entries {
        out.extend_from_slice(&entry.Stream.to_le_bytes());
        // SAFETY: a semantic name is a NUL-terminated string the title owns.
        let name = unsafe { std::ffi::CStr::from_ptr(entry.SemanticName.0.cast()) }.to_bytes();
        push_name(&mut out, name);
        out.extend_from_slice(&entry.SemanticIndex.to_le_bytes());
        out.extend_from_slice(&[entry.StartComponent, entry.ComponentCount, entry.OutputSlot]);
    }
    out.extend_from_slice(&u32::try_from(strides.len()).expect("a short stride list").to_le_bytes());
    for stride in strides {
        out.extend_from_slice(&stride.to_le_bytes());
    }
    out
}

fn push_name(out: &mut Vec<u8>, name: &[u8]) {
    out.extend_from_slice(&u32::try_from(name.len()).expect("a short name").to_le_bytes());
    out.extend_from_slice(name);
}

/// Keep a created root signature's serialized bytes on disk, so a record can
/// name them by digest. A compute record carries its root inline; a raster
/// record points at `roots/<digest>.bin` instead of copying it per pipeline.
pub(super) fn note_root_signature(bytes: &[u8]) {
    let Some(directory) = directory() else { return };
    let Some(digest) = super::shader_cache::source_digest(bytes) else { return };
    let folder = directory.join("roots");
    if folder.join(format!("{digest}.bin")).is_file() {
        return;
    }
    if std::fs::create_dir_all(&folder).is_err() {
        return;
    }
    let _ = std::fs::write(folder.join(format!("{digest}.bin")), bytes);
}

/// Record one compute pipeline as the title asked for it: its own bytecode and
/// the root the pipeline is created with. Neither changes when the translator
/// does, so a replay compiled by a later build still matches the cache a launch
/// looks up. Preparation translates these with whatever translator is current.
///
/// `root` is the root the device is given, not the one the title supplied: a
/// reflected table layout, a private scene root or a sampler root declares the
/// slots the translated program binds, and a record holding the title's root
/// instead describes a program the driver cannot bind ("Failed to remap").
pub(super) fn capture_compute_guest(
    guest: &[u8],
    translated: &[u8],
    root: Option<&[u8]>,
    request: Option<&str>,
    node_mask: u32,
    flags: i32,
) {
    let Some(directory) = directory() else { return };
    static RECORDED: AtomicUsize = AtomicUsize::new(0);
    if !may_record(RECORDED.load(Ordering::Relaxed)) {
        return;
    }
    let mut joined = guest.to_vec();
    if let Some(root) = root {
        joined.extend_from_slice(root);
    }
    let Some(digest) = super::shader_cache::source_digest(&joined) else { return };
    let folder = directory.join(&digest[..16]);
    if folder.join("recipe.txt").is_file() {
        return;
    }
    if std::fs::create_dir_all(&folder).is_err() {
        return;
    }
    let written = (|| -> std::io::Result<()> {
        std::fs::write(folder.join("guest.bin"), guest)?;
        let mut recipe = String::new();
        recipe.push_str("compute\n");
        // The translated program is written by preparation, which rebuilds it
        // from the title's bytecode; keeping a copy here would only be a copy of
        // the shader cache, and a stale one as soon as the translator changes.
        recipe.push_str(&format!("shader cs.bin {}\n", translated.len()));
        recipe.push_str(&format!("node_mask {node_mask}\nflags {flags}\n"));
        recipe.push_str(&format!("guest guest.bin {}\n", guest.len()));
        if let Some(root) = root {
            std::fs::write(folder.join("root.bin"), root)?;
            recipe.push_str(&format!("root root.bin {}\n", root.len()));
        }
        // The key this pipeline's own compile used. Preparation can then ask the
        // shader cache for the exact DXIL a launch will feed the driver, and the
        // same slow markers, instead of guessing which flags produced it.
        if let Some(request) = request {
            recipe.push_str(&format!("key {request}\n"));
        }
        let mut handle = std::fs::File::create(folder.join("recipe.txt"))?;
        handle.write_all(recipe.as_bytes())
    })();
    if written.is_err() {
        let _ = std::fs::remove_dir_all(&folder);
        return;
    }
    charge(&folder);
    RECORDED.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "../tests/device/pso_record.rs"]
mod tests;
