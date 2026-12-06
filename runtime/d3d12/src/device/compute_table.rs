//! Desktop signatures for shaders whose physical table layout is encoded in FSSM.
use super::compute::RootSource;
use std::sync::Arc;
use tuxbox_dxbc::rootsig::{RootParamKind, parse_rts0};
use windows::Win32::Foundation::{E_INVALIDARG, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

pub(crate) struct ComputeTable {
    pub(crate) native: ID3D12RootSignature,
    pub(crate) original: RootSource,
    pub(crate) layout: RootSource,
    pub(crate) lengths: Vec<u32>,
    /// Corroborated physical records when the root retains wider declarations.
    pub(crate) active_tables: Option<Vec<Vec<std::ops::Range<u32>>>>,
    pub(crate) accessed_views: Vec<(usize, std::ops::Range<u32>)>,
    pub(crate) index_map: Option<IndexMapBinding>,
    /// LOCAL: appended host parameters that bind the same guest table
    /// (host index, guest slot), e.g. a pixel-only copy of a mesh-rewritten table.
    pub(crate) mirrors: Vec<(u32, u32)>,
    /// The root a mesh pipeline's pixel program is translated against when
    /// that program reads a table at other slots than the title declares.
    pub(crate) pixel_root: Option<RootSource>,
    /// The appended root SRV that receives the resource heap's buffer stride
    /// table (t1, space32766; see `descriptor_paging::strides`).
    pub(crate) heap_strides: Option<u32>,
    /// The appended root UAV that receives the heap write bitmap
    /// (u0, space32766; see `tuxbox_dxbc::heap_writes`).
    pub(crate) heap_writes: Option<u32>,
    /// The program stores images through the heap: the bitmap names written
    /// slots as well as read ones.
    pub(crate) heap_stores: bool,
    /// The appended root UAV that receives the loop report
    /// (u1, space32766; see `loop_report`).
    pub(crate) loop_report: Option<u32>,
}

impl ComputeTable {
    pub(crate) fn materialization_ranges(&self, slot: usize) -> &[std::ops::Range<u32>] {
        self.active_tables
            .as_ref()
            .and_then(|tables| tables.get(slot))
            .map_or_else(|| self.layout.inline_ranges(slot), Vec::as_slice)
    }
}

/// Root descriptors appended after the index map, each two of the root's 64 DWORDs.
#[derive(Clone, Copy, Default)]
pub(super) struct Extras {
    /// The resource heap's buffer stride table.
    strides: bool,
    /// The heap write bitmap, for a program with untraced image stores.
    heap_writes: bool,
    /// The bitmap for a program that reads the heap, so its reads are noted
    /// (`placement::read_residency`).
    reads: bool,
    /// The loop report (`loop_report`), for a looping program while it is on.
    report: bool,
}

impl Extras {
    /// Whether a root with `flags` takes the bitmap: for stores, or for reads
    /// where the root indexes the heap directly.
    fn bitmap(self, flags: u32) -> bool {
        self.heap_writes || (self.reads && flags & 0x400 != 0)
    }

    fn any(self, flags: u32) -> bool {
        self.strides || self.bitmap(flags) || self.report
    }
}

/// Whether the program has an image store that no table slot accounts for
/// (`image_writes::table_image_writes`): its translation then records the heap
/// slots it stores through in the bitmap.
fn untraced_image_stores(program: &Program<'_>) -> bool {
    let untraced = |code: &[u8]| tuxbox_dxbc::image_writes::table_image_writes(code).is_none();
    match program {
        Program::Compute(shader) => untraced(shader),
        // Only a pixel stage stores through the heap; a stream without one has no such store.
        Program::Raster { pixel, .. } => pixel.is_some_and(untraced),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct IndexMapBinding {
    pub(crate) slot: u32,
    pub(crate) scalar_word: u32,
    pub(crate) scalar_mask: u32,
}

#[derive(Clone, Copy)]
pub(super) enum Program<'a> {
    Compute(&'a [u8]),
    /// A vertex stage with the pixel stage it feeds. A depth-only stream has no
    /// pixel stage, and its root then carries the vertex stage's bindings alone.
    Raster {
        vertex: &'a [u8],
        pixel: Option<&'a [u8]>,
    },
}

pub(super) enum TableLayout {
    Unsupported,
    Original(OriginalTable),
    Reflected(Arc<ComputeTable>),
}

pub(super) struct OriginalTable {
    lengths: Vec<u32>,
    active: Vec<Vec<std::ops::Range<u32>>>,
    views: Vec<(usize, std::ops::Range<u32>)>,
}

impl OriginalTable {
    fn new(
        lengths: Vec<u32>,
        views: Vec<(usize, std::ops::Range<u32>)>,
        bindings: &[tuxbox_dxbc::compute_table::Binding],
    ) -> Result<Self> {
        let mut active = vec![Vec::new(); lengths.len()];
        for binding in bindings {
            let end = binding.slot.checked_add(1).ok_or(E_INVALIDARG)?;
            if end > *lengths.get(binding.table as usize).ok_or(E_INVALIDARG)? {
                return Err(E_INVALIDARG.into());
            }
            active.get_mut(binding.table as usize).ok_or(E_INVALIDARG)?.push(binding.slot..end);
        }
        Ok(Self { lengths, active, views })
    }

    pub(super) fn with_root(self, native: ID3D12RootSignature, root: &RootSource) -> Arc<ComputeTable> {
        Arc::new(ComputeTable {
            native,
            original: root.clone(),
            layout: root.clone(),
            lengths: self.lengths,
            active_tables: Some(self.active),
            accessed_views: self.views,
            index_map: None,
            mirrors: Vec::new(),
            pixel_root: None,
            heap_strides: None,
            heap_writes: None,
            heap_stores: false,
            loop_report: None,
        })
    }
}

/// The program with an embedded root signature hidden from the binding reader.
/// FSSM records describe the table layout a program was compiled for,
/// whatever root it embeds, and a pipeline root overrides that root when the
/// stage is translated (see `shader_cache::with_root`). Renaming the part keeps
/// every other offset valid.
pub(super) fn layout_view(shader: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let tag = tuxbox_dxbc::Dxbc::parse(shader)
        .ok()
        .and_then(|dxbc| dxbc.chunk(b"RTS0").map(|root| root.offset))
        .and_then(|offset| offset.checked_sub(8))
        .filter(|&tag| shader.get(tag..tag + 4) == Some(b"RTS0"));
    match tag {
        Some(tag) => {
            let mut copy = shader.to_vec();
            copy[tag..tag + 4].copy_from_slice(b"RTSX");
            copy.into()
        }
        None => shader.into(),
    }
}

/// Private static samplers (space 32765) for a program whose literal sampler
/// states are not all among the guest root's static samplers. The console builds
/// a sampler from constant words, so a title can pair a program with a root that
/// lacks its state. The translator binds any static sampler whose state equals
/// the words (`inline_sampler::matches_static`), the guest's own first.
fn missing_literal_samplers(shader: &[u8], stage: u32, existing: &[[u32; 13]]) -> Vec<[u32; 13]> {
    let Some(private) = tuxbox_dxbc::inline_sampler::private(shader, stage) else { return Vec::new() };
    let covered = |p: &[u32; 13]| existing.iter().any(|s| s[..10] == p[..10] && (s[12] == 0 || s[12] == p[12]));
    if private.iter().all(covered) { Vec::new() } else { private }
}

/// The literal samplers of a pixel program under a root with no static samplers,
/// which `inline_sampler::unmatched` leaves alone. One declared sampler keeps its
/// register; otherwise each state takes a private register (space 32765) from 0,
/// where the translation against a root with only those samplers reads them.
pub(super) fn rootless_pixel_samplers(pixel: &[u8]) -> Option<Vec<[u32; 13]>> {
    tuxbox_dxbc::inline_sampler::pixel(pixel)
        .map(|s| vec![s])
        .or_else(|| tuxbox_dxbc::inline_sampler::private(pixel, 0))
}

/// Private static samplers for each literal state no static sampler of the root
/// visible to the stage has (`inline_sampler::unmatched`). They take registers
/// after every sampler register the root uses: the translator names a sampler by
/// its register, so `missing_literal_samplers`' registers from 0 can overlap the
/// root's own in another space. That also covers a root that indexes the heap
/// (flag 0x800) and a program `inline_sampler::private` cannot vouch for.
/// `missing_literal_samplers` remains for the rest.
fn literal_samplers(shader: &[u8], stage: u32, signature: &tuxbox_dxbc::rootsig::RootSig) -> Vec<[u32; 13]> {
    if let Some(unmatched) = tuxbox_dxbc::inline_sampler::unmatched(shader, stage, signature) {
        return unmatched;
    }
    if signature.flags & 0x800 == 0 {
        missing_literal_samplers(shader, stage, &signature.static_samplers)
    } else {
        Vec::new()
    }
}

pub(super) fn static_sampler(s: [u32; 13]) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s[0].cast_signed()),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s[1].cast_signed()),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s[2].cast_signed()),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s[3].cast_signed()),
        MipLODBias: f32::from_bits(s[4]),
        MaxAnisotropy: s[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(s[6].cast_signed()),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s[7].cast_signed()),
        MinLOD: f32::from_bits(s[8]),
        MaxLOD: f32::from_bits(s[9]),
        ShaderRegister: s[10],
        RegisterSpace: s[11],
        ShaderVisibility: D3D12_SHADER_VISIBILITY(s[12].cast_signed()),
    }
}

/// The guest root with the private literal samplers a compute program builds
/// from constant words and the root leaves out. Its parameters are the guest's,
/// so the title's arguments bind unchanged; only the static samplers grow.
/// For roots a reflected table cannot describe (more than two tables).
pub(super) fn sampler_root(
    device: &ID3D12Device,
    original: &RootSource,
    shader: &[u8],
    node: u32,
) -> Result<Option<(ID3D12RootSignature, RootSource)>> {
    let Ok(signature) = parse_rts0(original.payload()) else { return Ok(None) };
    let recovered = literal_samplers(shader, 5, &signature);
    if recovered.is_empty() {
        return Ok(None);
    }
    let bytes = original.serialized();
    // SAFETY: `bytes` is a serialized root signature that outlives the call and `reader` a local it fills;
    // every pointer in the description it returns belongs to `reader`, which outlives the reads, and each
    // union is read by the version or parameter type it carries.
    unsafe {
        let mut reader = None::<ID3D12VersionedRootSignatureDeserializer>;
        D3D12CreateVersionedRootSignatureDeserializer(
            bytes.as_ptr().cast(),
            bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut reader).cast(),
        )?;
        let reader = reader.ok_or(E_POINTER)?;
        let mut desc = *reader.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1)?;
        let source = desc.Anonymous.Desc_1_1;
        let mut samplers = if source.NumStaticSamplers == 0 {
            Vec::new()
        } else {
            if source.pStaticSamplers.is_null() {
                return Err(E_INVALIDARG.into());
            }
            std::slice::from_raw_parts(source.pStaticSamplers, source.NumStaticSamplers as usize).to_vec()
        };
        samplers.extend(recovered.into_iter().map(static_sampler));
        desc.Anonymous.Desc_1_1.pStaticSamplers = samplers.as_ptr();
        desc.Anonymous.Desc_1_1.NumStaticSamplers = u32::try_from(samplers.len()).expect("a few static samplers");
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or(E_POINTER)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        let native = device.CreateRootSignature(node, bytes)?;
        super::pso_record::note_root_signature(bytes);
        Ok(Some((native, RootSource::new(bytes))))
    }
}

pub(super) fn reflected(
    device: &ID3D12Device,
    original: &RootSource,
    program: Program<'_>,
    node: u32,
) -> Result<TableLayout> {
    let heap_writes = untraced_image_stores(&program);
    let reads = super::placement::read_residency_enabled();
    let report = super::loop_report::wanted(&program);
    reflected_root(device, original, program, node, Extras { strides: false, heap_writes, reads, report })
}

/// The reflected root with the resource heap's buffer stride table appended,
/// for a program the translator could only express with each slot's stride.
pub(super) fn reflected_with_strides(
    device: &ID3D12Device,
    original: &RootSource,
    program: Program<'_>,
    node: u32,
) -> Result<TableLayout> {
    let heap_writes = untraced_image_stores(&program);
    let reads = super::placement::read_residency_enabled();
    let report = super::loop_report::wanted(&program);
    reflected_root(device, original, program, node, Extras { strides: true, heap_writes, reads, report })
}

fn reflected_root(
    device: &ID3D12Device,
    original: &RootSource,
    program: Program<'_>,
    node: u32,
    extras: Extras,
) -> Result<TableLayout> {
    let Ok(signature) = parse_rts0(original.payload()) else {
        return Ok(TableLayout::Unsupported);
    };
    let mut scalar_index = None;
    let mut resolve_constants = None;
    let mut corroborated_raster = false;
    // The user-data layout confirmed every compute binding against this root.
    let mut verified_compute = false;
    let mut recovered_samplers = Vec::new();
    // The index map's root SRV is read by every stage of a compute root, only by
    // the pixel stage of a raster one.
    let mut index_map_visibility = D3D12_SHADER_VISIBILITY_PIXEL;
    let bindings = match (&program, signature.params.as_slice()) {
        // A bindless root: no tables, only constants and root descriptors, with
        // CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED. The program picks descriptors by heap
        // index, so it needs no table layout, only the guest-to-host index map
        // once descriptors are paged.
        (Program::Compute(shader), _)
            if bindless_compute_root(&signature) && heap_indexed_tabled_root(&signature, extras) =>
        {
            // Compute never reads the scalar word; it only marks the map.
            scalar_index = Some((0, 0));
            index_map_visibility = D3D12_SHADER_VISIBILITY_ALL;
            recovered_samplers = literal_samplers(shader, 5, &signature);
            Some(Vec::new())
        }
        (Program::Compute(shader), params) => {
            let tables = match params {
                [tables @ .., last] if matches!(last.kind, RootParamKind::Constants { num32: 1..=4, .. }) => tables,
                _ => params,
            };
            // Leading tables, then root descriptors and constants that pass
            // through unchanged. Beyond one or two tables with trailing
            // constants, every descriptor must be confirmed by the user data.
            let leading = params.iter().take_while(|p| matches!(p.kind, RootParamKind::Table(_))).count();
            let simple =
                (1..=2).contains(&tables.len()) && tables.iter().all(|p| matches!(p.kind, RootParamKind::Table(_)));
            let extended = !simple
                && leading >= 1
                && params[leading..]
                    .iter()
                    .all(|p| matches!(p.kind, RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. }));
            if !simple && !extended {
                if heap_indexed_tabled_root(&signature, extras) {
                    return append_corroborated_ranges(device, original, shader, &signature, node, extras);
                }
                return Ok(TableLayout::Unsupported);
            }
            // The program can still pick resources by heap index. Without the
            // map the root stays the guest's and its dispatch is skipped once
            // descriptors are paged.
            if heap_indexed_tabled_root(&signature, extras) {
                scalar_index = Some((0, 0));
                index_map_visibility = D3D12_SHADER_VISIBILITY_ALL;
            }
            if signature.static_samplers.is_empty() && signature.flags & 0x800 == 0 {
                recovered_samplers = tuxbox_dxbc::inline_sampler::private(shader, 5).unwrap_or_default();
            } else {
                recovered_samplers = literal_samplers(shader, 5, &signature);
            }
            let checked = tuxbox_dxbc::compute_table::compute_root_bindings(&layout_view(shader), &signature).map(
                |(bindings, constants)| {
                    resolve_constants = constants;
                    verified_compute = true;
                    bindings
                },
            );
            if tables.len() == 2 || extended {
                checked
            } else {
                // One table: bindings the user-data layout cannot confirm keep
                // the program's own reflection, as before.
                checked.or_else(|| tuxbox_dxbc::compute_table::bindings(&layout_view(shader), 5))
            }
        }
        (Program::Raster { pixel, .. }, _)
            if bindless_compute_root(&signature) && heap_indexed_tabled_root(&signature, extras) =>
        {
            scalar_index = Some((0, 0));
            index_map_visibility = D3D12_SHADER_VISIBILITY_ALL;
            recovered_samplers = pixel.map(|pixel| literal_samplers(pixel, 0, &signature)).unwrap_or_default();
            Some(Vec::new())
        }
        // Leading tables (each read from s8 + N), then root descriptors and
        // constants. A single ordinary table may also have a constant tail.
        // Every descriptor must be confirmed by the user-data layout of both
        // stages; the tail parameters pass through unchanged.
        (Program::Raster { vertex, pixel }, _) if corroborated_raster_root(&signature) => {
            let get = |shader: &[u8], stage| {
                tuxbox_dxbc::compute_table::root_bindings(&layout_view(shader), stage, &signature)
            };
            // These roots took the guest root before. Anything the stages disagree
            // on keeps that.
            let Some(bindings) = raster_bindings(get(vertex, 1), pixel.map(|pixel| get(pixel, 0))) else {
                if heap_indexed_tabled_root(&signature, extras) {
                    return append_index_map_only(device, original, &signature, node, extras);
                }
                return Ok(TableLayout::Unsupported);
            };
            corroborated_raster = true;
            if heap_indexed_tabled_root(&signature, extras) {
                scalar_index = Some((0, 0));
                index_map_visibility = D3D12_SHADER_VISIBILITY_ALL;
            }
            // A static sampler the title compiled into the pixel shader and left out
            // of this root. The translation reads the root built here, so it finds it.
            // Otherwise (a heap-indexing program, or a state the root names another
            // way), each literal state the root lacks takes a private register.
            recovered_samplers = pixel
                .and_then(|pixel| {
                    tuxbox_dxbc::inline_sampler::omitted(pixel, &signature)
                        .or_else(|| tuxbox_dxbc::inline_sampler::unmatched(pixel, 0, &signature))
                })
                .unwrap_or_default();
            Some(bindings)
        }
        (Program::Raster { vertex, pixel }, [table, rest @ ..])
            if matches!(table.kind, RootParamKind::Table(_))
                && (rest.is_empty()
                    || matches!(rest, [param] if signature.flags & 0xc00 != 0 &&
                matches!(param.kind, RootParamKind::Constants { num32: 1..=4, .. }))) =>
        {
            if let [constants] = rest
                && let Some(pixel) = pixel
                && let RootParamKind::Constants { num32, .. } = constants.kind
                && let Some(index) = tuxbox_dxbc::compute_table::scalar_heap_index(pixel, num32)
            {
                capture_stage_root(pixel, original);
                if signature.flags & 0x400 != 0 {
                    scalar_index = Some(index);
                }
            }
            if scalar_index.is_none() && heap_indexed_tabled_root(&signature, extras) {
                scalar_index = Some((0, 0));
                index_map_visibility = D3D12_SHADER_VISIBILITY_ALL;
            }
            if !rest.is_empty() && signature.flags & 0x800 == 0 && scalar_index.is_none() {
                return Ok(TableLayout::Unsupported);
            }
            let ordinary = rest.is_empty() && signature.flags & 0xc00 == 0;
            let both_stages = |check_user_layout| {
                let get = |shader: &[u8], stage| {
                    if check_user_layout {
                        tuxbox_dxbc::compute_table::root_bindings(&layout_view(shader), stage, &signature)
                    } else {
                        tuxbox_dxbc::compute_table::bindings(&layout_view(shader), stage)
                    }
                };
                // A stream with no pixel stage has no pixel bindings to add.
                let pixel_bindings = match pixel {
                    Some(pixel) => get(pixel, 0)?,
                    None => Vec::new(),
                };
                Some((get(vertex, 1)?, pixel_bindings))
            };
            let checked = ordinary.then(|| both_stages(true)).flatten();
            corroborated_raster = checked.is_some();
            let Some((mut bindings, pixel_bindings)) = checked.or_else(|| both_stages(false)) else {
                if heap_indexed_tabled_root(&signature, extras) {
                    return append_index_map_only(device, original, &signature, node, extras);
                }
                return Ok(TableLayout::Unsupported);
            };
            if let Some(pixel) = pixel {
                if signature.static_samplers.is_empty() && ordinary {
                    recovered_samplers = rootless_pixel_samplers(pixel).unwrap_or_default();
                } else if !signature.static_samplers.is_empty() {
                    recovered_samplers = literal_samplers(pixel, 0, &signature);
                }
            }
            for b in pixel_bindings {
                if let Some(existing) = bindings.iter().find(|r| r.slot == b.slot) {
                    if *existing != b {
                        return Err(E_INVALIDARG.into());
                    }
                } else {
                    bindings.push(b);
                }
            }
            bindings.sort_by_key(|r| r.slot);
            Some(bindings)
        }
        (Program::Raster { .. }, _) if heap_indexed_tabled_root(&signature, extras) => {
            return append_index_map_only(device, original, &signature, node, extras);
        }
        _ => return Ok(TableLayout::Unsupported),
    };
    let Some(bindings) = bindings else {
        if let Program::Compute(shader) = program {
            return append_corroborated_ranges(device, original, shader, &signature, node, extras);
        }
        return Ok(TableLayout::Unsupported);
    };
    // Root SRVs read through their address keep their parameter; only the
    // register the shader names for them can change.
    let (root_srvs, bindings): (Vec<_>, Vec<_>) =
        bindings.into_iter().partition(|b| b.kind == tuxbox_dxbc::compute_table::ROOT_SRV);
    let Some(srv_registers) = root_srv_renames(&signature, &root_srvs) else {
        return Ok(TableLayout::Unsupported);
    };
    // A reflected table binds through the resource heap at draw time, so a root
    // SRV rename alone (no table binding) keeps the guest root.
    if signature.version != 2 || (bindings.is_empty() && scalar_index.is_none()) {
        return Ok(TableLayout::Unsupported);
    }
    let tables = signature.params.len().max(2);
    let mut lengths = vec![0; tables];
    let mut rewrite = vec![false; tables];
    let mut accessed_views = Vec::new();
    for (index, param) in signature.params.iter().enumerate() {
        if let RootParamKind::Table(ranges) = &param.kind
            && (index >= lengths.len()
                || param.visibility != 0
                || ranges.is_empty()
                || ranges.iter().any(|r| r.range_type > 2 || r.num == u32::MAX))
        {
            return Ok(TableLayout::Unsupported);
        }
    }
    for b in &bindings {
        let index = b.table as usize;
        let Some(RootParamKind::Table(ranges)) = signature.params.get(index).map(|p| &p.kind) else {
            return Ok(TableLayout::Unsupported);
        };
        let end = b.slot.checked_add(1).ok_or(E_INVALIDARG)?;
        lengths[index] = lengths[index].max(end);
        if b.kind < 2 {
            accessed_views.push((index, b.slot..end));
        }
        let mut next = 0;
        let covered = ranges.iter().any(|r| {
            let start = if r.offset_in_table == u32::MAX { next } else { r.offset_in_table };
            next = start.saturating_add(r.num);
            (start..next).contains(&b.slot)
                && r.range_type == b.kind
                && r.space == b.space
                && r.base_register.checked_add(b.slot - start) == Some(b.register)
        });
        rewrite[index] |= !covered;
    }
    let rewrite_constants = resolve_constants.filter(|c| {
        !matches!(signature.params.get(c.param as usize).map(|p| &p.kind),
            Some(RootParamKind::Constants { register, space, .. }) if (*register, *space) == (c.register, c.space))
    });
    if !rewrite.contains(&true)
        && srv_registers.is_empty()
        && scalar_index.is_none()
        && rewrite_constants.is_none()
        && recovered_samplers.is_empty()
        && !extras.any(signature.flags)
    {
        // A root that already matches still has a consumer footprint. Its
        // wider declaration must not force unused records to materialize.
        return Ok(TableLayout::Original(OriginalTable::new(lengths, accessed_views, &bindings)?));
    }

    let bytes = original.serialized();
    // Keep the original static samplers, descriptor volatility and root flags.
    // The input description stays live through D3D12SerializeVersionedRootSignature.
    // SAFETY: `bytes` is a serialized root signature that outlives the call and `reader` a local it fills;
    // every pointer in the description it returns belongs to `reader`, which outlives the reads, and each
    // union is read by the version or parameter type it carries.
    unsafe {
        let mut reader = None::<ID3D12VersionedRootSignatureDeserializer>;
        D3D12CreateVersionedRootSignatureDeserializer(
            bytes.as_ptr().cast(),
            bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut reader).cast(),
        )?;
        let reader = reader.ok_or(E_POINTER)?;
        let mut desc = *reader.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1)?;
        let source = desc.Anonymous.Desc_1_1;
        if source.NumParameters as usize != signature.params.len()
            || (source.NumParameters != 0 && source.pParameters.is_null())
        {
            return Err(E_INVALIDARG.into());
        }
        // Zero-parameter direct-indexed roots are legal and can have a null
        // parameter pointer. Avoid forming a Rust slice from that pointer.
        let mut parameters = if source.NumParameters == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(source.pParameters, signature.params.len()).to_vec()
        };
        let mut range_storage = vec![Vec::new(); tables];
        for (index, ranges) in range_storage.iter_mut().enumerate().filter(|(i, _)| rewrite[*i]) {
            let parameter = &mut parameters[index];
            let table = parameter.Anonymous.DescriptorTable;
            let guest_ranges = std::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize);
            for b in bindings.iter().filter(|b| b.table as usize == index) {
                let ty = D3D12_DESCRIPTOR_RANGE_TYPE(b.kind.cast_signed());
                let mut matched = guest_ranges.iter().filter(|r| r.RangeType == ty);
                let flags = if let Some(first) = matched.next() {
                    if matched.any(|r| r.Flags != first.Flags) {
                        return Ok(TableLayout::Unsupported);
                    }
                    first.Flags
                } else if corroborated_raster
                    || verified_compute
                    || resolve_constants.is_some()
                    || !recovered_samplers.is_empty()
                {
                    // This table ABI omits some native resource classes in the stream root.
                    D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                } else {
                    return Ok(TableLayout::Unsupported);
                };
                ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: ty,
                    NumDescriptors: 1,
                    BaseShaderRegister: b.register,
                    RegisterSpace: b.space,
                    Flags: flags,
                    OffsetInDescriptorsFromTableStart: b.slot,
                });
            }
            parameter.Anonymous.DescriptorTable = D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: u32::try_from(ranges.len()).expect("a few descriptor ranges"),
                pDescriptorRanges: ranges.as_ptr(),
            };
        }
        for &(index, register, space) in &srv_registers {
            let parameter = &mut parameters[index];
            if parameter.ParameterType != D3D12_ROOT_PARAMETER_TYPE_SRV {
                return Ok(TableLayout::Unsupported);
            }
            parameter.Anonymous.Descriptor.ShaderRegister = register;
            parameter.Anonymous.Descriptor.RegisterSpace = space;
        }
        if let Some(constants) = rewrite_constants {
            // The user-data record matched this parameter's size; only its
            // register and space move.
            let Some(parameter) = parameters
                .get_mut(constants.param as usize)
                .filter(|p| p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
            else {
                return Ok(TableLayout::Unsupported);
            };
            parameter.Anonymous.Constants.ShaderRegister = constants.register;
            parameter.Anonymous.Constants.RegisterSpace = constants.space;
        }
        let index_map = scalar_index.map(|(scalar_word, scalar_mask)| IndexMapBinding {
            slot: source.NumParameters,
            scalar_word,
            scalar_mask,
        });
        if index_map.is_some() {
            // Read through a root SRV so the map itself never occupies a
            // guest-addressable descriptor. The CPU can publish new indices
            // after this draw has been recorded.
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                ShaderVisibility: index_map_visibility,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: 32766,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        }
        let strides = extras.strides;
        let heap_strides = strides.then_some(u32::try_from(parameters.len()).expect("a few root parameters"));
        if strides {
            // Like the index map: a root SRV, never a guest-addressable descriptor.
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 1,
                        RegisterSpace: 32766,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        }
        // Only with room left: without it the program keeps publishing every
        // writable texture in the heap, as it does without the bitmap.
        let room = native_dword_cost(&parameters).saturating_add(2) <= 64;
        let heap_writes = (extras.bitmap(signature.flags) && room)
            .then_some(u32::try_from(parameters.len()).expect("a few root parameters"));
        if heap_writes.is_some() {
            // Written by the translated program, read back after the batch:
            // a root UAV, never a guest-addressable descriptor.
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: tuxbox_dxbc::heap_writes::REGISTER,
                        RegisterSpace: tuxbox_dxbc::heap_writes::SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        }
        let loop_report = super::loop_report::append(&mut parameters, extras.report);
        desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        let samplers: Vec<_> = recovered_samplers.into_iter().map(static_sampler).collect();
        // Recovered samplers join the root's own: `omitted` and `unmatched` give them
        // registers the root does not use, `missing_literal_samplers` the private
        // space, and the other recoveries apply only to a root with none.
        let samplers: Vec<_> = if samplers.is_empty() || source.NumStaticSamplers == 0 {
            samplers
        } else {
            if source.pStaticSamplers.is_null() {
                return Err(E_INVALIDARG.into());
            }
            let mut all =
                std::slice::from_raw_parts(source.pStaticSamplers, source.NumStaticSamplers as usize).to_vec();
            all.extend(samplers);
            all
        };
        if !samplers.is_empty() {
            desc.Anonymous.Desc_1_1.pStaticSamplers = samplers.as_ptr();
            desc.Anonymous.Desc_1_1.NumStaticSamplers = u32::try_from(samplers.len()).expect("a few static samplers");
        }
        desc.Anonymous.Desc_1_1.pParameters = parameters.as_ptr();
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or(E_POINTER)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        let native = device.CreateRootSignature(node, bytes)?;
        super::pso_record::note_root_signature(bytes);
        Ok(TableLayout::Reflected(Arc::new(ComputeTable {
            native,
            original: original.clone(),
            layout: RootSource::new(bytes),
            lengths,
            active_tables: None,
            accessed_views,
            index_map,
            mirrors: Vec::new(),
            pixel_root: None,
            heap_strides,
            heap_writes,
            heap_stores: extras.heap_writes && heap_writes.is_some(),
            loop_report,
        })))
    }
}

/// The raster root shapes whose bindings must be confirmed by both stages.
/// The bindings a raster root must carry: the vertex stage's, joined with the
/// pixel stage's when the stream has one. `None` when a stage's bindings could
/// not be read, or the two stages disagree about a slot or a register.
fn raster_bindings(
    vertex: Option<Vec<tuxbox_dxbc::compute_table::Binding>>,
    pixel: Option<Option<Vec<tuxbox_dxbc::compute_table::Binding>>>,
) -> Option<Vec<tuxbox_dxbc::compute_table::Binding>> {
    match pixel {
        Some(pixel) => tuxbox_dxbc::compute_table::merge_raster_bindings(vertex?, pixel?),
        None => vertex,
    }
}

/// The root SRV parameters whose register the program names differently from
/// the root, as (parameter, register, space) in the program's naming. The
/// console reads a root SRV through its address, so the parameter stays where
/// it is and only its register follows the program. `None` when a binding
/// names a parameter that is not a root SRV.
fn root_srv_renames(
    signature: &tuxbox_dxbc::rootsig::RootSig,
    root_srvs: &[tuxbox_dxbc::compute_table::Binding],
) -> Option<Vec<(usize, u32, u32)>> {
    let mut renames = Vec::new();
    for b in root_srvs {
        let RootParamKind::Descriptor { kind: 3, register, space } = &signature.params.get(b.table as usize)?.kind
        else {
            return None;
        };
        if (*register, *space) != (b.register, b.space) {
            renames.push((b.table as usize, b.register, b.space));
        }
    }
    Some(renames)
}

fn corroborated_raster_root(signature: &tuxbox_dxbc::rootsig::RootSig) -> bool {
    let leading = tuxbox_dxbc::compute_table::leading_tables(signature);
    let tail = &signature.params[leading..];
    if leading > 1 {
        tail.iter().all(|p| matches!(p.kind, RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. }))
    } else {
        // Bare-table roots keep their existing reflection fallback. Heap-direct
        // roots keep scalar heap-index recovery in the branch below.
        leading == 1
            && signature.flags & 0xc00 == 0
            && !tail.is_empty()
            && tail.iter().all(|p| matches!(p.kind, RootParamKind::Constants { .. }))
    }
}

/// CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED with no descriptor tables: only root
/// constants and root descriptors, every resource picked by heap index. The
/// root also needs room for the index map's root SRV, two of its 64 DWORDs; a
/// fuller root stays the guest's rather than failing to serialize.
fn bindless_compute_root(signature: &tuxbox_dxbc::rootsig::RootSig) -> bool {
    let cost = signature.params.iter().try_fold(0u32, |cost, p| match p.kind {
        RootParamKind::Constants { num32, .. } => Some(cost.saturating_add(num32)),
        RootParamKind::Descriptor { .. } => Some(cost.saturating_add(2)),
        RootParamKind::Table(_) => None,
    });
    signature.flags & 0x400 != 0 && cost.is_some_and(|cost| cost <= 62)
}

/// The root UAV that receives the heap write bitmap, visible to `visibility`.
pub(super) fn heap_writes_parameter(visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        ShaderVisibility: visibility,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: tuxbox_dxbc::heap_writes::REGISTER,
                RegisterSpace: tuxbox_dxbc::heap_writes::SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
    }
}

/// What built root parameters cost of the root's 64 DWORDs.
pub(super) fn native_dword_cost(parameters: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    parameters.iter().fold(0u32, |cost, p| {
        cost.saturating_add(match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            // SAFETY: the type tag selects the constants member.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            _ => 2,
        })
    })
}

fn root_dword_cost(signature: &tuxbox_dxbc::rootsig::RootSig) -> u32 {
    signature.params.iter().fold(0u32, |cost, p| {
        cost.saturating_add(match p.kind {
            RootParamKind::Table(_) => 1,
            RootParamKind::Constants { num32, .. } => num32,
            RootParamKind::Descriptor { .. } => 2,
        })
    })
}

/// CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED with descriptor tables as well. Like a
/// bindless root it takes the index map, if its root SRV still fits: a table
/// costs one DWORD of 64, a root descriptor two. When `strides` is true, two
/// additional DWORDs are reserved for the heap stride table (`t1, space32766`).
fn heap_indexed_tabled_root(signature: &tuxbox_dxbc::rootsig::RootSig, extras: Extras) -> bool {
    // The heap write bitmap is optional and appended only where it still fits,
    // so it never keeps a root from the index map.
    let limit = if extras.strides { 60 } else { 62 };
    signature.flags & 0x400 != 0 && root_dword_cost(signature) <= limit
}

/// Keep every embedded range and append FSSM slots the root left out, plus the
/// resource heap index map when `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` is set.
/// Shaders that already translate keep their parameter indexes. The game's
/// descriptor-table handle still addresses the slot FSSM recorded.
fn append_corroborated_ranges(
    device: &ID3D12Device,
    original: &RootSource,
    shader: &[u8],
    signature: &tuxbox_dxbc::rootsig::RootSig,
    node: u32,
    extras: Extras,
) -> Result<TableLayout> {
    if signature.version != 2 {
        return Ok(TableLayout::Unsupported);
    }
    let extra = tuxbox_dxbc::compute_table::missing_root_descriptors(shader, signature);
    let append_map = heap_indexed_tabled_root(signature, extras);
    // Each appended descriptor only if it still fits after the index map.
    let used = root_dword_cost(signature).saturating_add(if append_map { 2 } else { 0 });
    let strides = extras.strides && used <= 62;
    let fits = used.saturating_add(2 * u32::from(strides)) <= 62;
    let (heap_writes, reads, report) = (extras.heap_writes && fits, extras.reads && fits, extras.report && fits);
    if extra.is_empty() && !append_map {
        return Ok(TableLayout::Unsupported);
    }
    let extras = Extras { strides, heap_writes, reads, report };
    append_ranges_and_map(device, original, &extra, signature, node, append_map, extras)
}

/// Keep all finite guest descriptor tables as-is and append the resource heap
/// index map (and optional stride table) for a direct-indexed root.
fn append_index_map_only(
    device: &ID3D12Device,
    original: &RootSource,
    signature: &tuxbox_dxbc::rootsig::RootSig,
    node: u32,
    extras: Extras,
) -> Result<TableLayout> {
    if signature.version != 2 || !heap_indexed_tabled_root(signature, extras) {
        return Ok(TableLayout::Unsupported);
    }
    append_ranges_and_map(device, original, &[], signature, node, true, extras)
}

fn append_ranges_and_map(
    device: &ID3D12Device,
    original: &RootSource,
    extra: &[tuxbox_dxbc::compute_table::Binding],
    signature: &tuxbox_dxbc::rootsig::RootSig,
    node: u32,
    append_map: bool,
    extras: Extras,
) -> Result<TableLayout> {
    let strides = extras.strides;
    let bytes = original.serialized();
    // SAFETY: `bytes` is a serialized root signature that outlives the call and `reader` a local it fills;
    // every pointer in the description it returns belongs to `reader`, which outlives the reads, and each
    // union is read by the version or parameter type it carries.
    unsafe {
        let mut reader = None::<ID3D12VersionedRootSignatureDeserializer>;
        D3D12CreateVersionedRootSignatureDeserializer(
            bytes.as_ptr().cast(),
            bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut reader).cast(),
        )?;
        let reader = reader.ok_or(E_POINTER)?;
        let mut desc = *reader.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1)?;
        let source = desc.Anonymous.Desc_1_1;
        if source.NumParameters as usize != signature.params.len()
            || (source.NumParameters != 0 && source.pParameters.is_null())
        {
            return Err(E_INVALIDARG.into());
        }
        let mut parameters = if source.NumParameters == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(source.pParameters, signature.params.len()).to_vec()
        };
        let mut stored = vec![Vec::new(); signature.params.len()];
        let mut lengths = vec![0u32; signature.params.len()];
        let mut accessed_views = Vec::new();
        for (index, param) in signature.params.iter().enumerate() {
            let RootParamKind::Table(declared) = &param.kind else { continue };
            let additions: Vec<_> = extra.iter().filter(|binding| binding.table as usize == index).collect();
            // Root replacement invalidates arguments in every table, not
            // just the one receiving a range. Paging must reserve the
            // original tables' resident spans as well.
            let Some((mut extent, mut views)) = finite_table(declared) else {
                return Ok(TableLayout::Unsupported);
            };
            if additions.is_empty() {
                lengths[index] = extent;
                accessed_views.extend(views.into_iter().map(|range| (index, range)));
                continue;
            }
            let table = parameters[index].Anonymous.DescriptorTable;
            let guest = std::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize);
            let mut ranges = guest.to_vec();
            for binding in &additions {
                let ty = D3D12_DESCRIPTOR_RANGE_TYPE(binding.kind.cast_signed());
                let flags = guest.iter().find(|range| range.RangeType == ty).map(|range| range.Flags).unwrap_or(
                    D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                );
                ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: ty,
                    NumDescriptors: 1,
                    BaseShaderRegister: binding.register,
                    RegisterSpace: binding.space,
                    Flags: flags,
                    OffsetInDescriptorsFromTableStart: binding.slot,
                });
            }
            stored[index] = ranges;
            parameters[index].Anonymous.DescriptorTable = D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: u32::try_from(stored[index].len()).expect("a few descriptor ranges"),
                pDescriptorRanges: stored[index].as_ptr(),
            };

            for binding in &additions {
                extent = extent.max(binding.slot.saturating_add(1));
                if binding.kind < 2 {
                    views.push(binding.slot..binding.slot + 1);
                }
            }
            lengths[index] = extent;
            accessed_views.extend(views.into_iter().map(|range| (index, range)));
        }
        let index_map = if append_map {
            let slot = u32::try_from(parameters.len()).expect("a few root parameters");
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: 32766,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
            Some(IndexMapBinding { slot, scalar_word: 0, scalar_mask: 0 })
        } else {
            None
        };
        let heap_strides = strides.then_some(u32::try_from(parameters.len()).expect("a few root parameters"));
        if strides {
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 1,
                        RegisterSpace: 32766,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        }
        let loop_report = super::loop_report::append(&mut parameters, extras.report);
        desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        // Only with room left: without it the program keeps publishing every
        // writable texture in the heap, as it does without the bitmap.
        let room = native_dword_cost(&parameters).saturating_add(2) <= 64;
        let heap_writes = (extras.bitmap(signature.flags) && room)
            .then_some(u32::try_from(parameters.len()).expect("a few root parameters"));
        if heap_writes.is_some() {
            // Written by the translated program, read back after the batch:
            // a root UAV, never a guest-addressable descriptor.
            parameters.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: tuxbox_dxbc::heap_writes::REGISTER,
                        RegisterSpace: tuxbox_dxbc::heap_writes::SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
            desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(parameters.len()).expect("a few root parameters");
        }
        desc.Anonymous.Desc_1_1.pParameters = parameters.as_ptr();
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or(E_POINTER)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        let native = device.CreateRootSignature(node, bytes)?;
        super::pso_record::note_root_signature(bytes);
        Ok(TableLayout::Reflected(Arc::new(ComputeTable {
            native,
            original: original.clone(),
            layout: RootSource::new(bytes),
            lengths,
            active_tables: None,
            accessed_views,
            index_map,
            mirrors: Vec::new(),
            pixel_root: None,
            heap_strides,
            heap_writes,
            heap_stores: extras.heap_writes && heap_writes.is_some(),
            loop_report,
        })))
    }
}

/// Exclusive end of a finite descriptor table, plus the SRV and UAV spans in it.
fn finite_table(ranges: &[tuxbox_dxbc::rootsig::RootRange]) -> Option<(u32, Vec<std::ops::Range<u32>>)> {
    let mut end = 0u32;
    let mut extent = 0u32;
    let mut views = Vec::new();
    for range in ranges {
        if range.num == u32::MAX {
            return None;
        }
        let start = if range.offset_in_table == u32::MAX { end } else { range.offset_in_table };
        let next = start.checked_add(range.num)?;
        end = next;
        extent = extent.max(next);
        if range.range_type < 2 {
            views.push(start..next);
        }
    }
    Some((extent, views))
}

pub(super) fn capture_stage_root(stage: &[u8], root: &RootSource) {
    use std::{io::Write, path::PathBuf, sync::LazyLock};
    static ROOTS: LazyLock<Option<PathBuf>> =
        LazyLock::new(|| std::env::var_os("TUXBOX_CAPTURE_RASTER_ROOTS").map(Into::into));
    static INPUTS: LazyLock<Option<PathBuf>> =
        LazyLock::new(|| std::env::var_os("TUXBOX_CAPTURE_SHADER_INPUTS").map(Into::into));
    if ROOTS.is_none() && INPUTS.is_none() {
        return;
    }
    let Some(shader) = super::shader_cache::source_digest(stage) else {
        return;
    };
    let write = |path: PathBuf, data: &[u8]| {
        if let Ok(mut file) = std::fs::File::create_new(&path)
            && file.write_all(data).is_err()
        {
            drop(file);
            let _ = std::fs::remove_file(path);
        }
    };
    if let Some(directory) = ROOTS.as_ref()
        && let Some(signature) = super::shader_cache::source_digest(root.payload())
    {
        write(directory.join(format!("{shader}-{signature}.rootsig")), root.serialized());
    }
    if let Some(directory) = INPUTS.as_ref() {
        write(directory.join(format!("{shader}.dxbc")), stage);
    }
}

#[cfg(test)]
#[path = "../tests/device/compute_table.rs"]
mod tests;
