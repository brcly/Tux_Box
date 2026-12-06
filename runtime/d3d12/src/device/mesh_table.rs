//! Use the FSSM layout at the same root parameter indices the title binds.
use super::{
    compute::RootSource,
    compute_table::{ComputeTable, IndexMapBinding},
    shader_cache::{self, MeshRoot},
};
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};
use tuxbox_dxbc::{
    mesh_table::{MeshLayout, shader_resources},
    rootsig::{RootParamKind, RootRange, RootSig, parse_rts0},
};
use windows::Win32::{
    Foundation::{E_INVALIDARG, E_NOTIMPL, E_POINTER},
    Graphics::Direct3D12::*,
};
use windows::core::{Interface, Result};

/// The table of a mesh pipeline. It carries the resource index map only where
/// every stage can read it. A stage translated on the title's root would use
/// the title's heap indices as slots of the smaller visible heap, so without
/// those translations the pipeline keeps the table it has without the map, or
/// none, and its draws are left out.
///
/// A mesh or amplification stage that reads a heap buffer by element is refused
/// on the root with the map alone: it needs each slot's buffer stride. The
/// table then carries the heap's stride table too, where every stage has a
/// translation on that root.
pub(super) fn chosen(
    device: &ID3D12Device,
    original: &RootSource,
    amplification: Option<&[u8]>,
    mesh: &[u8],
    pixel: Option<&[u8]>,
    node: u32,
) -> Result<Option<Arc<ComputeTable>>> {
    let Some(table) = reflected(device, original, mesh, pixel, node, &[], MeshRoot::Mapped)? else { return Ok(None) };
    if table.index_map.is_none() {
        return Ok(Some(table));
    }
    let stages = [
        (Some(mesh), shader_cache::Stage::Mesh, "mesh"),
        (amplification, shader_cache::Stage::Amplification, "amplification"),
    ];
    // The first stage with no translation that reads what `table` holds.
    let unread = |table: &ComputeTable| {
        let root = shader_cache::MeshStageRoot::Reflected(table.layout.payload());
        stages
            .iter()
            .find(|(code, stage, _)| code.is_some_and(|code| shader_cache::mesh_stage(code, *stage, root).is_err()))
            .map(|(_, _, name)| *name)
            .or_else(|| {
                pixel
                    .is_some_and(|pixel| !pixel_reads_map(device, original, mesh, pixel, node, table))
                    .then_some("pixel")
            })
    };
    let Some(mut stage) = unread(&table) else { return Ok(Some(table)) };
    if stages.iter().any(|(code, _, _)| {
        code.is_some_and(|code| shader_cache::mesh_refused_for_strides(code, table.layout.payload()))
    }) && let Some(strided) = reflected(device, original, mesh, pixel, node, &[], MeshRoot::Strided)?
        && strided.heap_strides.is_some()
    {
        match unread(&strided) {
            None => return Ok(Some(strided)),
            Some(other) => stage = other,
        }
    }
    static REFUSED: AtomicU32 = AtomicU32::new(0);
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 64 || n.is_power_of_two() {
        let digest = shader_cache::source_digest(mesh).unwrap_or_default();
        crate::diagnostics::log(&format!(
            "mesh pipeline MS {}: its {stage} stage has no translation with the resource index map, so its root \
             gets none (#{n})",
            digest.get(..16).unwrap_or("unknown")
        ));
    }
    reflected(device, original, mesh, pixel, node, &[], MeshRoot::Title)
}

/// What `table` holds beyond the title's parameters.
pub(super) fn root_gains(table: &ComputeTable) -> MeshRoot {
    match (table.index_map, table.heap_strides) {
        (Some(_), Some(_)) => MeshRoot::Strided,
        (Some(_), None) => MeshRoot::Mapped,
        (None, _) => MeshRoot::Title,
    }
}

/// Whether the pixel stage has a translation on a root that holds the map. A
/// program that is not the console's is bound as it is.
fn pixel_reads_map(
    device: &ID3D12Device,
    original: &RootSource,
    mesh: &[u8],
    pixel: &[u8],
    node: u32,
    table: &ComputeTable,
) -> bool {
    if !shader_cache::is_console_stage(pixel, shader_cache::Stage::Pixel) {
        return true;
    }
    pixel_variant(pixel, table).is_some() || with_samplers(device, original, mesh, pixel, node, table).is_some()
}

fn pixel_variant(pixel: &[u8], table: &ComputeTable) -> Option<Vec<u8>> {
    let variant = shader_cache::raster_with_root(pixel, table.pixel_root.as_ref()?.payload())?;
    shader_cache::prepared(&variant).is_some().then_some(variant)
}

/// The table built again with the sampler states the pixel program needs and
/// the title's root does not hold, and the pixel program's request on it.
pub(super) fn with_samplers(
    device: &ID3D12Device,
    original: &RootSource,
    mesh: &[u8],
    pixel: &[u8],
    node: u32,
    table: &ComputeTable,
) -> Option<(Arc<ComputeTable>, Vec<u8>)> {
    let signature = parse_rts0(table.pixel_root.as_ref().unwrap_or(original).payload()).ok()?;
    let samplers = if signature.static_samplers.is_empty() {
        super::compute_table::rootless_pixel_samplers(pixel)
    } else {
        tuxbox_dxbc::inline_sampler::unmatched(pixel, 0, &signature)
    }?;
    let gains = root_gains(table);
    let extended = reflected(device, original, mesh, Some(pixel), node, &samplers, gains).ok()??;
    let variant = pixel_variant(pixel, &extended)?;
    (root_gains(&extended) == gains).then_some((extended, variant))
}

/// `samplers` are static samplers to append to both the host root and the root
/// the pixel program is translated against (see `inline_sampler::unmatched`).
pub(super) fn reflected(
    device: &ID3D12Device,
    original: &RootSource,
    mesh: &[u8],
    pixel: Option<&[u8]>,
    node: u32,
    samplers: &[[u32; 13]],
    gains: MeshRoot,
) -> Result<Option<Arc<ComputeTable>>> {
    let Ok(root) = parse_rts0(original.payload()) else {
        return Ok(None);
    };
    let Some(layout) = MeshLayout::from_shader(mesh, &root) else {
        return Ok(None);
    };
    // A direct-indexed root always needs a reflected table: it is what the
    // draw binds the resource heap index map through. A program whose tables
    // need no rewriting still gets one, carrying only the index map. `gains`
    // is `Title` where a stage could not read the map (`chosen`).
    let direct = original.direct_resources && gains != MeshRoot::Title;
    // The pixel program carries its own table layout too. Where it differs
    // from what the title's root declares, the declaration is wrong for that
    // program: the console never reads it, the desktop does. Only tables
    // visible to every stage are taken: ProjectScarlett shows no other case.
    let pixel_tables: Vec<(usize, Vec<RootRange>)> = pixel
        .and_then(|pixel| MeshLayout::from_pixel_shader(pixel, &root))
        .into_iter()
        .flat_map(|layout| layout.replacements)
        .filter_map(|(index, change)| match change {
            RootParamKind::Table(ranges) if root.params[index].visibility == 0 => Some((index, ranges)),
            RootParamKind::Table(_) | RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. } => None,
        })
        .collect();
    if layout.replacements.is_empty() && pixel_tables.is_empty() && !direct {
        return Ok(None);
    }
    let mesh_rewritten: Vec<usize> = layout.replacements.keys().copied().collect();
    let mut lengths = vec![0; root.params.len()];
    let mut accessed_views = Vec::new();
    for ((_, offset), binding) in &layout.tables {
        let slot = offset / 32;
        let end = slot + 1;
        lengths[binding.parameter] = lengths[binding.parameter].max(end);
        if binding.kind != 2 {
            accessed_views.push((binding.parameter, slot..end));
        }
    }
    // Guest tables the pixel stage reads but the mesh layout rewrote. Each gets
    // an appended pixel-only copy of its original ranges (see `mirrors`).
    let mut mirrored = Vec::new();
    if let Some(pixel) = pixel {
        collect_pixel_accesses(&root, &layout, pixel, &mut lengths, &mut accessed_views, &mut mirrored)?;
    }
    // The pixel stage is translated against the guest root, so it can read any
    // register of a pixel-visible table, not only the ones its guest resource
    // list names. Mirror every pixel-visible table the mesh layout rewrote.
    if pixel.is_some() {
        for (index, param) in root.params.iter().enumerate() {
            let RootParamKind::Table(ranges) = &param.kind else { continue };
            if !layout.replacements.contains_key(&index)
                || !matches!(param.visibility, 0 | 5)
                || mirrored.contains(&index)
            {
                continue;
            }
            mirrored.push(index);
            let target = root.params.len() + mirrored.len() - 1;
            if lengths.len() <= target {
                lengths.resize(target + 1, 0);
            }
            let mut next = 0u64;
            for range in ranges {
                let start = if range.offset_in_table == u32::MAX { next } else { u64::from(range.offset_in_table) };
                next = start + u64::from(range.num);
                let (Ok(start), Ok(end)) = (u32::try_from(start), u32::try_from(next)) else { continue };
                lengths[target] = lengths[target].max(end);
                if matches!(range.range_type, 0 | 1) {
                    accessed_views.push((target, start..end));
                }
            }
        }
    }
    // Such a table gets a pixel-only copy laid out as the pixel program reads it.
    for (guest, ranges) in &pixel_tables {
        if !mirrored.contains(guest) {
            mirrored.push(*guest);
        }
        let position = mirrored.iter().position(|index| index == guest).unwrap_or_default();
        let target = root.params.len() + position;
        if lengths.len() <= target {
            lengths.resize(target + 1, 0);
        }
        for range in ranges {
            let end = range.offset_in_table + 1;
            lengths[target] = lengths[target].max(end);
            if range.range_type != 2 {
                accessed_views.push((target, range.offset_in_table..end));
            }
        }
    }
    let bytes = original.serialized();
    // SAFETY: the deserializer owns the source pointers throughout serialization.
    // Replacement tables stay live until the serialized native root is built.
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
        if source.NumParameters as usize != root.params.len() || source.pParameters.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let mut params = std::slice::from_raw_parts(source.pParameters, root.params.len()).to_vec();
        let originals = params.clone();
        let mut statics = if source.NumStaticSamplers == 0 {
            Vec::new()
        } else {
            if source.pStaticSamplers.is_null() {
                return Err(E_INVALIDARG.into());
            }
            std::slice::from_raw_parts(source.pStaticSamplers, source.NumStaticSamplers as usize).to_vec()
        };
        statics.extend(samplers.iter().copied().map(super::compute_table::static_sampler));
        desc.Anonymous.Desc_1_1.NumStaticSamplers = u32::try_from(statics.len()).expect("a short list");
        desc.Anonymous.Desc_1_1.pStaticSamplers = statics.as_ptr();
        let mut range_storage = vec![Vec::new(); params.len()];
        for (index, change) in layout.replacements {
            let parameter = &mut params[index];
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
            match change {
                RootParamKind::Table(ranges) => {
                    let table = parameter.Anonymous.DescriptorTable;
                    if table.NumDescriptorRanges == 0 || table.pDescriptorRanges.is_null() {
                        return Err(E_INVALIDARG.into());
                    }
                    let old = std::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize);
                    let storage = &mut range_storage[index];
                    for range in ranges {
                        let kind = D3D12_DESCRIPTOR_RANGE_TYPE(range.range_type.cast_signed());
                        let mut equivalents = old.iter().filter(|r| r.RangeType == kind);
                        let flags = equivalents.next().map(|r| r.Flags).unwrap_or(
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        );
                        if equivalents.any(|r| r.Flags != flags) {
                            return Err(E_NOTIMPL.into());
                        }
                        storage.push(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: kind,
                            NumDescriptors: 1,
                            BaseShaderRegister: range.base_register,
                            RegisterSpace: range.space,
                            Flags: flags,
                            OffsetInDescriptorsFromTableStart: range.offset_in_table,
                        });
                    }
                    parameter.Anonymous.DescriptorTable = D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: u32::try_from(storage.len()).expect("a short list"),
                        pDescriptorRanges: storage.as_ptr(),
                    };
                }
                RootParamKind::Descriptor { register, space, .. } => {
                    parameter.Anonymous.Descriptor.ShaderRegister = register;
                    parameter.Anonymous.Descriptor.RegisterSpace = space;
                }
                RootParamKind::Constants { register, space, .. } => {
                    parameter.Anonymous.Constants.ShaderRegister = register;
                    parameter.Anonymous.Constants.RegisterSpace = space;
                }
            }
        }
        // The pixel program's layout of each such table. Filled before any
        // pointer into it is taken.
        let mut pixel_storage: Vec<(usize, Vec<D3D12_DESCRIPTOR_RANGE1>)> = Vec::new();
        for (guest, ranges) in &pixel_tables {
            let source = originals[*guest];
            if source.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE {
                return Err(E_INVALIDARG.into());
            }
            let table = source.Anonymous.DescriptorTable;
            let old = if table.NumDescriptorRanges == 0 || table.pDescriptorRanges.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize)
            };
            let storage = ranges
                .iter()
                .map(|range| {
                    let kind = D3D12_DESCRIPTOR_RANGE_TYPE(range.range_type.cast_signed());
                    D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: kind,
                        NumDescriptors: 1,
                        BaseShaderRegister: range.base_register,
                        RegisterSpace: range.space,
                        Flags: old.iter().find(|r| r.RangeType == kind).map(|r| r.Flags).unwrap_or(
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        ),
                        OffsetInDescriptorsFromTableStart: range.offset_in_table,
                    }
                })
                .collect();
            pixel_storage.push((*guest, storage));
        }
        let pixel_table = |guest: usize| {
            pixel_storage.iter().find(|(index, _)| *index == guest).map(|(_, ranges)| D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: u32::try_from(ranges.len()).expect("a short list"),
                pDescriptorRanges: ranges.as_ptr(),
            })
        };
        // A table only the pixel program reads differently stays as the title
        // declares it, for the mesh stage: the pixel stage has its own copy.
        for (guest, _) in &pixel_storage {
            if !mesh_rewritten.contains(guest) {
                params[*guest].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
            }
        }
        let mut mirrors = Vec::new();
        for &guest in &mirrored {
            let mut copy = originals[guest];
            if copy.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE {
                return Err(E_NOTIMPL.into());
            }
            copy.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            if let Some(table) = pixel_table(guest) {
                copy.Anonymous.DescriptorTable = table;
            }
            mirrors.push((
                u32::try_from(params.len()).expect("a short list"),
                u32::try_from(guest).expect("a root parameter index"),
            ));
            params.push(copy);
        }
        // A direct-indexed root gets the guest-to-host index map appended,
        // exactly as the raster and compute reflected tables do: the draw binds
        // the map through this root, and the translated pixel program reads the
        // map through its own root. Without it the pipeline's draws are left out.
        // If the root has no room, no map is appended: the draw then skips as
        // before.
        let index_map_parameter = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 32766,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
        };
        let index_map_slot = direct
            .then(|| {
                let room = super::compute_table::native_dword_cost(&params).saturating_add(2) <= 64;
                room.then(|| {
                    let slot = u32::try_from(params.len()).expect("a short list");
                    params.push(index_map_parameter);
                    slot
                })
            })
            .flatten();
        let index_map = index_map_slot.map(|slot| IndexMapBinding { slot, scalar_word: 0, scalar_mask: 0 });
        // A pixel program whose image stores no table slot accounts for records
        // the heap slots it stores through, if the root has room for the bitmap.
        // Its translation reads the pixel root, so that root carries it too.
        let untraced = pixel.is_some_and(|pixel| tuxbox_dxbc::image_writes::table_image_writes(pixel).is_none());
        // With read residency, a pixel program that indexes the heap takes the
        // bitmap too, so it notes the views it reads.
        let reads = super::placement::read_residency_enabled() && index_map.is_some();
        let heap_writes = ((untraced || reads)
            && super::compute_table::native_dword_cost(&params).saturating_add(2) <= 64)
            .then_some(u32::try_from(params.len()).expect("a short list"));
        if heap_writes.is_some() {
            params.push(super::compute_table::heap_writes_parameter(D3D12_SHADER_VISIBILITY_PIXEL));
        }
        // The heap's buffer stride table, for a mesh or amplification stage
        // that reads a heap buffer by element: a root SRV beside the map, as
        // the compute and raster tables have it. The pixel program's root does
        // not hold it. Without room there is none, and `chosen` finds no
        // translation for the stage.
        let heap_strides = (gains == MeshRoot::Strided
            && index_map.is_some()
            && super::compute_table::native_dword_cost(&params).saturating_add(2) <= 64)
            .then(|| {
                let slot = u32::try_from(params.len()).expect("a short list");
                params.push(D3D12_ROOT_PARAMETER1 {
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
                slot
            });
        // The root the pixel program is translated against: the title's, with
        // those tables as the program reads them.
        let pixel_root =
            if pixel_storage.is_empty() && samplers.is_empty() && heap_writes.is_none() && index_map.is_none() {
                None
            } else {
                let mut for_pixel = originals;
                for (guest, _) in &pixel_storage {
                    if let Some(table) = pixel_table(*guest) {
                        for_pixel[*guest].Anonymous.DescriptorTable = table;
                    }
                }
                if index_map.is_some() {
                    for_pixel.push(index_map_parameter);
                }
                if heap_writes.is_some() {
                    for_pixel.push(super::compute_table::heap_writes_parameter(D3D12_SHADER_VISIBILITY_PIXEL));
                }
                let mut pixel_desc = desc;
                pixel_desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(for_pixel.len()).expect("a short list");
                pixel_desc.Anonymous.Desc_1_1.pParameters = for_pixel.as_ptr();
                let mut blob = None;
                D3D12SerializeVersionedRootSignature(&pixel_desc, &mut blob, None)?;
                let blob = blob.ok_or(E_POINTER)?;
                Some(RootSource::new(std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())))
            };
        if lengths.len() < params.len() {
            lengths.resize(params.len(), 0);
        }
        desc.Anonymous.Desc_1_1.NumParameters = u32::try_from(params.len()).expect("a short list");
        desc.Anonymous.Desc_1_1.pParameters = params.as_ptr();
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or(E_POINTER)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        Ok(Some(Arc::new(ComputeTable {
            native: device.CreateRootSignature(node, bytes)?,
            original: original.clone(),
            layout: RootSource::new(bytes),
            lengths,
            active_tables: None,
            accessed_views,
            index_map,
            mirrors,
            heap_strides,
            heap_writes,
            heap_stores: untraced && heap_writes.is_some(),
            loop_report: None,
            pixel_root,
        })))
    }
}

/// Refine pixel-only mirrors using the actual portable stage selected for the
/// driver, not the original console metadata. Unknown metadata stays conservative.
pub(super) fn refine_pixel_tables(table: &mut ComputeTable, pixel: &[u8]) {
    if table.mirrors.is_empty() || !super::shader_cache::portable_pixel(pixel) {
        return;
    }
    let Some(resources) = shader_resources(pixel) else {
        return;
    };
    let Ok(root) = parse_rts0(table.layout.payload()) else {
        return;
    };
    let Some(required) = pixel_mirror_accesses(&root, &table.mirrors, &resources) else {
        return;
    };
    if required.iter().any(|(host, _)| *host >= table.lengths.len()) {
        return;
    }
    let mut active = table
        .active_tables
        .clone()
        .unwrap_or_else(|| (0..table.lengths.len()).map(|slot| table.layout.inline_ranges(slot).to_vec()).collect());
    if active.len() != table.lengths.len() {
        return;
    }
    for (host, accesses) in required {
        table.lengths[host] = accesses.iter().map(|(_, range)| range.end).max().unwrap_or(0);
        active[host] = accesses.iter().map(|(_, range)| range.clone()).collect();
        table.accessed_views.retain(|(slot, _)| *slot != host);
        table
            .accessed_views
            .extend(accesses.into_iter().filter_map(|(kind, range)| (kind != 2).then_some((host, range))));
    }
    table.active_tables = Some(active);
}

type PixelAccesses = Vec<(usize, Vec<(u32, Range<u32>)>)>;

fn pixel_mirror_accesses(root: &RootSig, mirrors: &[(u32, u32)], resources: &[[u32; 4]]) -> Option<PixelAccesses> {
    let mut output = Vec::new();
    for &(host, _) in mirrors {
        let host = host as usize;
        let param = root.params.get(host)?;
        if !matches!(param.visibility, 0 | 5) {
            return None;
        }
        let RootParamKind::Table(ranges) = &param.kind else {
            return None;
        };
        // Validate even an unused mirror before treating it as resource-free.
        let mut next = 0u32;
        let mut offsets = Vec::new();
        for range in ranges {
            if range.range_type > 2 || range.num == u32::MAX {
                return None;
            }
            range.base_register.checked_add(range.num)?;
            let start = if range.offset_in_table == u32::MAX { next } else { range.offset_in_table };
            next = start.checked_add(range.num)?;
            offsets.push(start);
        }
        let mut accesses = Vec::new();
        for &[ty, space, low, high] in resources {
            if low > high {
                return None;
            }
            let kind = match ty {
                1 => continue, // Samplers have no resource descriptors to consume.
                2 => 2,
                3..=5 | 9 => 0,
                6..=8 => 1,
                _ => return None,
            };
            for (range, &start) in ranges.iter().zip(&offsets) {
                if range.range_type != kind || range.space != space {
                    continue;
                }
                let base = u64::from(range.base_register);
                let from = base.max(u64::from(low));
                let to = (base + u64::from(range.num)).min(u64::from(high) + 1);
                if from >= to {
                    continue;
                }
                let first = start.checked_add(u32::try_from(from - base).ok()?)?;
                let end = first.checked_add(u32::try_from(to - from).ok()?)?;
                accesses.push((kind, first..end));
            }
        }
        accesses.sort_unstable_by_key(|(kind, range)| (*kind, range.start, range.end));
        accesses.dedup();
        output.push((host, accesses));
    }
    Some(output)
}

fn collect_pixel_accesses(
    root: &RootSig,
    mesh: &MeshLayout,
    pixel: &[u8],
    lengths: &mut Vec<u32>,
    views: &mut Vec<(usize, Range<u32>)>,
    mirrored: &mut Vec<usize>,
) -> Result<()> {
    for [ty, space, low, high] in shader_resources(pixel).ok_or(E_NOTIMPL)? {
        let kind = match ty {
            1 => continue, // sampler tables and static samplers are unchanged
            2 => 2,
            3..=5 | 9 => 0,
            6..=8 => 1,
            _ => return Err(E_NOTIMPL.into()),
        };
        let last = u64::from(high) + 1;
        for (index, param) in root.params.iter().enumerate().filter(|(_, p)| matches!(p.visibility, 0 | 5)) {
            let rewritten = mesh.replacements.contains_key(&index);
            match &param.kind {
                RootParamKind::Table(ranges) => {
                    let mut next = 0;
                    for range in ranges {
                        let start =
                            if range.offset_in_table == u32::MAX { next } else { u64::from(range.offset_in_table) };
                        next = start.checked_add(u64::from(range.num)).ok_or(E_NOTIMPL)?;
                        if range.range_type != kind || range.space != space {
                            continue;
                        }
                        let base = u64::from(range.base_register);
                        let from = base.max(u64::from(low));
                        let to = (base + u64::from(range.num)).min(last);
                        if from >= to {
                            continue;
                        }
                        // A rewritten table is mesh-only; the pixel stage reads
                        // its appended original copy at `target`.
                        let target = if rewritten {
                            let position = match mirrored.iter().position(|&m| m == index) {
                                Some(position) => position,
                                None => {
                                    mirrored.push(index);
                                    mirrored.len() - 1
                                }
                            };
                            root.params.len() + position
                        } else {
                            index
                        };
                        if lengths.len() <= target {
                            lengths.resize(target + 1, 0);
                        }
                        let start = u32::try_from(start + (from - base)).map_err(|_| E_NOTIMPL)?;
                        let end = u32::try_from(to - from).ok().and_then(|n| start.checked_add(n)).ok_or(E_NOTIMPL)?;
                        lengths[target] = lengths[target].max(end);
                        if kind != 2 {
                            views.push((target, start..end));
                        }
                    }
                }
                RootParamKind::Descriptor { kind: descriptor, register, space: owner }
                    if rewritten
                        && *descriptor == 3
                        && kind == 0
                        && *owner == space
                        && (low..=high).contains(register) =>
                {
                    return Err(E_NOTIMPL.into());
                }
                RootParamKind::Constants { register, space: owner, .. }
                    if rewritten && kind == 2 && *owner == space && (low..=high).contains(register) =>
                {
                    return Err(E_NOTIMPL.into());
                }
                RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. } => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/device/mesh_table.rs"]
mod tests;
