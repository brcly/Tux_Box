//! Private host root bindings for translated Lumen inline ray queries.
use core::{fmt::Write, ops::Range};
use std::sync::{Arc, Once};
use windows::Win32::Foundation::{E_INVALIDARG, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

// A translated compute program opts into a private root ABI by declaring
// native TLAS SRVs in a space the title does not use. Two layouts exist:
// - Space 1 holds one scene at t0 for a title that binds only space 0. A hit
//   that needs face normals also declares raw t1 and t2 in that space.
// - SCENE_SPACE holds one scene per title acceleration structure. Register i
//   is the title's i-th structure, ordered by (space, register). A translation
//   declares only the scenes it reads.
// Match the DXIL actually supplied to the driver.
pub(crate) const SCENE_SPACE: u32 = 900;
const MAX_SCENES: usize = 8;
// A translated console BVH walk reads console-format nodes from raw t0 in
// BVH_SPACE (xshader `bvh_node`), and the offset of each scene among them from
// b0 when it tells scenes apart. Until the runtime writes console-format
// structures, every scene is an empty one: zeroed nodes, so a walk finds no
// root node and reports no hit.
pub(crate) const BVH_SPACE: u32 = 901;
const BVH_BYTES: u64 = 64 * 1024;
// No scene may start at offset 0, which walks test as null.
const EMPTY_SCENE: u32 = 256;
const CBV: u32 = 2;

pub(crate) struct InlineProgram {
    pub(crate) source_hash: String,
    pub(crate) triangle_geometry: bool,
    pub(crate) first_dispatch: Once,
    /// The first dispatch given console-format scenes.
    pub(crate) first_console: Once,
}

// PSVResourceBindInfo1 has six DWORDs: type, space, lower, upper, kind, flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub(crate) class: u32,
    pub(crate) space: u32,
    pub(crate) lower: u32,
    pub(crate) upper: u32,
    pub(crate) kind: u32,
}

const RAW_SRV: u32 = 4;
const KIND_RAW: u32 = 11;
const KIND_SCENE: u32 = 16;

impl Binding {
    fn scene(&self) -> bool {
        self.kind == KIND_SCENE
    }
    fn single(&self) -> bool {
        self.class == RAW_SRV && self.lower == self.upper
    }
}

fn bindings(shader: &[u8]) -> Option<Vec<Binding>> {
    let directory = tuxbox_dxbc::Dxbc::parse(shader).ok()?;
    let part = directory.chunk(b"PSV0")?;
    let psv = shader.get(part.offset..part.offset.checked_add(part.size)?)?;
    let after_runtime = psv.get(4usize.checked_add(word(psv, 0)? as usize)?..)?;
    let count = word(after_runtime, 0)? as usize;
    let stride = word(after_runtime, 4)? as usize;
    if stride < 24 {
        return None;
    }
    after_runtime
        .get(8..)?
        .get(..count.checked_mul(stride)?)?
        .chunks_exact(stride)
        .map(|r| {
            Some(Binding {
                class: word(r, 0)?,
                space: word(r, 4)?,
                lower: word(r, 8)?,
                upper: word(r, 12)?,
                kind: word(r, 16)?,
            })
        })
        .collect()
}

fn word(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

/// The private SRVs a translated program declares, and the title register
/// each scene stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) space: u32,
    /// Private scene registers in ascending order with the title's (space, register).
    pub(crate) scenes: Vec<(u32, (u32, u32))>,
    pub(crate) triangle_geometry: bool,
}

impl Layout {
    /// Root SRVs appended after the title's parameters, in this order.
    pub(crate) fn private_registers(&self) -> Vec<u32> {
        let mut registers: Vec<u32> = self.scenes.iter().map(|&(r, _)| r).collect();
        if self.triangle_geometry {
            registers.extend([1, 2]);
        }
        registers
    }
}

pub(crate) fn inline_layout(guest: &[Binding], host: &[Binding]) -> Option<Layout> {
    if host.iter().any(|r| r.space == SCENE_SPACE) {
        return scene_space_layout(guest, host);
    }
    let mut private = 0u8;
    for r in host.iter().filter(|r| r.space == 1) {
        let slot = r.lower;
        if !r.single() || !matches!((slot, r.kind), (0, KIND_SCENE) | (1 | 2, KIND_RAW)) {
            return None;
        }
        let bit = 1 << slot;
        if private & bit != 0 {
            return None;
        }
        private |= bit;
    }
    if !matches!(private, 1 | 7) {
        return None;
    }
    let mut scene = None;
    for r in guest {
        if r.space == 1 {
            return None;
        } // A space owned by the title stays title-owned.
        if r.scene() && (!r.single() || r.space != 0 || scene.replace(r.lower).is_some()) {
            return None;
        }
    }
    Some(Layout { space: 1, scenes: vec![(0, (0, scene?))], triangle_geometry: private == 7 })
}

fn scene_space_layout(guest: &[Binding], host: &[Binding]) -> Option<Layout> {
    if guest.iter().any(|r| r.space == SCENE_SPACE) {
        return None;
    }
    let mut titles: Vec<(u32, u32)> = Vec::new();
    for r in guest.iter().filter(|r| r.scene()) {
        if !r.single() {
            return None;
        }
        titles.push((r.space, r.lower));
    }
    titles.sort_unstable();
    if titles.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let mut scenes = Vec::new();
    for r in host.iter().filter(|r| r.space == SCENE_SPACE) {
        if !r.single() || !r.scene() {
            return None;
        }
        scenes.push((r.lower, *titles.get(r.lower as usize)?));
    }
    scenes.sort_unstable();
    if scenes.is_empty() || scenes.len() > MAX_SCENES || scenes.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    Some(Layout { space: SCENE_SPACE, scenes, triangle_geometry: false })
}

// Keep the guest-provided serialization for cloning a selected PSO's layout.
// The same RTS0 can be supplied in a shader or in its own serialized container.
#[derive(Clone)]
pub(crate) struct RootSource {
    bytes: Arc<[u8]>,
    payload: Range<usize>,
    pub(crate) direct_resources: bool,
    pub(crate) paged_tables: Option<Arc<[Option<u32>]>>,
    inline_ranges: Arc<[Vec<Range<u32>>]>,
    pub(crate) placed_tables: Option<Arc<[(u32, Range<u32>)]>>,
    pub(crate) cbv_tables: Option<Arc<[(u32, Range<u32>)]>>,
}

impl RootSource {
    pub(crate) fn new(bytes: &[u8]) -> Self {
        let payload = tuxbox_dxbc::Dxbc::parse(bytes)
            .ok()
            .and_then(|dxbc| {
                let part = dxbc.chunk(b"RTS0")?;
                Some(part.offset..part.offset + part.size)
            })
            .unwrap_or(0..bytes.len());
        use tuxbox_dxbc::rootsig::RootParamKind;
        let root = tuxbox_dxbc::rootsig::parse_rts0(&bytes[payload.clone()]).ok();
        let placed_tables = root.as_ref().and_then(|root| root.placed_texture_tables());
        let cbv_tables = root.as_ref().and_then(|root| root.constant_buffer_tables());
        let direct_resources = root
            .as_ref()
            .is_some_and(|root| root.flags & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED.0 as u32 != 0);
        let inline_ranges = root
            .as_ref()
            .map(|signature| {
                signature
                    .params
                    .iter()
                    .map(|param| {
                        let RootParamKind::Table(ranges) = &param.kind else {
                            return Vec::new();
                        };
                        let mut next = 0;
                        ranges
                            .iter()
                            .filter_map(|range| {
                                let start =
                                    if range.offset_in_table == u32::MAX { next } else { range.offset_in_table };
                                next = start.checked_add(range.num)?;
                                (range.range_type <= 2 && range.num != u32::MAX).then_some(start..next)
                            })
                            .collect()
                    })
                    .collect::<Arc<[_]>>()
            })
            .unwrap_or_default();
        let paged_tables = root.map(|root| {
            root.params
                .iter()
                .map(|param| {
                    let RootParamKind::Table(ranges) = &param.kind else { return None };
                    let mut end = 0;
                    let mut extent = 0;
                    for r in ranges {
                        if r.num == u32::MAX {
                            return None;
                        }
                        let start = if r.offset_in_table == u32::MAX { end } else { r.offset_in_table };
                        end = start.checked_add(r.num)?;
                        extent = extent.max(end);
                    }
                    Some(extent)
                })
                .collect::<Arc<[_]>>()
        });
        Self {
            direct_resources,
            paged_tables,
            inline_ranges,
            placed_tables: placed_tables.map(Arc::from),
            cbv_tables: cbv_tables.map(Arc::from),
            bytes: Arc::from(bytes),
            payload,
        }
    }

    pub(crate) fn inline_ranges(&self, slot: usize) -> &[Range<u32>] {
        self.inline_ranges.get(slot).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn matches(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.bytes, &other.bytes) || self.bytes[self.payload.clone()] == other.bytes[other.payload.clone()]
    }

    pub(super) fn payload(&self) -> &[u8] {
        &self.bytes[self.payload.clone()]
    }

    pub(super) fn serialized(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum SceneSource {
    Table { slot: u32, offset: u32 },
    RootSrv(u32),
}

/// The console BVH bindings a translated program declares in BVH_SPACE, a
/// space the title leaves alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BvhPlan {
    /// The program walks no console BVH.
    None,
    /// Raw t0 only: the console-format nodes.
    Nodes,
    /// Raw t0 and b0: the nodes and each scene's offset among them.
    NodesAndOffsets,
}

impl BvhPlan {
    /// Root SRVs and CBVs this plan appends.
    fn appended(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Nodes => 1,
            Self::NodesAndOffsets => 2,
        }
    }

    /// Whether the program declares the offsets at b0.
    fn offsets(self) -> bool {
        self == Self::NodesAndOffsets
    }
}

/// Which console BVH bindings a translation declares, or `None` when it uses
/// BVH_SPACE any other way.
pub(crate) fn bvh_bindings(guest: &[Binding], host: &[Binding]) -> Option<BvhPlan> {
    let mut private: Vec<(u32, u32, u32)> =
        host.iter().filter(|r| r.space == BVH_SPACE).map(|r| (r.class, r.lower, r.upper)).collect();
    if private.is_empty() {
        return Some(BvhPlan::None);
    }
    private.sort_unstable();
    let raw = host.iter().filter(|r| r.space == BVH_SPACE && r.class == RAW_SRV).all(|r| r.kind == KIND_RAW);
    if !raw || guest.iter().any(|r| r.space == BVH_SPACE) {
        return None;
    }
    // DXC drops a declaration the program never reads, so a walk that reaches
    // its nodes without the scene offsets declares only the nodes.
    match private.as_slice() {
        [(RAW_SRV, 0, 0)] => Some(BvhPlan::Nodes),
        [(CBV, 0, 0), (RAW_SRV, 0, 0)] => Some(BvhPlan::NodesAndOffsets),
        _ => None,
    }
}

/// The console-format node buffer of empty scenes, and their offsets when the
/// program declares them.
#[derive(Clone)]
pub(crate) struct BvhHeap {
    nodes: ID3D12Resource,
    /// Scene offsets, which only a program declaring b0 receives.
    bases: Option<ID3D12Resource>,
}

impl BvhHeap {
    fn new(device: &ID3D12Device, offsets: bool) -> Result<Self> {
        let nodes = super::blas::upload_buffer(device, BVH_BYTES)?;
        let bases = offsets.then(|| super::blas::upload_buffer(device, 256)).transpose()?;
        // SAFETY: every upload buffer is mapped whole and written within its size.
        unsafe {
            let mut at = core::ptr::null_mut();
            nodes.Map(0, None, Some(&mut at))?;
            core::ptr::write_bytes(at.cast::<u8>(), 0, usize::try_from(BVH_BYTES).expect("64-bit usize"));
            nodes.Unmap(0, None);
            if let Some(bases) = &bases {
                let mut words = [0u32; 64];
                words[..MAX_SCENES].fill(EMPTY_SCENE);
                bases.Map(0, None, Some(&mut at))?;
                core::ptr::copy_nonoverlapping(words.as_ptr(), at.cast::<u32>(), words.len());
                bases.Unmap(0, None);
            }
        }
        Ok(Self { nodes, bases })
    }

    /// Bind the nodes, and the offsets when the program declares them, at the
    /// root slots from `slot`.
    ///
    /// # Safety
    ///
    /// `list` must be open for recording.
    pub(crate) unsafe fn bind(&self, list: &ID3D12GraphicsCommandList, slot: u32) {
        // SAFETY: `list` is open (`# Safety`) and each buffer is live; the calls take addresses.
        unsafe {
            list.SetComputeRootShaderResourceView(slot, self.nodes.GetGPUVirtualAddress());
            if let Some(bases) = &self.bases {
                list.SetComputeRootConstantBufferView(slot + 1, bases.GetGPUVirtualAddress());
            }
        }
    }

    /// Whether the program declares the scene offsets, at the slot after the nodes.
    pub(crate) fn offsets(&self) -> bool {
        self.bases.is_some()
    }

    pub(crate) fn resources(&self) -> Vec<&ID3D12Resource> {
        let mut resources = vec![&self.nodes];
        resources.extend(self.bases.iter());
        resources
    }
}

#[derive(Clone)]
pub(crate) struct SceneRoot {
    pub(crate) program: Arc<InlineProgram>,
    pub(crate) native: ID3D12RootSignature,
    /// The bytes `native` was created from, which is the root this pipeline is
    /// recorded with: a replay has to hand the driver the same one.
    pub(crate) serialized: Arc<[u8]>,
    pub(crate) original: RootSource,
    /// Where each title scene is bound, in private register order.
    pub(crate) sources: Arc<[SceneSource]>,
    pub(crate) appended: u32,
    /// Console BVH bindings, after the private scene SRVs.
    pub(crate) bvh: Option<BvhHeap>,
    /// Where the title binds each scene a console walk can read, in the
    /// order of the walk's scene offsets. None for one its root does not hold.
    pub(crate) console: Arc<[Option<SceneSource>]>,
}

impl SceneRoot {
    /// The first root slot after the private scene and geometry SRVs.
    pub(crate) fn bvh_slot(&self) -> u32 {
        self.appended
            + u32::try_from(self.sources.len()).expect("a few scene sources")
            + if self.program.triangle_geometry { 2 } else { 0 }
    }
}

/// # Safety
///
/// Each parameter's table ranges must be valid, as in a description whose deserializer is still alive.
unsafe fn describe(params: &[D3D12_ROOT_PARAMETER1]) -> String {
    let mut text = String::new();
    for (i, p) in params.iter().enumerate() {
        let _ = write!(text, " p{i}(type={},vis={})", p.ParameterType.0, p.ShaderVisibility.0);
        // SAFETY: each parameter's union is read by its `ParameterType`, and its range pointers belong to the
        // description, which the caller keeps alive.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    if t.NumDescriptorRanges != 0 {
                        for r in core::slice::from_raw_parts(t.pDescriptorRanges, t.NumDescriptorRanges as usize) {
                            let _ = write!(
                                text,
                                "[type={} reg={} space={} n={} off={:#x} flags={:#x}]",
                                r.RangeType.0,
                                r.BaseShaderRegister,
                                r.RegisterSpace,
                                r.NumDescriptors,
                                r.OffsetInDescriptorsFromTableStart,
                                r.Flags.0
                            );
                        }
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    let _ =
                        write!(text, "[b{} space={} dwords={}]", c.ShaderRegister, c.RegisterSpace, c.Num32BitValues);
                }
                _ => {
                    let d = p.Anonymous.Descriptor;
                    let _ = write!(text, "[reg={} space={} flags={:#x}]", d.ShaderRegister, d.RegisterSpace, d.Flags.0);
                }
            }
        }
    }
    text
}

/// # Safety
///
/// Each parameter's table ranges must be valid, as in a description whose deserializer is still alive.
unsafe fn scene_sources(params: &[D3D12_ROOT_PARAMETER1], layout: &Layout, bvh: BvhPlan) -> Result<Vec<SceneSource>> {
    let private = layout.private_registers();
    let mut sources: Vec<Option<SceneSource>> = vec![None; layout.scenes.len()];
    let index_of = |space: u32, register: u32| layout.scenes.iter().position(|&(_, title)| title == (space, register));
    let mut place = |index: usize, source: SceneSource| -> Result<()> {
        if sources[index].replace(source).is_some() {
            return Err(E_INVALIDARG.into());
        }
        Ok(())
    };
    // Two DWORDs per root SRV or CBV.
    let mut cost = 2 * private.len() as u64 + 2 * u64::from(bvh.appended());
    for (slot, p) in (0u32..).zip(params) {
        let visible = p.ShaderVisibility == D3D12_SHADER_VISIBILITY_ALL;
        // SAFETY: each parameter's union is read by its `ParameterType`, and its range pointers belong to the
        // description, which the caller keeps alive.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    cost += 1;
                    let table = p.Anonymous.DescriptorTable;
                    if !visible || table.NumDescriptorRanges == 0 {
                        continue;
                    }
                    let ranges =
                        core::slice::from_raw_parts(table.pDescriptorRanges, table.NumDescriptorRanges as usize);
                    let mut next = 0u64;
                    for r in ranges {
                        let offset = if r.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND {
                            next
                        } else {
                            u64::from(r.OffsetInDescriptorsFromTableStart)
                        };
                        next = offset.saturating_add(u64::from(r.NumDescriptors));
                        if r.RangeType != D3D12_DESCRIPTOR_RANGE_TYPE_SRV {
                            continue;
                        }
                        let end = r.BaseShaderRegister.saturating_add(r.NumDescriptors);
                        if r.RegisterSpace == layout.space
                            && private.iter().any(|&reg| (r.BaseShaderRegister..end).contains(&reg))
                        {
                            return Err(E_INVALIDARG.into());
                        }
                        for (index, &(_, (space, register))) in layout.scenes.iter().enumerate() {
                            if r.RegisterSpace == space
                                && let Some(within) = register.checked_sub(r.BaseShaderRegister)
                                && within < r.NumDescriptors
                            {
                                let offset = u32::try_from(offset + u64::from(within)).map_err(|_| E_INVALIDARG)?;
                                place(index, SceneSource::Table { slot, offset })?;
                            }
                        }
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => cost += u64::from(p.Anonymous.Constants.Num32BitValues),
                D3D12_ROOT_PARAMETER_TYPE_CBV | D3D12_ROOT_PARAMETER_TYPE_UAV | D3D12_ROOT_PARAMETER_TYPE_SRV => {
                    cost += 2;
                    if !visible || p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_SRV {
                        continue;
                    }
                    let d = p.Anonymous.Descriptor;
                    if (d.RegisterSpace == layout.space && private.contains(&d.ShaderRegister))
                        || (bvh != BvhPlan::None && d.RegisterSpace == BVH_SPACE)
                    {
                        return Err(E_INVALIDARG.into());
                    }
                    if let Some(index) = index_of(d.RegisterSpace, d.ShaderRegister) {
                        place(index, SceneSource::RootSrv(slot))?;
                    }
                }
                _ => return Err(E_INVALIDARG.into()),
            }
        }
    }
    if cost > 64 {
        return Err(E_INVALIDARG.into());
    }
    sources.into_iter().map(|source| source.ok_or_else(|| E_INVALIDARG.into())).collect()
}

/// Where the title binds each of its scenes, in the order a console walk
/// numbers them: its raw single-register views by (space, register), as
/// xshader's `scene_index` counts them.
///
/// A program compiled against descriptor tables says itself where each view
/// lies (`tuxbox_dxbc::compute_table`): the root it runs under gives its
/// tables one loose range each. A program without that record is looked up
/// in the root's own ranges.
pub(crate) fn console_sources(source: &[u8], root: &[u8], guest: &[Binding]) -> Vec<Option<SceneSource>> {
    use tuxbox_dxbc::compute_table::ROOT_SRV;
    use tuxbox_dxbc::rootsig::RootParamKind;
    const SRV_RANGE: u32 = 0;
    const SRV_PARAMETER: u32 = 3;
    let mut titles: Vec<(u32, u32)> = guest.iter().filter(|r| r.single()).map(|r| (r.space, r.lower)).collect();
    titles.sort_unstable();
    titles.truncate(MAX_SCENES);
    let physical = tuxbox_dxbc::compute_table::bindings(source, 5);
    let signature = tuxbox_dxbc::rootsig::parse_rts0(root).ok();
    titles
        .iter()
        .map(|&(space, register)| {
            if let Some(physical) = &physical {
                return physical
                    .iter()
                    .find(|binding| (binding.space, binding.register) == (space, register))
                    .and_then(|binding| match binding.kind {
                        SRV_RANGE => Some(SceneSource::Table { slot: binding.table, offset: binding.slot }),
                        ROOT_SRV => Some(SceneSource::RootSrv(binding.table)),
                        _ => None,
                    });
            }
            signature.as_ref()?.params.iter().enumerate().find_map(|(slot, parameter)| {
                let slot = u32::try_from(slot).ok()?;
                match &parameter.kind {
                    RootParamKind::Table(ranges) => {
                        let mut next = 0u32;
                        ranges.iter().find_map(|range| {
                            let start = if range.offset_in_table == u32::MAX { next } else { range.offset_in_table };
                            next = start.saturating_add(range.num);
                            let within = register.checked_sub(range.base_register)?;
                            (range.range_type == SRV_RANGE && range.space == space && within < range.num)
                                .then(|| Some(SceneSource::Table { slot, offset: start.checked_add(within)? }))
                                .flatten()
                        })
                    }
                    RootParamKind::Descriptor { kind, register: at, space: of } => {
                        (*kind == SRV_PARAMETER && *at == register && *of == space)
                            .then_some(SceneSource::RootSrv(slot))
                    }
                    RootParamKind::Constants { .. } => None,
                }
            })
        })
        .collect()
}

// Clone the root actually supplied by the caller, appending only the private
// SRVs in its private space. Use the shader's embedded root when no root was supplied.
pub(super) fn private_root(
    device: &ID3D12Device,
    source: &[u8],
    translated: &[u8],
    explicit: Option<&RootSource>,
    host_root: Option<&RootSource>,
    node_mask: u32,
) -> Result<Option<SceneRoot>> {
    let (Some(guest), Some(host)) = (bindings(source), bindings(translated)) else {
        return Ok(None);
    };
    let Some(bvh) = bvh_bindings(&guest, &host) else {
        return Ok(None);
    };
    let layout = match inline_layout(&guest, &host) {
        Some(layout) => layout,
        // A walk over console nodes alone binds no host scene.
        None if bvh != BvhPlan::None => Layout { space: SCENE_SPACE, scenes: Vec::new(), triangle_geometry: false },
        None => return Ok(None),
    };
    let program = Arc::new(InlineProgram {
        source_hash: super::shader_cache::source_digest(source).ok_or(E_INVALIDARG)?,
        triangle_geometry: layout.triangle_geometry,
        first_dispatch: Once::new(),
        first_console: Once::new(),
    });
    let private = layout.private_registers();
    let original = explicit.cloned().unwrap_or_else(|| RootSource::new(source));
    // Extend the host root the program is bound with: the reflected table
    // layout when the title's root needed one, otherwise the title's root.
    // Bindings are still matched against the title's root.
    let base = host_root.cloned().unwrap_or_else(|| original.clone());
    let bytes = &base.bytes;
    let mut reader = None::<ID3D12VersionedRootSignatureDeserializer>;
    // The native deserializer owns and validates every pointer in the returned description.
    // SAFETY: `bytes` is a serialized root signature that outlives the call and `reader` a local it fills;
    // every pointer in the description it returns belongs to `reader`, which outlives the reads, and each
    // union is read by the version or parameter type it carries.
    unsafe {
        D3D12CreateVersionedRootSignatureDeserializer(
            bytes.as_ptr().cast(),
            bytes.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut reader).cast(),
        )?;
        let reader = reader.ok_or(E_POINTER)?;
        let original_desc = reader.GetUnconvertedRootSignatureDesc().as_ref().ok_or(E_POINTER)?;
        let mut desc = match original_desc.Version {
            D3D_ROOT_SIGNATURE_VERSION_1_0 => *reader.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1)?,
            D3D_ROOT_SIGNATURE_VERSION_1_1 | D3D_ROOT_SIGNATURE_VERSION_1_2 => *original_desc,
            _ => return Err(E_INVALIDARG.into()),
        };
        let (count, ptr, samplers, flags) = if desc.Version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
            let d = desc.Anonymous.Desc_1_2;
            (d.NumParameters, d.pParameters, d.NumStaticSamplers, d.Flags)
        } else {
            let d = desc.Anonymous.Desc_1_1;
            (d.NumParameters, d.pParameters, d.NumStaticSamplers, d.Flags)
        };
        if ptr.is_null() || count == 0 {
            return Err(E_INVALIDARG.into());
        }
        let mut params = core::slice::from_raw_parts(ptr, count as usize).to_vec();
        let binding = scene_sources(&params, &layout, bvh);
        crate::diagnostics::log_once(&Once::new(), || {
            let hash = super::shader_cache::source_digest(&bytes[base.payload.clone()]).unwrap_or_default();
            format!(
                "shader {} root {hash} v{} flags={:#x} staticSamplers={samplers} scene={binding:?}{}",
                program.source_hash,
                original_desc.Version.0,
                flags.0,
                describe(&params)
            )
        });
        let binding = binding?;
        for &register in &private {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: register,
                        RegisterSpace: layout.space,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
        }
        // Append exactly the console BVH bindings the program declares: the
        // nodes at t0 and, when it reads them, the offsets at b0.
        let bvh_parameters: &[D3D12_ROOT_PARAMETER_TYPE] = match bvh {
            BvhPlan::None => &[],
            BvhPlan::Nodes => &[D3D12_ROOT_PARAMETER_TYPE_SRV],
            BvhPlan::NodesAndOffsets => &[D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_CBV],
        };
        for &parameter in bvh_parameters {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: parameter,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: BVH_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
            });
        }
        let total = u32::try_from(params.len()).map_err(|_| E_INVALIDARG)?;
        if desc.Version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
            desc.Anonymous.Desc_1_2.NumParameters = total;
            desc.Anonymous.Desc_1_2.pParameters = params.as_ptr();
        } else {
            desc.Anonymous.Desc_1_1.NumParameters = total;
            desc.Anonymous.Desc_1_1.pParameters = params.as_ptr();
        }
        let mut serialized = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut serialized, None)?;
        let blob = serialized.ok_or(E_POINTER)?;
        let bytes = core::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
        // A walk that declares no scene offsets is given none: it needs no source.
        let console =
            if bvh.offsets() { console_sources(source, original.payload(), &guest).into() } else { Arc::from([]) };
        Ok(Some(SceneRoot {
            serialized: base.bytes.clone(),
            program,
            native: device.CreateRootSignature(node_mask, bytes)?,
            original,
            sources: binding.into(),
            appended: count,
            bvh: (bvh != BvhPlan::None).then(|| BvhHeap::new(device, bvh.offsets())).transpose()?,
            console,
        }))
    }
}

#[cfg(test)]
#[path = "../tests/device/compute_scene.rs"]
mod tests;
