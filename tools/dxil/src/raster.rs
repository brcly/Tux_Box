//! Raster signatures, pipeline validation state and DXIL entry metadata.
//! Element IDs address semantics. Register and column address packed components.
use crate::container::{self, Kind};
use crate::module::{Constant, FunctionId, MdId, Metadata, Module, Type, Value};

/// One input or output element, using D3D signature and DXIL semantic codes.
pub struct Element {
    /// Semantic spelling in ISG1/OSG1.
    pub name: String,
    /// Semantic index.
    pub index: u32,
    /// D3D system value.
    pub system: u32,
    /// DXIL semantic kind.
    pub semantic: u8,
    /// D3D register component type (uint, sint or float).
    pub component: u8,
    /// Physical signature register, or u8::MAX for an unallocated system output.
    pub register: u8,
    /// First component within the register.
    pub first: u8,
    /// Number of components.
    pub columns: u8,
    /// DXIL interpolation mode.
    pub interpolation: u8,
    /// Mask of components actually loaded or stored.
    pub used: u8,
}

impl Element {
    /// A depth or stencil export has a signature ID but occupies no component of a color register.
    #[must_use]
    pub fn allocated(&self) -> bool {
        self.register != u8::MAX
    }

    /// Ordinary and conservative pixel depth outputs all use MRTZ.X.
    #[must_use]
    pub fn is_depth(&self) -> bool {
        matches!(self.semantic, 17..=19)
    }

    fn signature_register(&self) -> u32 {
        if self.allocated() { u32::from(self.register) } else { u32::MAX }
    }
}

/// Geometry stream-zero launch state, shared by PSV and entry metadata.
#[derive(Clone, Copy)]
pub struct Geometry {
    /// D3D input primitive.
    pub primitive: u32,
    /// D3D output topology.
    pub topology: u32,
    /// Maximum vertices emitted by one shader invocation.
    pub vertices: u16,
}

/// Triangle mesh output limits, group size and per-primitive signature.
pub struct Mesh {
    /// Maximum vertices per mesh group.
    pub vertices: u16,
    /// Maximum primitives per mesh group.
    pub primitives: u16,
    /// Workgroup dimensions.
    pub threads: [u32; 3],
    /// Bytes of thread-group shared memory used by the host shader.
    pub shared_bytes: u32,
    /// Per-primitive outputs in declaration order.
    pub outputs: Vec<Element>,
}

/// Signatures in register order and the output components each input component affects.
pub struct Raster {
    /// Vertex, geometry, mesh or pixel.
    pub stage: Kind,
    /// Launch state for a geometry shader.
    pub geometry: Option<Geometry>,
    /// Launch state and per-primitive outputs for a mesh shader.
    pub mesh: Option<Mesh>,
    /// Force depth and stencil tests before the pixel shader runs.
    pub early_depth: bool,
    /// Elements in declaration order.
    pub inputs: Vec<Element>,
    /// Elements in declaration order.
    pub outputs: Vec<Element>,
    /// Physical output components affected by each physical input component.
    pub dependencies: Vec<u128>,
}

fn word(buf: &mut Vec<u8>, n: u32) {
    buf.extend(n.to_le_bytes());
}

pub(crate) fn packed_names(elements: &[Element]) -> bool {
    elements.iter().enumerate().any(|(i, e)| {
        e.semantic == 0 && elements[..i].iter().any(|other| e.register == other.register && e.name == other.name)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValidatorVersion {
    V1_6,
    V1_9,
}

impl ValidatorVersion {
    fn raster(stage: Kind, inputs: &[Element], features: u64) -> Self {
        // In 1.6 each user row owns its name, giving packed records distinct
        // sort keys on both hosts. LOD clamps need the newer feature accounting:
        // validators before 1.8 do not recognize their TiledResources requirement.
        const TILED_RESOURCES: u64 = 1 << 8;
        if stage == Kind::Pixel && features & TILED_RESOURCES == 0 && packed_names(inputs) {
            Self::V1_6
        } else {
            Self::V1_9
        }
    }
}

fn name_offset(table: &mut Vec<u8>, e: &Element, version: ValidatorVersion) -> u32 {
    // The 1.6 format owns a separate string for each user-defined element.
    // DXC's DxilProgramSignatureWriter shares canonical system names in both formats.
    if version == ValidatorVersion::V1_9 || e.semantic != 0 {
        let mut offset = 0;
        for entry in table.split_inclusive(|&b| b == 0) {
            if entry.strip_suffix(&[0]) == Some(e.name.as_bytes()) {
                return offset;
            }
            offset += entry.len() as u32;
        }
    }
    let offset = table.len() as u32;
    table.extend(e.name.bytes());
    table.push(0);
    offset
}

fn signature(elements: &[Element], output: bool, version: ValidatorVersion) -> Vec<u8> {
    let count = elements.len() as u32;
    let mut buf = Vec::new();
    word(&mut buf, count);
    word(&mut buf, 8);
    let mut names = Vec::new();
    // DXIL records sort by stream (always zero here), register, then string-table offset.
    let mut ordered: Vec<_> = elements.iter().map(|e| (e, name_offset(&mut names, e, version))).collect();
    ordered.sort_by_key(|(e, offset)| (e.register, *offset));
    for (e, name) in ordered {
        for n in [0, 8 + 32 * count + name, e.index, e.system, u32::from(e.component), e.signature_register()] {
            word(&mut buf, n);
        }
        let used = e.used << e.first;
        buf.extend([((1 << e.columns) - 1) << e.first, if output { !used & 15 } else { used }, 0, 0]);
        word(&mut buf, 0);
    }
    buf.extend(names);
    if version == ValidatorVersion::V1_9 {
        buf.resize(buf.len().next_multiple_of(4), 0);
    }
    buf
}

/// Number of physical scalars up to and including the last occupied component.
#[must_use]
pub fn scalar_count(elements: &[Element]) -> usize {
    elements
        .iter()
        .filter(|e| e.allocated())
        .map(|e| usize::from(e.register * 4 + e.first + e.columns))
        .max()
        .unwrap_or(0)
}

impl Raster {
    fn primitive_outputs(&self) -> &[Element] {
        self.mesh.as_ref().map_or(&[], |mesh| mesh.outputs.as_slice())
    }

    // Each input scalar owns a little-endian mask spanning all output scalars.
    // PSV pads the input rows to four components. ViewID stops at the last scalar.
    fn dependency_words(&self, inputs: usize) -> impl Iterator<Item = u32> + '_ {
        let width = scalar_count(&self.outputs).div_ceil(32);
        (0..inputs).flat_map(move |i| {
            let mask = self.dependencies.get(i).copied().unwrap_or(0);
            (0..width).map(move |word| ((mask >> (32 * word)) & u128::from(u32::MAX)) as u32)
        })
    }

    /// The PSV runtime info followed by strings, indices, elements
    /// and one padded dependency table for stream zero.
    fn psv(&self, bindings: &[container::Binding], version: ValidatorVersion) -> Vec<u8> {
        let info_bytes = if version == ValidatorVersion::V1_6 { 48 } else { 52 };
        let mut data = vec![0; 4 + info_bytes];
        data[0] = info_bytes as u8;
        data[4] = u8::from(self.outputs.iter().any(|e| match self.stage {
            Kind::Vertex => e.semantic == 3,
            Kind::Pixel => e.is_depth(),
            Kind::Compute | Kind::Mesh | Kind::Geometry => false,
        }));
        if let Some(g) = self.geometry {
            data[4..8].copy_from_slice(&g.primitive.to_le_bytes());
            data[8..12].copy_from_slice(&g.topology.to_le_bytes());
            data[12] = 1; // Stream mask.
            data[16] = u8::from(self.outputs.iter().any(|e| e.semantic == 3));
            data[30..32].copy_from_slice(&g.vertices.to_le_bytes());
        }
        if let Some(mesh) = &self.mesh {
            data[4..8].copy_from_slice(&mesh.shared_bytes.to_le_bytes());
            data[16..18].copy_from_slice(&mesh.vertices.to_le_bytes());
            data[18..20].copy_from_slice(&mesh.primitives.to_le_bytes());
            data[30] = scalar_count(&mesh.outputs).div_ceil(4) as u8;
            data[31] = 2; // Triangle topology.
            data[34] = mesh.outputs.len() as u8;
            for (field, size) in data[40..52].chunks_exact_mut(4).zip(mesh.threads) {
                field.copy_from_slice(&size.to_le_bytes());
            }
        }
        data[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        data[28] = self.stage as u8;
        data[32] = self.inputs.len() as u8;
        data[33] = self.outputs.len() as u8;
        data[35] = scalar_count(&self.inputs).div_ceil(4) as u8;
        data[36] = scalar_count(&self.outputs).div_ceil(4) as u8;
        let mut names = vec![0];
        let mut indices = Vec::new();
        let mut records = Vec::new();
        for elements in [self.inputs.as_slice(), self.outputs.as_slice(), self.primitive_outputs()] {
            for e in elements {
                let at = if e.semantic == 0 { name_offset(&mut names, e, version) } else { 0 };
                let index = indices.iter().position(|i| *i == e.index).unwrap_or_else(|| {
                    indices.push(e.index);
                    indices.len() - 1
                });
                word(&mut records, at);
                word(&mut records, index as u32);
                records.extend([
                    1,
                    if e.allocated() { e.register } else { 0 },
                    if e.allocated() { 0x40 | (e.first << 4) | e.columns } else { e.columns },
                    e.semantic,
                    e.component,
                    e.interpolation,
                    0,
                    0,
                ]);
            }
        }
        if version == ValidatorVersion::V1_9 {
            data[52..56].copy_from_slice(&(names.len() as u32).to_le_bytes());
            names.extend(b"main\0");
        }
        names.resize(names.len().next_multiple_of(4), 0);
        container::write_bindings(&mut data, bindings);
        word(&mut data, names.len() as u32);
        data.extend(names);
        word(&mut data, indices.len() as u32);
        for index in indices {
            word(&mut data, index);
        }
        if !records.is_empty() {
            word(&mut data, 16);
            data.extend(records);
        }
        if !self.outputs.is_empty() {
            for mask in self.dependency_words(scalar_count(&self.inputs).next_multiple_of(4)) {
                word(&mut data, mask);
            }
        }
        data
    }

    /// Write the entry metadata and wrap the module in a graphics container.
    pub fn finish(
        mut self,
        mut m: Module,
        main: FunctionId,
        shader_flags: u64,
        features: u64,
        resources: Option<MdId>,
        bindings: &[container::Binding],
    ) -> Vec<u8> {
        if self.stage == Kind::Pixel {
            m.prune_pixel_inputs(main, &mut self.inputs);
        }
        let version = ValidatorVersion::raster(self.stage, &self.inputs, features);
        let void = m.ty(Type::Void);
        let int = m.ty(Type::Int(32));
        let byte = m.ty(Type::Int(8));
        let fun = m.ty(Type::Function(void, vec![]));
        let ptr = m.ty(Type::Pointer(fun, 0));
        let number = |m: &mut Module, n: u32, small: bool| {
            let ty = if small { byte } else { int };
            let c = m.constant(Constant::Int(ty, i64::from(n)));
            m.metadata(Metadata::Value(ty, Value::Constant(c)))
        };
        let one = number(&mut m, 1, false);
        let six = number(&mut m, 6, false);
        let nine = number(&mut m, 9, false);
        let name = match self.stage {
            Kind::Vertex => "vs",
            Kind::Pixel => "ps",
            Kind::Geometry => "gs",
            Kind::Mesh => "ms",
            Kind::Compute => unreachable!("raster stage"),
        };
        let profile = m.metadata(Metadata::String(name.into()));
        for (name, items) in [
            ("dx.version", vec![one, six]),
            ("dx.valver", vec![one, if version == ValidatorVersion::V1_6 { six } else { nine }]),
            ("dx.shaderModel", vec![profile, six, six]),
        ] {
            let node = m.metadata(Metadata::Node(items.into_iter().map(Some).collect()));
            m.named_metadata(name, vec![node]);
        }
        let mut lists = Vec::new();
        for elements in [self.inputs.as_slice(), self.outputs.as_slice(), self.primitive_outputs()] {
            let mut list = Vec::new();
            for (row, e) in (0..).zip(elements) {
                let name = m.metadata(Metadata::String(e.name.clone()));
                let index = number(&mut m, e.index, false);
                let indices = m.metadata(Metadata::Node(vec![Some(index)]));
                let row = number(&mut m, row, false);
                let component = number(
                    &mut m,
                    match (e.semantic, e.component) {
                        (30, _) => 1, // SV_CullPrimitive is an i1 signature element.
                        (_, 1) => 5,
                        (_, 2) => 4,
                        _ => 9,
                    },
                    true,
                );
                let semantic = number(&mut m, u32::from(e.semantic), true);
                let mode = number(&mut m, u32::from(e.interpolation), true);
                let cols = number(&mut m, u32::from(e.columns), true);
                let col = number(&mut m, if e.allocated() { u32::from(e.first) } else { 255 }, true);
                let register = number(&mut m, e.signature_register(), false);
                let usage = (e.used != 0).then(|| {
                    let tag = number(&mut m, 3, false);
                    let mask = number(&mut m, u32::from(e.used), false);
                    m.metadata(Metadata::Node(vec![Some(tag), Some(mask)]))
                });
                let mut fields: Vec<Option<MdId>> =
                    [row, name, component, semantic, indices, mode, one, cols, register, col]
                        .into_iter()
                        .map(Some)
                        .collect();
                fields.push(usage);
                list.push(Some(m.metadata(Metadata::Node(fields))));
            }
            lists.push((!list.is_empty()).then(|| m.metadata(Metadata::Node(list))));
        }
        let sig = m.metadata(Metadata::Node(lists));
        let function = m.metadata(Metadata::Value(ptr, Value::Function(main)));
        let name = m.metadata(Metadata::String("main".into()));
        let stencil = self.outputs.iter().any(|e| e.semantic == 20);
        let barycentrics = self.inputs.iter().any(|e| e.semantic == 28);
        let vertex_uav = self.stage == Kind::Vertex && bindings.iter().any(|b| (6..=8).contains(&b.class));
        let shader_flags = shader_flags
            | (u64::from(vertex_uav) << 16)
            | (u64::from(barycentrics) << 22)
            | (u64::from(self.early_depth) << 3)
            | (u64::from(stencil) << 11);
        let features =
            features | (u64::from(vertex_uav) << 2) | (u64::from(barycentrics) << 17) | (u64::from(stencil) << 9);
        let mut properties = Vec::new();
        if shader_flags != 0 {
            // DXIL shader flags (property tag 0), ForceEarlyDepthStencil at bit 3.
            let tag = number(&mut m, 0, false);
            let long = m.ty(Type::Int(64));
            let flags = m.constant(Constant::Int(long, shader_flags.cast_signed()));
            let value = m.metadata(Metadata::Value(long, Value::Constant(flags)));
            properties.extend([Some(tag), Some(value)]);
        }
        if let Some(g) = self.geometry {
            let values = [g.primitive, u32::from(g.vertices), 1, g.topology, 1].map(|v| Some(number(&mut m, v, false)));
            let state = m.metadata(Metadata::Node(values.to_vec()));
            properties.extend([Some(one), Some(state)]);
        }
        if let Some(mesh) = &self.mesh {
            let threads = mesh.threads.map(|v| Some(number(&mut m, v, false)));
            let threads = m.metadata(Metadata::Node(threads.to_vec()));
            let mut state = vec![Some(threads)];
            state.extend(
                [u32::from(mesh.vertices), u32::from(mesh.primitives), 2, 0].map(|v| Some(number(&mut m, v, false))),
            );
            let state = m.metadata(Metadata::Node(state));
            properties.extend([Some(nine), Some(state)]);
        }
        let properties = (!properties.is_empty()).then(|| m.metadata(Metadata::Node(properties)));
        let entry = m.metadata(Metadata::Node(vec![Some(function), Some(name), Some(sig), resources, properties]));
        if let Some(md) = resources {
            m.named_metadata("dx.resources", vec![md]);
        }
        m.named_metadata("dx.entryPoints", vec![entry]);
        let mut view = vec![scalar_count(&self.inputs) as u32, scalar_count(&self.outputs) as u32];
        if !self.outputs.is_empty() {
            view.extend(self.dependency_words(scalar_count(&self.inputs)));
        }
        if self.geometry.is_some() {
            view.extend([0; 3]); // No outputs on streams one through three.
        }
        if self.mesh.is_some() {
            view.push(scalar_count(self.primitive_outputs()) as u32);
        }
        let arr = m.ty(Type::Array(view.len() as u64, int));
        let words = view.into_iter().map(|w| m.constant(Constant::Int(int, i64::from(w)))).collect();
        let c = m.constant(Constant::Aggregate(arr, words));
        let value = m.metadata(Metadata::Value(arr, Value::Constant(c)));
        let state = m.metadata(Metadata::Node(vec![Some(value)]));
        m.named_metadata("dx.viewIdState", vec![state]);
        m.drop_unused_declarations();
        let bitcode = m.bitcode();
        let mut parts = vec![
            container::part(b"SFI0", &features.to_le_bytes()),
            container::part(b"ISG1", &signature(&self.inputs, false, version)),
            container::part(b"OSG1", &signature(&self.outputs, true, version)),
        ];
        if !self.primitive_outputs().is_empty() {
            parts.push(container::part(b"PSG1", &signature(self.primitive_outputs(), true, version)));
        }
        parts.push(container::part(b"PSV0", &self.psv(bindings, version)));
        parts.push(container::part(b"DXIL", &container::dxil(self.stage, (6, 6), (1, 6), &bitcode)));
        container::assemble(&parts)
    }
}

#[cfg(test)]
#[path = "tests/raster.rs"]
mod tests;
