//! The DXIL around a lowered program: its types, the `dx.op` functions it
//! calls, resource handles, metadata and container, in the forms DXC 1.9
//! writes for shader model 6.6.
use std::collections::HashMap;
use tuxbox_dxil::container::{self, Binding, Compute};
use tuxbox_dxil::module::{Attr, Constant, FunctionId, Instruction, MdId, Metadata, Module, Type, TypeId, Value};

/// Shader model and DXIL version of the output.
pub(in crate::hlsl) const MODEL: (u32, u32) = (6, 6);

/// The types a lowering uses.
pub(super) struct Types {
    pub(super) void: TypeId,
    pub(super) i1: TypeId,
    pub(super) i8: TypeId,
    pub(super) i32: TypeId,
    pub(super) i64: TypeId,
    pub(super) f32: TypeId,
    pub(super) handle: TypeId,
    pub(super) bind: TypeId,
    pub(super) props: TypeId,
    pub(super) ret_i32: TypeId,
    pub(super) ret_f32: TypeId,
    pub(super) cbuf_ret: TypeId,
}

/// What a resource is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Kind {
    /// A constant buffer of this many bytes.
    Constants(u32),
    /// A raw buffer the program reads.
    Raw,
    /// A raw buffer the program may write.
    RawUav,
    /// A structured buffer of `stride`-byte elements, writable when `uav`.
    Structured { uav: bool, stride: u32 },
    /// A typed buffer or texture of `count` channels of `component` (DXIL
    /// component type: 4 I32, 5 U32, 9 F32), writable when `uav`. `shape` is
    /// the DXIL resource kind: 10 a typed buffer, 1 to 7 the texture shapes.
    Typed { uav: bool, shape: u8, component: u8, count: u8 },
    /// A sampler; a comparison sampler when `comparison`.
    Sampler { comparison: bool },
    /// A ray tracing acceleration structure (an SRV of resource kind 16).
    Scene,
}

impl Kind {
    /// The resource class as `ResBind` and the metadata lists number it:
    /// 0 SRV, 1 UAV, 2 CBV.
    fn class(self) -> u8 {
        match self {
            Kind::Raw | Kind::Structured { uav: false, .. } | Kind::Typed { uav: false, .. } | Kind::Scene => 0,
            Kind::RawUav | Kind::Structured { uav: true, .. } | Kind::Typed { uav: true, .. } => 1,
            Kind::Constants(_) => 2,
            Kind::Sampler { .. } => 3,
        }
    }
}

/// A resource the program reads or writes, as its root binds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Resource {
    pub(super) kind: Kind,
    pub(super) register: u32,
    pub(super) space: u32,
}

pub(super) struct Dx {
    pub(super) m: Module,
    pub(super) t: Types,
    ops: HashMap<&'static str, FunctionId>,
    /// Resources in the order their handles were made, with the handle.
    pub(super) resources: Vec<(Resource, Value)>,
    /// Shader flags of the entry (`dx.entryPoints`) and SFI0 features.
    flags: u64,
    features: u64,
    /// Typed UAVs (register, space) that 64-bit atomics address.
    atomic64: Vec<(u32, u32)>,
}

impl Dx {
    pub(super) fn new() -> Self {
        let mut m = Module::new();
        let void = m.ty(Type::Void);
        let i1 = m.ty(Type::Int(1));
        let i8 = m.ty(Type::Int(8));
        let i32 = m.ty(Type::Int(32));
        let i64 = m.ty(Type::Int(64));
        let f32 = m.ty(Type::Float);
        let i8p = m.ty(Type::Pointer(i8, 0));
        let handle = m.ty(Type::Struct(Some("dx.types.Handle".into()), vec![i8p]));
        let bind = m.ty(Type::Struct(Some("dx.types.ResBind".into()), vec![i32, i32, i32, i8]));
        let props = m.ty(Type::Struct(Some("dx.types.ResourceProperties".into()), vec![i32, i32]));
        let ret_i32 = m.ty(Type::Struct(Some("dx.types.ResRet.i32".into()), vec![i32, i32, i32, i32, i32]));
        let cbuf_ret = m.ty(Type::Struct(Some("dx.types.CBufRet.i32".into()), vec![i32, i32, i32, i32]));
        let ret_f32 = m.ty(Type::Struct(Some("dx.types.ResRet.f32".into()), vec![f32, f32, f32, f32, i32]));
        Self {
            m,
            t: Types { void, i1, i8, i32, i64, f32, handle, bind, props, ret_i32, ret_f32, cbuf_ret },
            ops: HashMap::new(),
            resources: Vec::new(),
            flags: 0,
            features: 0,
            atomic64: Vec::new(),
        }
    }

    pub(super) fn int(&mut self, ty: TypeId, value: i64) -> Value {
        Value::Constant(self.m.constant(Constant::Int(ty, value)))
    }

    pub(super) fn i32(&mut self, value: u32) -> Value {
        let ty = self.t.i32;
        self.int(ty, i64::from(value.cast_signed()))
    }

    pub(super) fn undef(&mut self, ty: TypeId) -> Value {
        Value::Constant(self.m.constant(Constant::Undef(ty)))
    }

    /// A `dx.op` function: its name, return type, parameters after the opcode, attributes.
    pub(super) fn op(&mut self, name: &'static str, ret: TypeId, params: &[TypeId], attrs: &[Attr]) -> FunctionId {
        if let Some(&f) = self.ops.get(name) {
            return f;
        }
        let mut all = vec![self.t.i32];
        all.extend_from_slice(params);
        let ty = self.m.ty(Type::Function(ret, all));
        let f = self.m.function(name, ty, attrs);
        self.ops.insert(name, f);
        f
    }

    /// The call of `dx.op` `opcode`, its arguments after the opcode.
    pub(super) fn call(&mut self, f: FunctionId, opcode: u32, args: &[Value]) -> Instruction {
        let mut all = vec![self.i32(opcode)];
        all.extend_from_slice(args);
        Instruction::Call(f, all)
    }

    /// The call that creates the handle of `resource` from its binding.
    pub(super) fn create_call(&mut self, resource: Resource) -> Instruction {
        let (i32, i8, i1, handle, bind) = (self.t.i32, self.t.i8, self.t.i1, self.t.handle, self.t.bind);
        let create =
            self.op("dx.op.createHandleFromBinding", handle, &[bind, i32, i1], &[Attr::NoUnwind, Attr::ReadNone]);
        let reg = self.m.constant(Constant::Int(i32, i64::from(resource.register)));
        let space = self.m.constant(Constant::Int(i32, i64::from(resource.space)));
        let class = self.m.constant(Constant::Int(i8, i64::from(resource.kind.class())));
        let binding = Value::Constant(self.m.constant(Constant::Aggregate(bind, vec![reg, reg, space, class])));
        let no = self.int(i1, 0);
        self.call(create, 217, &[binding, Value::Constant(reg), no])
    }

    /// The call that gives a created handle its properties: a raw buffer is
    /// kind 11, writable with bit 12; a constant buffer kind 13 and its size.
    pub(super) fn annotate_call(&mut self, created: Value, kind: Kind) -> Instruction {
        let (i32, handle, props) = (self.t.i32, self.t.handle, self.t.props);
        let annotate = self.op("dx.op.annotateHandle", handle, &[handle, props], &[Attr::NoUnwind, Attr::ReadNone]);
        let (first, second) = match kind {
            Kind::Raw => (11, 0),
            Kind::RawUav => (11 | 1 << 12, 0),
            Kind::Constants(bytes) => (13, i64::from(bytes)),
            Kind::Structured { uav, stride } => (12 | i64::from(uav) << 12, i64::from(stride)),
            Kind::Typed { uav, shape, component, count } => {
                (i64::from(shape) | i64::from(uav) << 12, i64::from(component) | i64::from(count) << 8)
            }
            Kind::Sampler { comparison } => (14 | i64::from(comparison) << 15, 0),
            Kind::Scene => (16, 0),
        };
        let first = self.m.constant(Constant::Int(i32, first));
        let second = self.m.constant(Constant::Int(i32, second));
        let properties = Value::Constant(self.m.constant(Constant::Aggregate(props, vec![first, second])));
        self.call(annotate, 216, &[created, properties])
    }

    /// `%dx.types.fouri32`, the type of a ballot.
    pub(super) fn four_i32(&mut self) -> TypeId {
        let i32 = self.t.i32;
        self.m.ty(Type::Struct(Some("dx.types.fouri32".into()), vec![i32, i32, i32, i32]))
    }

    /// The program reads or writes raw or structured buffers: shader flag bit 4.
    pub(super) fn uses_raw_buffers(&mut self) {
        self.flags |= 0x10;
    }

    /// The program loads from a typed UAV of more than one channel: shader
    /// flag bit 13, SFI0 `TypedUAVLoadAdditionalFormats`.
    pub(super) fn loads_typed_uav(&mut self) {
        self.flags |= 0x2000;
        self.features |= 0x800;
    }

    /// Heap flags describe the calls left after dead instructions are removed.
    /// A masked store can leave only its bitmap updates, which use a bound UAV.
    pub(super) fn record_heap_use<'a>(&mut self, instructions: impl Iterator<Item = &'a Instruction>) {
        let Some(&create) = self.ops.get("dx.op.createHandleFromHeap") else { return };
        for ins in instructions {
            if let Instruction::Call(f, args) = ins
                && *f == create
                && let Value::Constant(sampler) = args[2]
            {
                if matches!(self.m.constant_of(sampler), Constant::Int(_, 1)) {
                    self.flags |= 0x8000_0000;
                    self.features |= 0x400_0000;
                } else {
                    self.flags |= 0x4000_0000;
                    self.features |= 0x200_0000;
                }
            }
        }
    }

    /// Whether the program calls wave intrinsics.
    pub(super) fn wave_ops(&self) -> bool {
        self.flags & 0x8_0000 != 0
    }

    /// A sample clamps its LOD (shader flag bit 12, SFI0 `TiledResources`).
    pub(super) fn uses_min_lod_clamp(&mut self) {
        self.flags |= 0x1000;
        self.features |= 0x100;
    }

    /// The program traces rays inline: shader flag bit 25, SFI0 `Raytracing tier 1.1`.
    pub(super) fn uses_ray_queries(&mut self) {
        self.flags |= 0x200_0000;
        self.features |= 0x10_0000;
    }

    /// The program does 64-bit integer arithmetic: shader flag bit 20, SFI0 `Int64Ops`.
    pub(super) fn uses_int64(&mut self) {
        self.flags |= 0x10_0000;
        self.features |= 0x8000;
    }

    /// 64-bit atomics address the typed UAV at `register` in `space`: its
    /// metadata tag 3, shader flag bit 27, SFI0 `AtomicInt64OnTypedResource`.
    pub(super) fn uses_typed_int64_atomics(&mut self, register: u32, space: u32) {
        if !self.atomic64.contains(&(register, space)) {
            self.atomic64.push((register, space));
        }
        self.uses_int64();
        self.flags |= 0x800_0000;
        self.features |= 0x40_0000;
    }

    /// The program does double arithmetic: shader flag bit 2, SFI0 `Doubles`.
    pub(super) fn uses_doubles(&mut self) {
        self.flags |= 0x4;
        self.features |= 0x1;
    }

    /// The program calls wave intrinsics: shader flag bit 19, SFI0 `WaveOps`.
    pub(super) fn uses_wave_ops(&mut self) {
        self.flags |= 0x8_0000;
        self.features |= 0x4000;
    }

    fn md_i32(&mut self, value: u32) -> MdId {
        let c = self.i32(value);
        self.m.metadata(Metadata::Value(self.t.i32, c))
    }

    pub(super) fn finish_raster(mut self, main: FunctionId, raster: tuxbox_dxil::raster::Raster) -> Vec<u8> {
        let (metadata, bindings) = if self.resources.is_empty() {
            (None, Vec::new())
        } else {
            let one = self.md_i32(1);
            let (md, bindings, _) = self.resource_metadata(one);
            (Some(md), bindings)
        };
        raster.finish(self.m, main, self.flags, self.features, metadata, &bindings)
    }

    fn resource_metadata(&mut self, one: MdId) -> (MdId, Vec<Binding>, MdId) {
        let empty = self.m.metadata(Metadata::String(String::new()));
        let eleven = self.md_i32(11);
        let zero = self.md_i32(0);
        let false_md = {
            let c = self.int(self.t.i1, 0);
            self.m.metadata(Metadata::Value(self.t.i1, c))
        };
        // One list per class, in the order the handles were made; PSV0 lists
        // constant buffers, then SRVs, then UAVs.
        let mut lists: [Vec<Option<MdId>>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut bindings: [Vec<Binding>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let resources: Vec<Resource> = self.resources.iter().map(|(r, _)| *r).collect();
        for resource in resources {
            let i32 = self.t.i32;
            let class = usize::from(resource.kind.class());
            let st = match resource.kind {
                Kind::Raw => self.m.ty(Type::Struct(Some("struct.ByteAddressBuffer".into()), vec![i32])),
                Kind::RawUav => self.m.ty(Type::Struct(Some("struct.RWByteAddressBuffer".into()), vec![i32])),
                Kind::Constants(bytes) => {
                    let array = self.m.ty(Type::Array(u64::from(bytes.div_ceil(4)), i32));
                    let name = format!("CB{}_{}", resource.register, resource.space);
                    self.m.ty(Type::Struct(Some(name), vec![array]))
                }
                Kind::Structured { uav, stride } => {
                    let array = self.m.ty(Type::Array(u64::from(stride / 4), i32));
                    let element = format!("struct.TbElem{}_{}_{}", u8::from(uav), resource.register, resource.space);
                    let element = self.m.ty(Type::Struct(Some(element), vec![array]));
                    let class = if uav { "RWStructuredBuffer" } else { "StructuredBuffer" };
                    let name =
                        format!("class.{class}<TbElem{}_{}_{}>", u8::from(uav), resource.register, resource.space);
                    self.m.ty(Type::Struct(Some(name), vec![element]))
                }
                Kind::Sampler { comparison } => {
                    let name = if comparison { "struct.SamplerComparisonState" } else { "struct.SamplerState" };
                    self.m.ty(Type::Struct(Some(name.into()), vec![i32]))
                }
                Kind::Scene => {
                    self.m.ty(Type::Struct(Some("struct.RaytracingAccelerationStructure".into()), vec![i32]))
                }
                Kind::Typed { uav, shape, component, count } => {
                    let scalar = if component == 9 { self.t.f32 } else { i32 };
                    let element = if count == 1 { scalar } else { self.m.ty(Type::Vector(u32::from(count), scalar)) };
                    let class = match shape {
                        1 => "Texture1D",
                        2 => "Texture2D",
                        3 => "Texture2DMS",
                        4 => "Texture3D",
                        5 => "TextureCube",
                        6 => "Texture1DArray",
                        7 => "Texture2DArray",
                        _ => "Buffer",
                    };
                    let rw = if uav { "RW" } else { "" };
                    let name =
                        format!("class.{rw}{class}<TB{component}x{count}_{}_{}>", resource.register, resource.space);
                    self.m.ty(Type::Struct(Some(name), vec![element]))
                }
            };
            let ptr = self.m.ty(Type::Pointer(st, 0));
            let undef = self.undef(ptr);
            let value = self.m.metadata(Metadata::Value(ptr, undef));
            let id = u32::try_from(lists[class].len()).expect("few resources");
            let id = self.md_i32(id);
            let space = self.md_i32(resource.space);
            let lower = self.md_i32(resource.register);
            let mut node = vec![Some(id), Some(value), Some(empty), Some(space), Some(lower), Some(one)];
            match resource.kind {
                Kind::Raw => node.extend([Some(eleven), Some(zero), None]),
                Kind::RawUav => node.extend([Some(eleven), Some(false_md), Some(false_md), Some(false_md), None]),
                Kind::Constants(bytes) => {
                    let size = self.md_i32(bytes);
                    node.extend([Some(size), None]);
                }
                Kind::Sampler { comparison } => {
                    let kind = self.md_i32(u32::from(comparison));
                    node.extend([Some(kind), None]);
                }
                Kind::Scene => {
                    // Resource kind 16, no samples, and tag 0 as DXC writes it.
                    let sixteen = self.md_i32(16);
                    let four = self.md_i32(4);
                    let extra = self.m.metadata(Metadata::Node(vec![Some(zero), Some(four)]));
                    node.extend([Some(sixteen), Some(zero), Some(extra)]);
                }
                Kind::Typed { uav, shape, component, .. } => {
                    // Tag 0: the element's component type; tag 3 set when 64-bit atomics address it.
                    let ten = self.md_i32(u32::from(shape));
                    let component = self.md_i32(u32::from(component));
                    let mut tags = vec![Some(zero), Some(component)];
                    if uav && self.atomic64.contains(&(resource.register, resource.space)) {
                        tags.extend([Some(self.md_i32(3)), Some(one)]);
                    }
                    let extra = self.m.metadata(Metadata::Node(tags));
                    node.push(Some(ten));
                    if uav {
                        node.extend([Some(false_md), Some(false_md), Some(false_md)]);
                    } else {
                        node.push(Some(zero));
                    }
                    node.push(Some(extra));
                }
                Kind::Structured { uav, stride } => {
                    // Tag 1: the element stride.
                    let stride = self.md_i32(stride);
                    let extra = self.m.metadata(Metadata::Node(vec![Some(one), Some(stride)]));
                    let twelve = self.md_i32(12);
                    node.push(Some(twelve));
                    if uav {
                        node.extend([Some(false_md), Some(false_md), Some(false_md)]);
                    } else {
                        node.push(Some(zero));
                    }
                    node.push(Some(extra));
                }
            }
            let node = self.m.metadata(Metadata::Node(node));
            lists[class].push(Some(node));
            let (psv, kind) = match resource.kind {
                Kind::Raw => (4, 11),
                Kind::RawUav => (7, 11),
                Kind::Constants(_) => (2, 13),
                Kind::Structured { uav: false, .. } => (5, 12),
                Kind::Structured { uav: true, .. } => (8, 12),
                Kind::Sampler { .. } => (1, 14),
                Kind::Scene => (4, 16),
                Kind::Typed { uav: false, shape, .. } => (3, u32::from(shape)),
                Kind::Typed { uav: true, shape, .. } => (6, u32::from(shape)),
            };
            bindings[class].push(Binding {
                class: psv,
                space: resource.space,
                lower: resource.register,
                upper: resource.register,
                kind,
                // `UsedByAtomic64`.
                flags: u32::from(
                    matches!(resource.kind, Kind::Typed { uav: true, .. })
                        && self.atomic64.contains(&(resource.register, resource.space)),
                ),
            });
        }
        let [srvs, uavs, cbvs, samplers] = lists;
        let list =
            |m: &mut Module, items: Vec<Option<MdId>>| (!items.is_empty()).then(|| m.metadata(Metadata::Node(items)));
        let srv_list = list(&mut self.m, srvs);
        let uav_list = list(&mut self.m, uavs);
        let cbv_list = list(&mut self.m, cbvs);
        let sampler_list = list(&mut self.m, samplers);
        let resources_md = self.m.metadata(Metadata::Node(vec![srv_list, uav_list, cbv_list, sampler_list]));
        let [srv_b, uav_b, cbv_b, sampler_b] = bindings;
        if uav_b.len() > 8 {
            // More than eight UAVs: shader flag bit 15, SFI0 `64UAVs`.
            self.flags |= 0x8000;
            self.features |= 0x8;
        }
        let bindings: Vec<Binding> = cbv_b.into_iter().chain(sampler_b).chain(srv_b).chain(uav_b).collect();
        (resources_md, bindings, zero)
    }

    /// Versions, shader model, resources and the compute entry, then the
    /// signed-off container around the bitcode.
    pub(super) fn finish(mut self, main: FunctionId, threads: [u32; 3], wave: Option<u32>) -> Vec<u8> {
        let one = self.md_i32(1);
        let six = self.md_i32(6);
        let version = self.m.metadata(Metadata::Node(vec![Some(one), Some(six)]));
        let nine = self.md_i32(9);
        let valver = self.m.metadata(Metadata::Node(vec![Some(one), Some(nine)]));
        let cs = self.m.metadata(Metadata::String("cs".into()));
        let model = self.m.metadata(Metadata::Node(vec![Some(cs), Some(six), Some(six)]));
        let (resources_md, bindings, zero) = self.resource_metadata(one);
        let main_ty = self.m.ty(Type::Function(self.t.void, vec![]));
        let main_ptr = self.m.ty(Type::Pointer(main_ty, 0));
        let main_md = self.m.metadata(Metadata::Value(main_ptr, Value::Function(main)));
        let name = self.m.metadata(Metadata::String("main".into()));
        let counts: Vec<Option<MdId>> = threads.iter().map(|&n| Some(self.md_i32(n))).collect();
        let threads_md = self.m.metadata(Metadata::Node(counts));
        let four = self.md_i32(4);
        // Shader flags as the program's use sets them; the validator
        // recomputes them and refuses a mismatch.
        let flags = {
            let c = self.int(self.t.i64, self.flags.cast_signed());
            self.m.metadata(Metadata::Value(self.t.i64, c))
        };
        let mut properties = vec![Some(zero), Some(flags), Some(four), Some(threads_md)];
        if let Some(width) = wave {
            // Tag 11: the wave size the program needs.
            let tag = self.md_i32(11);
            let width = self.md_i32(width);
            let node = self.m.metadata(Metadata::Node(vec![Some(width)]));
            properties.extend([Some(tag), Some(node)]);
        }
        let properties = self.m.metadata(Metadata::Node(properties));
        let entry = self.m.metadata(Metadata::Node(vec![
            Some(main_md),
            Some(name),
            None,
            Some(resources_md),
            Some(properties),
        ]));
        self.m.named_metadata("dx.version", vec![version]);
        self.m.named_metadata("dx.valver", vec![valver]);
        self.m.named_metadata("dx.shaderModel", vec![model]);
        self.m.named_metadata("dx.resources", vec![resources_md]);
        self.m.named_metadata("dx.entryPoints", vec![entry]);
        self.m.drop_unused_declarations();
        let bitcode = self.m.bitcode();
        let compute =
            Compute { threads, wave: wave.map_or((0, u32::MAX), |w| (w, w)), bindings, features: self.features };
        container::compute(&bitcode, MODEL, &compute, "main")
    }
}
