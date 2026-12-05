//! A DXIL module: LLVM 3.7 types, values, metadata and one entry function, and
//! its bitcode.
//!
//! Values are numbered as LLVM 3.7's reader numbers them: functions first, then
//! the module's constants, then a function's arguments and the results of its
//! instructions in order. A function refers to a value by its distance back
//! from the instruction being read, and a phi by a signed distance, which can
//! point forward.
use super::bitstream::{Writer, chars, signed};
use std::collections::HashMap;

/// A type's place in the module's type table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeId(pub(crate) u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// An LLVM 3.7 type.
pub enum Type {
    /// No value.
    Void,
    /// An integer of this many bits.
    Int(u32),
    /// A 16-bit float.
    Half,
    /// A 32-bit float.
    Float,
    /// A 64-bit float.
    Double,
    /// A basic block.
    Label,
    /// Metadata as an operand.
    Metadata,
    /// A pointer to the type, in the address space.
    Pointer(TypeId, u32),
    /// A named or literal struct: name, elements.
    Struct(Option<String>, Vec<TypeId>),
    /// A fixed-length array.
    Array(u64, TypeId),
    /// A vector of this many elements.
    Vector(u32, TypeId),
    /// A function: its return type and parameter types.
    Function(TypeId, Vec<TypeId>),
}

/// Function attributes LLVM 3.7 numbers (`Attribute::AttrKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Attr {
    /// Calls may not be duplicated (barriers).
    NoDuplicate = 12,
    /// Never unwinds.
    NoUnwind = 18,
    /// Reads and writes no memory.
    ReadNone = 20,
    /// Reads memory but writes none.
    ReadOnly = 21,
}

/// A function of the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FunctionId(pub(crate) u32);

/// A constant of the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConstantId(pub(crate) u32);

/// A global variable of the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalId(pub(crate) u32);

/// A global variable: a name, the type of its value, its address space, and
/// for a constant its initializer.
struct GlobalVar {
    name: String,
    ty: TypeId,
    space: u32,
    init: Option<ConstantId>,
}

/// A metadata entry of the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MdId(pub(crate) u32);

/// A value an instruction or metadata can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// A global variable, as a value (its address).
    Global(GlobalId),
    /// A function, as a value (its address).
    Function(FunctionId),
    /// A module constant.
    Constant(ConstantId),
    /// An argument of the function being defined.
    Argument(u32),
    /// The result of an instruction of the function being defined.
    Result(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// A module-level constant.
pub enum Constant {
    /// An integer of the type.
    Int(TypeId, i64),
    /// A floating-point constant by its bits.
    Float(TypeId, u64),
    /// The type's zero value.
    Null(TypeId),
    /// An undefined value of the type.
    Undef(TypeId),
    /// A struct, array or vector of other constants.
    Aggregate(TypeId, Vec<ConstantId>),
}

impl Constant {
    fn ty(&self) -> TypeId {
        match self {
            Self::Int(ty, _) | Self::Float(ty, _) | Self::Null(ty) | Self::Undef(ty) | Self::Aggregate(ty, _) => *ty,
        }
    }
}

#[derive(Clone, Debug)]
/// A metadata entry.
pub enum Metadata {
    /// A string.
    String(String),
    /// A module value of the type.
    Value(TypeId, Value),
    /// A node of other metadata, `None` for a null operand.
    Node(Vec<Option<MdId>>),
}

/// LLVM's binary operators, by their bitcode numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// LLVM's binary operators, by their bitcode numbers; the float forms use the same numbers over float types.
pub enum BinOp {
    /// `Add`.
    Add = 0,
    /// `Sub`.
    Sub = 1,
    /// `Mul`.
    Mul = 2,
    /// `UDiv`.
    UDiv = 3,
    /// `SDiv`.
    SDiv = 4,
    /// `URem`.
    URem = 5,
    /// `SRem`.
    SRem = 6,
    /// `Shl`.
    Shl = 7,
    /// `LShr`.
    LShr = 8,
    /// `AShr`.
    AShr = 9,
    /// `And`.
    And = 10,
    /// `Or`.
    Or = 11,
    /// `Xor`.
    Xor = 12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// LLVM's cast operators, by their bitcode numbers.
pub enum Cast {
    /// `Trunc`.
    Trunc = 0,
    /// `ZExt`.
    ZExt = 1,
    /// `SExt`.
    SExt = 2,
    /// `FpToUi`.
    FpToUi = 3,
    /// `FpToSi`.
    FpToSi = 4,
    /// `UiToFp`.
    UiToFp = 5,
    /// `SiToFp`.
    SiToFp = 6,
    /// `FpTrunc`.
    FpTrunc = 7,
    /// `FpExt`.
    FpExt = 8,
    /// `BitCast`.
    BitCast = 11,
}

/// Comparison predicates, by their LLVM numbers: floating point below 16,
/// integers from 32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Comparison predicates, by their LLVM numbers: floating point below 16, integers from 32.
pub enum Predicate {
    /// `FOeq`.
    FOeq = 1,
    /// `FOgt`.
    FOgt = 2,
    /// `FOge`.
    FOge = 3,
    /// `FOlt`.
    FOlt = 4,
    /// `FOle`.
    FOle = 5,
    /// `FOne`.
    FOne = 6,
    /// `FOrd`.
    FOrd = 7,
    /// `FUno`.
    FUno = 8,
    /// `FUeq`.
    FUeq = 9,
    /// `FUgt`.
    FUgt = 10,
    /// `FUge`.
    FUge = 11,
    /// `FUlt`.
    FUlt = 12,
    /// `FUle`.
    FUle = 13,
    /// `FUne`.
    FUne = 14,
    /// `Eq`.
    Eq = 32,
    /// `Ne`.
    Ne = 33,
    /// `Ugt`.
    Ugt = 34,
    /// `Uge`.
    Uge = 35,
    /// `Ult`.
    Ult = 36,
    /// `Ule`.
    Ule = 37,
    /// `Sgt`.
    Sgt = 38,
    /// `Sge`.
    Sge = 39,
    /// `Slt`.
    Slt = 40,
    /// `Sle`.
    Sle = 41,
}

#[derive(Clone, Debug)]
/// An instruction of the function being defined.
pub enum Instruction {
    /// A binary operator over two values of one type. Over float types the
    /// numbers are the float operators' (`Add` is `fadd`, `SDiv` is `fdiv`).
    Binary(BinOp, Value, Value),
    /// A float binary operator with every fast-math flag (`fadd fast`), as
    /// DXC writes them outside `precise` code.
    FastBinary(BinOp, Value, Value),
    /// A conversion of the value to the type.
    Cast(Cast, Value, TypeId),
    /// A comparison giving an `i1`.
    Compare(Predicate, Value, Value),
    /// A float comparison with every fast-math flag (`fcmp fast`).
    FastCompare(Predicate, Value, Value),
    /// Condition, value if true, value if false.
    Select(Value, Value, Value),
    /// A member of a struct or array value.
    ExtractValue(Value, Vec<u32>),
    /// A call with these arguments.
    Call(FunctionId, Vec<Value>),
    /// Incoming values, each with the block it comes from.
    Phi(TypeId, Vec<(Value, u32)>),
    /// A jump to the block.
    Branch(u32),
    /// A jump on an `i1`: the block if true, the block if false.
    CondBranch(Value, u32, u32),
    /// A return, with a value or none.
    Return(Option<Value>),
    /// Control never reaches here.
    Unreachable,
    /// Pointee type and alignment as log2 + 1.
    Alloca(TypeId, ConstantId, u32),
    /// A load of the type through a pointer, alignment as log2 + 1.
    Load(TypeId, Value, u32),
    /// A store of a value through a pointer, alignment as log2 + 1.
    Store(Value, Value, u32),
    /// Inbounds, source element type, pointer and indices.
    GetElementPtr(bool, TypeId, Vec<Value>),
    /// `atomicrmw <op> ptr, value seq_cst`, `op` as LLVM numbers it (1 add,
    /// 3 and, 5 or, 6 xor, 9 umax, 10 umin, ...); the old value.
    AtomicRmw(u8, Value, Value),
    /// `cmpxchg ptr, compare, new seq_cst seq_cst`: `{ old, success }`.
    CmpXchg(Value, Value, Value),
}

/// A declared or defined function.
pub struct Function {
    pub(crate) name: String,
    pub(crate) ty: TypeId,
    pub(crate) attrs: Vec<Attr>,
    /// Basic blocks of instructions, each instruction with its result type
    /// (`None` for none). A declaration has none.
    pub(crate) blocks: Vec<Vec<(Instruction, Option<TypeId>)>>,
    /// The instructions, numbered through the blocks, that carry `!dx.precise`.
    pub(crate) precise: Vec<u32>,
}

#[derive(Default)]
/// A DXIL module under construction.
pub struct Module {
    types: Vec<Type>,
    type_ids: HashMap<Type, TypeId>,
    globals: Vec<GlobalVar>,
    functions: Vec<Function>,
    constants: Vec<Constant>,
    constant_ids: HashMap<Constant, ConstantId>,
    metadata: Vec<Metadata>,
    named: Vec<(String, Vec<MdId>)>,
    /// The `!{i32 1}` node `!dx.precise` attachments name.
    precise_node: Option<MdId>,
}

/// Block and record codes of LLVM 3.7 bitcode.
mod code {
    pub(super) const MODULE_BLOCK: u32 = 8;
    pub(super) const PARAMATTR_BLOCK: u32 = 9;
    pub(super) const PARAMATTR_GROUP_BLOCK: u32 = 10;
    pub(super) const CONSTANTS_BLOCK: u32 = 11;
    pub(super) const FUNCTION_BLOCK: u32 = 12;
    pub(super) const VALUE_SYMTAB_BLOCK: u32 = 14;
    pub(super) const METADATA_BLOCK: u32 = 15;
    pub(super) const METADATA_ATTACHMENT_BLOCK: u32 = 16;
    pub(super) const TYPE_BLOCK: u32 = 17;

    pub(super) const MODULE_VERSION: u32 = 1;
    pub(super) const MODULE_TRIPLE: u32 = 2;
    pub(super) const MODULE_DATALAYOUT: u32 = 3;
    pub(super) const MODULE_GLOBALVAR: u32 = 7;
    pub(super) const MODULE_FUNCTION: u32 = 8;
    pub(super) const PARAMATTR_ENTRY: u32 = 2;
    pub(super) const PARAMATTR_GROUP_ENTRY: u32 = 3;

    pub(super) const TYPE_NUMENTRY: u32 = 1;
    pub(super) const TYPE_VOID: u32 = 2;
    pub(super) const TYPE_FLOAT: u32 = 3;
    pub(super) const TYPE_DOUBLE: u32 = 4;
    pub(super) const TYPE_LABEL: u32 = 5;
    pub(super) const TYPE_INTEGER: u32 = 7;
    pub(super) const TYPE_POINTER: u32 = 8;
    pub(super) const TYPE_HALF: u32 = 10;
    pub(super) const TYPE_ARRAY: u32 = 11;
    pub(super) const TYPE_VECTOR: u32 = 12;
    pub(super) const TYPE_METADATA: u32 = 16;
    pub(super) const TYPE_STRUCT_ANON: u32 = 18;
    pub(super) const TYPE_STRUCT_NAME: u32 = 19;
    pub(super) const TYPE_STRUCT_NAMED: u32 = 20;
    pub(super) const TYPE_FUNCTION: u32 = 21;

    pub(super) const CST_SETTYPE: u32 = 1;
    pub(super) const CST_NULL: u32 = 2;
    pub(super) const CST_UNDEF: u32 = 3;
    pub(super) const CST_INTEGER: u32 = 4;
    pub(super) const CST_FLOAT: u32 = 6;
    pub(super) const CST_AGGREGATE: u32 = 7;

    pub(super) const MD_STRING: u32 = 1;
    pub(super) const MD_VALUE: u32 = 2;
    pub(super) const MD_NODE: u32 = 3;
    pub(super) const MD_NAME: u32 = 4;
    pub(super) const MD_KIND: u32 = 6;
    pub(super) const MD_ATTACHMENT: u32 = 11;
    pub(super) const MD_NAMED_NODE: u32 = 10;

    pub(super) const VST_ENTRY: u32 = 1;

    pub(super) const INST_DECLAREBLOCKS: u32 = 1;
    pub(super) const INST_BINOP: u32 = 2;
    pub(super) const INST_CAST: u32 = 3;
    pub(super) const INST_RET: u32 = 10;
    pub(super) const INST_BR: u32 = 11;
    pub(super) const INST_UNREACHABLE: u32 = 15;
    pub(super) const INST_PHI: u32 = 16;
    pub(super) const INST_ALLOCA: u32 = 19;
    pub(super) const INST_LOAD: u32 = 20;
    pub(super) const INST_EXTRACTVAL: u32 = 26;
    pub(super) const INST_CMP2: u32 = 28;
    pub(super) const INST_VSELECT: u32 = 29;
    pub(super) const INST_CALL: u32 = 34;
    pub(super) const INST_ATOMICRMW: u32 = 38;
    pub(super) const INST_CMPXCHG: u32 = 46;
    pub(super) const INST_GEP: u32 = 43;
    pub(super) const INST_STORE: u32 = 44;
}

/// LLVM 3.7's fixed metadata kinds, which every module names, then the one
/// DXIL kind this writer attaches.
const MD_KINDS: [&str; 15] = [
    "dbg",
    "tbaa",
    "prof",
    "fpmath",
    "range",
    "tbaa.struct",
    "invariant.load",
    "alias.scope",
    "noalias",
    "nontemporal",
    "llvm.mem.parallel_loop_access",
    "nonnull",
    "dereferenceable",
    "dereferenceable_or_null",
    "dx.precise",
];
/// `dx.precise`'s kind number.
const MD_KIND_PRECISE: u64 = 14;

/// The DXIL target's data layout and triple.
const DATALAYOUT: &str = "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64";
const TRIPLE: &str = "dxil-ms-dx";

/// A call's calling-convention operand carries the explicit function type flag.
/// Every fast-math flag of LLVM 3.7: unsafe algebra, no NaNs, no infinities,
/// no signed zeros, reciprocals allowed.
const FAST: u64 = 0x1f;
const EXPLICIT_TYPE: u64 = 1 << 15;

impl Module {
    /// An empty module.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The type table entry for `ty`, added the first time it is asked for.
    ///
    /// # Panics
    ///
    /// Past 2^32 entries, which no shader reaches.
    pub fn ty(&mut self, ty: Type) -> TypeId {
        if let Some(&id) = self.type_ids.get(&ty) {
            return id;
        }
        let id = TypeId(u32::try_from(self.types.len()).expect("fewer than 2^32 types"));
        self.types.push(ty.clone());
        self.type_ids.insert(ty, id);
        id
    }

    /// The type at a table entry.
    #[must_use]
    pub fn type_of(&self, id: TypeId) -> &Type {
        &self.types[id.0 as usize]
    }

    /// Declare a function, or define one when `blocks` is set later with `define`.
    ///
    /// # Panics
    ///
    /// Past 2^32 entries, which no shader reaches.
    pub fn function(&mut self, name: &str, ty: TypeId, attrs: &[Attr]) -> FunctionId {
        if let Some(index) = self.functions.iter().position(|f| f.name == name) {
            return FunctionId(u32::try_from(index).expect("few functions"));
        }
        let id = FunctionId(u32::try_from(self.functions.len()).expect("few functions"));
        self.functions.push(Function {
            name: name.into(),
            ty,
            attrs: attrs.to_vec(),
            blocks: Vec::new(),
            precise: Vec::new(),
        });
        id
    }

    /// Give a declared function its body: basic blocks of instructions with their result types.
    pub fn define(&mut self, function: FunctionId, blocks: Vec<Vec<(Instruction, Option<TypeId>)>>) {
        self.functions[function.0 as usize].blocks = blocks;
    }

    /// Attach `!dx.precise !{i32 1}` to the calls of `function` at these
    /// places, numbered through its blocks, as DXC marks calls in `precise`
    /// code (its fast-math flags mark the other instructions).
    pub fn set_precise(&mut self, function: FunctionId, instructions: Vec<u32>) {
        if !instructions.is_empty() && self.precise_node.is_none() {
            let i32 = self.ty(Type::Int(32));
            let one = self.constant(Constant::Int(i32, 1));
            let value = self.metadata(Metadata::Value(i32, Value::Constant(one)));
            self.precise_node = Some(self.metadata(Metadata::Node(vec![Some(value)])));
        }
        self.functions[function.0 as usize].precise = instructions;
    }

    /// The module constant, added the first time it is asked for.
    ///
    /// # Panics
    ///
    /// Past 2^32 entries, which no shader reaches.
    pub fn constant(&mut self, constant: Constant) -> ConstantId {
        if let Some(&id) = self.constant_ids.get(&constant) {
            return id;
        }
        let id = ConstantId(u32::try_from(self.constants.len()).expect("fewer than 2^32 constants"));
        self.constants.push(constant.clone());
        self.constant_ids.insert(constant, id);
        id
    }

    /// Drop unreferenced user varyings from a packed pixel signature. Register
    /// and column are part of the stage interface. Only the local element IDs move.
    pub(crate) fn prune_pixel_inputs(&mut self, main: FunctionId, inputs: &mut Vec<crate::raster::Element>) {
        // DXV regenerates signature records sorted by register and name offset.
        // Records sharing both keys can be permuted differently by each host.
        if !crate::raster::packed_names(inputs) {
            return;
        }
        let mut keep: Vec<_> = inputs.iter().map(|e| e.semantic != 0 || e.used != 0).collect();
        let mut reads = Vec::new();
        let entry = main.0 as usize;
        for (block, insts) in self.functions[entry].blocks.iter().enumerate() {
            for (index, (inst, _)) in insts.iter().enumerate() {
                let Instruction::Call(f, args) = inst else { continue };
                let name = &self.functions[f.0 as usize].name;
                if ![
                    "dx.op.loadInput.",
                    "dx.op.attributeAtVertex.",
                    "dx.op.evalCentroid.",
                    "dx.op.evalSampleIndex.",
                    "dx.op.evalSnapped.",
                ]
                .iter()
                .any(|op| name.starts_with(op))
                {
                    continue;
                }
                let Some(Value::Constant(id)) = args.get(1) else { return };
                let Constant::Int(_, id) = self.constant_of(*id) else { return };
                let Ok(row) = usize::try_from(*id) else { return };
                let Some(live) = keep.get_mut(row) else { return };
                *live = true;
                reads.push((block, index, row));
            }
        }
        if keep.iter().all(|&live| live) {
            return;
        }
        let ty = self.ty(Type::Int(32));
        let mut retained = 0;
        let ids: Vec<_> = keep
            .iter()
            .map(|&live| {
                let id = retained;
                retained += i64::from(live);
                self.constant(Constant::Int(ty, id))
            })
            .collect();
        for (block, index, row) in reads {
            if let Instruction::Call(_, args) = &mut self.functions[entry].blocks[block][index].0 {
                args[1] = Value::Constant(ids[row]);
            }
        }
        let mut keep = keep.into_iter();
        inputs.retain(|_| keep.next().expect("one flag per signature element"));
    }

    /// Drop declared functions nothing calls or names (the validator refuses
    /// an unused declaration), renumbering the others.
    pub fn drop_unused_declarations(&mut self) {
        let mut used = vec![false; self.functions.len()];
        let mut mark = |value: &Value| {
            if let Value::Function(f) = value {
                used[f.0 as usize] = true;
            }
        };
        for function in &self.functions {
            for (inst, _) in function.blocks.iter().flatten() {
                if let Instruction::Call(f, args) = inst {
                    mark(&Value::Function(*f));
                    args.iter().for_each(&mut mark);
                }
            }
        }
        for md in &self.metadata {
            if let Metadata::Value(_, value) = md {
                mark(value);
            }
        }
        for (index, function) in self.functions.iter().enumerate() {
            if !function.blocks.is_empty() {
                used[index] = true;
            }
        }
        let mut new_index = vec![u32::MAX; self.functions.len()];
        let mut next = 0;
        for (index, &keep) in used.iter().enumerate() {
            if keep {
                new_index[index] = next;
                next += 1;
            }
        }
        let renumber = |f: FunctionId| FunctionId(new_index[f.0 as usize]);
        let map = |value: Value| match value {
            Value::Function(f) => Value::Function(renumber(f)),
            Value::Global(_) | Value::Constant(_) | Value::Argument(_) | Value::Result(_) => value,
        };
        let mut kept = Vec::new();
        for (index, mut function) in std::mem::take(&mut self.functions).into_iter().enumerate() {
            if !used[index] {
                continue;
            }
            for (inst, _) in function.blocks.iter_mut().flatten() {
                if let Instruction::Call(f, args) = inst {
                    *f = renumber(*f);
                    for arg in args.iter_mut() {
                        *arg = map(*arg);
                    }
                }
            }
            kept.push(function);
        }
        self.functions = kept;
        for md in &mut self.metadata {
            if let Metadata::Value(_, value) = md {
                *value = map(*value);
            }
        }
    }

    /// The constant behind an ID.
    #[must_use]
    pub fn constant_of(&self, id: ConstantId) -> &Constant {
        &self.constants[id.0 as usize]
    }

    /// Whether calling `function` has no effect beyond its result: it reads no
    /// memory or only reads it.
    #[must_use]
    pub fn is_pure(&self, function: FunctionId) -> bool {
        let attrs = &self.functions[function.0 as usize].attrs;
        attrs.contains(&Attr::ReadNone) || attrs.contains(&Attr::ReadOnly)
    }

    /// Add a metadata entry.
    ///
    /// # Panics
    ///
    /// Past 2^32 entries, which no shader reaches.
    pub fn metadata(&mut self, md: Metadata) -> MdId {
        let id = MdId(u32::try_from(self.metadata.len()).expect("fewer than 2^32 metadata"));
        self.metadata.push(md);
        id
    }

    /// Add named metadata, such as `dx.entryPoints`, listing nodes.
    pub fn named_metadata(&mut self, name: &str, nodes: Vec<MdId>) {
        self.named.push((name.into(), nodes));
    }

    /// A global variable of value type `ty` in address space `space`, with no
    /// initializer (`groupshared` memory is address space 3).
    ///
    /// # Panics
    ///
    /// Panics if the module already has 2^32 globals.
    pub fn global_var(&mut self, name: &str, ty: TypeId, space: u32) -> GlobalId {
        self.globals.push(GlobalVar { name: name.into(), ty, space, init: None });
        GlobalId(u32::try_from(self.globals.len() - 1).expect("few globals"))
    }

    /// A constant global of type `ty` in address space 0 holding `init`,
    /// internal to the module (a `static const` table).
    ///
    /// # Panics
    ///
    /// Panics if the module already has 2^32 globals.
    pub fn global_constant(&mut self, name: &str, ty: TypeId, init: ConstantId) -> GlobalId {
        self.globals.push(GlobalVar { name: name.into(), ty, space: 0, init: Some(init) });
        GlobalId(u32::try_from(self.globals.len() - 1).expect("few globals"))
    }

    /// The module as LLVM 3.7 bitcode, with its `BC\xC0\xDE` magic.
    #[must_use]
    pub fn bitcode(&self) -> Vec<u8> {
        let mut w = Writer::new();
        for byte in [b'B', b'C', 0xc0, 0xde] {
            w.fixed(u64::from(byte), 8);
        }
        w.enter(code::MODULE_BLOCK, 3);
        w.record(code::MODULE_VERSION, &[1]);
        let groups = self.write_attributes(&mut w);
        self.write_types(&mut w);
        w.record(code::MODULE_TRIPLE, &chars(TRIPLE).collect::<Vec<_>>());
        w.record(code::MODULE_DATALAYOUT, &chars(DATALAYOUT).collect::<Vec<_>>());
        for global in &self.globals {
            match global.init {
                // value type, explicit type (bit 1) and address space, no initializer,
                // external linkage, 4-byte alignment (log2 + 1), no section
                None => w.record(
                    code::MODULE_GLOBALVAR,
                    &[u64::from(global.ty.0), 2 | u64::from(global.space) << 2, 0, 0, 3, 0],
                ),
                // A constant: initializer (value number + 1), internal linkage,
                // 4-byte alignment, no section, default visibility, not
                // thread-local, unnamed_addr, as DXC writes a `static const` table.
                Some(init) => {
                    let value = self.global(Value::Constant(init)) + 1;
                    w.record(
                        code::MODULE_GLOBALVAR,
                        &[u64::from(global.ty.0), 3 | u64::from(global.space) << 2, value, 3, 3, 0, 0, 0, 1, 0, 0, 0],
                    );
                }
            }
        }
        for function in &self.functions {
            // type, callingconv, isproto, linkage, paramattr, alignment, section,
            // visibility, gc, unnamed_addr, prologuedata, dllstorageclass, comdat, prefixdata
            let attrs = groups.get(&function.attrs).map_or(0, |&group| u64::from(group));
            let proto = u64::from(function.blocks.is_empty());
            w.record(
                code::MODULE_FUNCTION,
                &[u64::from(function.ty.0), 0, proto, 0, attrs, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            );
        }
        self.write_constants(&mut w);
        self.write_metadata(&mut w);
        if self.precise_node.is_some() {
            // The metadata kinds, in a block of their own (`WriteModuleMetadataStore`).
            w.enter(code::METADATA_BLOCK, 3);
            for (kind, name) in (0u64..).zip(MD_KINDS) {
                let mut ops = vec![kind];
                ops.extend(chars(name));
                w.record(code::MD_KIND, &ops);
            }
            w.exit();
        }
        self.write_symbols(&mut w);
        for (index, function) in self.functions.iter().enumerate() {
            if !function.blocks.is_empty() {
                self.write_body(&mut w, index);
            }
        }
        w.exit();
        w.finish()
    }

    /// One attribute group per distinct set, each the function's attributes
    /// (index 0xffffffff), and one attribute list per group. Returns the list
    /// number (from 1) of each set.
    fn write_attributes(&self, w: &mut Writer) -> HashMap<Vec<Attr>, u32> {
        let mut sets: Vec<Vec<Attr>> = Vec::new();
        for function in &self.functions {
            if !function.attrs.is_empty() && !sets.contains(&function.attrs) {
                sets.push(function.attrs.clone());
            }
        }
        if sets.is_empty() {
            return HashMap::new();
        }
        w.enter(code::PARAMATTR_GROUP_BLOCK, 3);
        for (index, set) in (1u64..).zip(&sets) {
            let mut ops = vec![index, 0xffff_ffff];
            for &attr in set {
                ops.extend([0, attr as u64]);
            }
            w.record(code::PARAMATTR_GROUP_ENTRY, &ops);
        }
        w.exit();
        w.enter(code::PARAMATTR_BLOCK, 3);
        for index in 1..=sets.len() as u64 {
            w.record(code::PARAMATTR_ENTRY, &[index]);
        }
        w.exit();
        sets.into_iter().zip(1u32..).collect()
    }

    fn write_types(&self, w: &mut Writer) {
        w.enter(code::TYPE_BLOCK, 4);
        w.record(code::TYPE_NUMENTRY, &[self.types.len() as u64]);
        let id = |t: &TypeId| u64::from(t.0);
        for ty in &self.types {
            match ty {
                Type::Void => w.record(code::TYPE_VOID, &[]),
                Type::Int(bits) => w.record(code::TYPE_INTEGER, &[u64::from(*bits)]),
                Type::Half => w.record(code::TYPE_HALF, &[]),
                Type::Float => w.record(code::TYPE_FLOAT, &[]),
                Type::Double => w.record(code::TYPE_DOUBLE, &[]),
                Type::Label => w.record(code::TYPE_LABEL, &[]),
                Type::Metadata => w.record(code::TYPE_METADATA, &[]),
                Type::Pointer(pointee, space) => w.record(code::TYPE_POINTER, &[id(pointee), u64::from(*space)]),
                Type::Struct(name, elements) => {
                    let mut ops = vec![0];
                    ops.extend(elements.iter().map(id));
                    match name {
                        Some(name) => {
                            w.record(code::TYPE_STRUCT_NAME, &chars(name).collect::<Vec<_>>());
                            w.record(code::TYPE_STRUCT_NAMED, &ops);
                        }
                        None => w.record(code::TYPE_STRUCT_ANON, &ops),
                    }
                }
                Type::Array(count, element) => w.record(code::TYPE_ARRAY, &[*count, id(element)]),
                Type::Vector(count, element) => w.record(code::TYPE_VECTOR, &[u64::from(*count), id(element)]),
                Type::Function(ret, params) => {
                    let mut ops = vec![0, id(ret)];
                    ops.extend(params.iter().map(id));
                    w.record(code::TYPE_FUNCTION, &ops);
                }
            }
        }
        w.exit();
    }

    /// The absolute number of a module-level value.
    fn global(&self, value: Value) -> u64 {
        match value {
            Value::Global(g) => u64::from(g.0),
            Value::Function(f) => (self.globals.len() + f.0 as usize) as u64,
            Value::Constant(c) => (self.globals.len() + self.functions.len()) as u64 + u64::from(c.0),
            Value::Argument(_) | Value::Result(_) => unreachable!("only module values are global"),
        }
    }

    fn write_constants(&self, w: &mut Writer) {
        if self.constants.is_empty() {
            return;
        }
        w.enter(code::CONSTANTS_BLOCK, 4);
        let mut current = None;
        for constant in &self.constants {
            if current != Some(constant.ty()) {
                current = Some(constant.ty());
                w.record(code::CST_SETTYPE, &[u64::from(constant.ty().0)]);
            }
            match constant {
                Constant::Int(_, value) => w.record(code::CST_INTEGER, &[signed(*value)]),
                Constant::Float(_, bits) => w.record(code::CST_FLOAT, &[*bits]),
                Constant::Null(_) => w.record(code::CST_NULL, &[]),
                Constant::Undef(_) => w.record(code::CST_UNDEF, &[]),
                Constant::Aggregate(_, parts) => {
                    let ops: Vec<u64> = parts.iter().map(|&part| self.global(Value::Constant(part))).collect();
                    w.record(code::CST_AGGREGATE, &ops);
                }
            }
        }
        w.exit();
    }

    fn write_metadata(&self, w: &mut Writer) {
        if self.metadata.is_empty() && self.named.is_empty() {
            return;
        }
        w.enter(code::METADATA_BLOCK, 3);
        for md in &self.metadata {
            match md {
                Metadata::String(text) => w.record(code::MD_STRING, &chars(text).collect::<Vec<_>>()),
                Metadata::Value(ty, value) => w.record(code::MD_VALUE, &[u64::from(ty.0), self.global(*value)]),
                Metadata::Node(operands) => {
                    let ops: Vec<u64> = operands.iter().map(|o| o.map_or(0, |md| u64::from(md.0) + 1)).collect();
                    w.record(code::MD_NODE, &ops);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(code::MD_NAME, &chars(name).collect::<Vec<_>>());
            w.record(code::MD_NAMED_NODE, &nodes.iter().map(|md| u64::from(md.0)).collect::<Vec<_>>());
        }
        w.exit();
    }

    fn write_symbols(&self, w: &mut Writer) {
        w.enter(code::VALUE_SYMTAB_BLOCK, 4);
        for (index, global) in self.globals.iter().enumerate() {
            let mut ops = vec![index as u64];
            ops.extend(chars(&global.name));
            w.record(code::VST_ENTRY, &ops);
        }
        for (index, function) in self.functions.iter().enumerate() {
            let mut ops = vec![(self.globals.len() + index) as u64];
            ops.extend(chars(&function.name));
            w.record(code::VST_ENTRY, &ops);
        }
        w.exit();
    }

    fn write_body(&self, w: &mut Writer, index: usize) {
        let function = &self.functions[index];
        let Type::Function(_, params) = self.type_of(function.ty) else { panic!("a function type") };
        let module_values = (self.globals.len() + self.functions.len() + self.constants.len()) as u64;
        let first_result = module_values + params.len() as u64;
        // Absolute numbers of each instruction's result.
        let mut results = Vec::new();
        let mut next = first_result;
        for (_, ty) in function.blocks.iter().flatten() {
            results.push(ty.filter(|t| *self.type_of(*t) != Type::Void).map(|_| {
                next += 1;
                next - 1
            }));
        }
        let absolute = |value: Value| match value {
            Value::Global(_) | Value::Function(_) | Value::Constant(_) => self.global(value),
            Value::Argument(a) => module_values + u64::from(a),
            Value::Result(i) => results[i as usize].expect("an instruction with a result"),
        };
        w.enter(code::FUNCTION_BLOCK, 4);
        w.record(code::INST_DECLAREBLOCKS, &[function.blocks.len() as u64]);
        let mut current = first_result;
        for (index, (instruction, _)) in function.blocks.iter().flatten().enumerate() {
            // Distance back from the value this instruction would define.
            let rel = |value: Value| current - absolute(value);
            match instruction {
                Instruction::Binary(op, a, b) => w.record(code::INST_BINOP, &[rel(*a), rel(*b), *op as u64]),
                Instruction::FastBinary(op, a, b) => {
                    w.record(code::INST_BINOP, &[rel(*a), rel(*b), *op as u64, FAST]);
                }
                Instruction::Cast(op, value, ty) => {
                    w.record(code::INST_CAST, &[rel(*value), u64::from(ty.0), *op as u64]);
                }
                Instruction::Compare(predicate, a, b) => {
                    w.record(code::INST_CMP2, &[rel(*a), rel(*b), *predicate as u64]);
                }
                Instruction::FastCompare(predicate, a, b) => {
                    w.record(code::INST_CMP2, &[rel(*a), rel(*b), *predicate as u64, FAST]);
                }
                Instruction::Select(condition, yes, no) => {
                    w.record(code::INST_VSELECT, &[rel(*yes), rel(*no), rel(*condition)]);
                }
                Instruction::ExtractValue(value, indices) => {
                    let mut ops = vec![rel(*value)];
                    ops.extend(indices.iter().map(|&i| u64::from(i)));
                    w.record(code::INST_EXTRACTVAL, &ops);
                }
                Instruction::Call(callee, args) => {
                    let callee_ty = self.functions[callee.0 as usize].ty;
                    let mut ops = vec![0, EXPLICIT_TYPE, u64::from(callee_ty.0), rel(Value::Function(*callee))];
                    ops.extend(args.iter().map(|&a| rel(a)));
                    w.record(code::INST_CALL, &ops);
                }
                Instruction::Phi(ty, incoming) => {
                    let mut ops = vec![u64::from(ty.0)];
                    for &(value, block) in incoming {
                        let distance = i64::try_from(current).expect("value numbers fit i64")
                            - i64::try_from(absolute(value)).expect("value numbers fit i64");
                        ops.extend([signed(distance), u64::from(block)]);
                    }
                    w.record(code::INST_PHI, &ops);
                }
                Instruction::Branch(target) => w.record(code::INST_BR, &[u64::from(*target)]),
                Instruction::CondBranch(condition, yes, no) => {
                    w.record(code::INST_BR, &[u64::from(*yes), u64::from(*no), rel(*condition)]);
                }
                Instruction::Return(None) => w.record(code::INST_RET, &[]),
                Instruction::Return(Some(value)) => w.record(code::INST_RET, &[rel(*value)]),
                Instruction::Unreachable => w.record(code::INST_UNREACHABLE, &[]),
                Instruction::Alloca(ty, count, align) => {
                    let count_ty = self.constants[count.0 as usize].ty();
                    // The allocated type, the count's type, the count, and the
                    // alignment with the explicit-type flag (bit 6).
                    w.record(
                        code::INST_ALLOCA,
                        &[
                            u64::from(ty.0),
                            u64::from(count_ty.0),
                            self.global(Value::Constant(*count)),
                            u64::from(*align) | 1 << 6,
                        ],
                    );
                }
                Instruction::Load(ty, pointer, align) => {
                    w.record(code::INST_LOAD, &[rel(*pointer), u64::from(ty.0), u64::from(*align), 0]);
                }
                Instruction::Store(pointer, value, align) => {
                    w.record(code::INST_STORE, &[rel(*pointer), rel(*value), u64::from(*align), 0]);
                }
                Instruction::AtomicRmw(op, pointer, value) => {
                    // volatile no, seq_cst (6), across threads (1)
                    w.record(code::INST_ATOMICRMW, &[rel(*pointer), rel(*value), u64::from(*op), 0, 6, 1]);
                }
                Instruction::CmpXchg(pointer, compare, new) => {
                    // volatile no, seq_cst success, across threads, seq_cst failure, strong
                    w.record(code::INST_CMPXCHG, &[rel(*pointer), rel(*compare), rel(*new), 0, 6, 1, 6, 0]);
                }
                Instruction::GetElementPtr(inbounds, ty, operands) => {
                    let mut ops = vec![u64::from(*inbounds), u64::from(ty.0)];
                    ops.extend(operands.iter().map(|&o| rel(o)));
                    w.record(code::INST_GEP, &ops);
                }
            }
            if results[index].is_some() {
                current += 1;
            }
        }
        if let Some(node) = self.precise_node.filter(|_| !function.precise.is_empty()) {
            // Each attachment: the instruction's number in the function, then kind and node.
            w.enter(code::METADATA_ATTACHMENT_BLOCK, 3);
            for &at in &function.precise {
                w.record(code::MD_ATTACHMENT, &[u64::from(at), MD_KIND_PRECISE, u64::from(node.0)]);
            }
            w.exit();
        }
        w.exit();
    }
}

#[cfg(test)]
#[path = "tests/module.rs"]
mod tests;
