//! Writes the DXIL of `RWByteAddressBuffer u0; [numthreads(64,1,1)]
//! main(id) { u0.Store(id.x * 4, id.x); }` built directly, for checking with
//! `dxv` and `dxc -dumpbin`. Usage: minimal_compute <output.cso>
use tuxbox_dxil::container::{self, Binding, Compute};
use tuxbox_dxil::module::{Attr, BinOp, Constant, Instruction, Metadata, Module, Type, Value};

fn main() {
    let out = std::env::args().nth(1).expect("an output path");
    let mut m = Module::new();
    let void = m.ty(Type::Void);
    let i1 = m.ty(Type::Int(1));
    let i8 = m.ty(Type::Int(8));
    let i32 = m.ty(Type::Int(32));
    let i64 = m.ty(Type::Int(64));
    let i8p = m.ty(Type::Pointer(i8, 0));
    let handle = m.ty(Type::Struct(Some("dx.types.Handle".into()), vec![i8p]));
    let props = m.ty(Type::Struct(Some("dx.types.ResourceProperties".into()), vec![i32, i32]));
    let bind = m.ty(Type::Struct(Some("dx.types.ResBind".into()), vec![i32, i32, i32, i8]));
    let buffer = m.ty(Type::Struct(Some("struct.RWByteAddressBuffer".into()), vec![i32]));
    let buffer_ptr = m.ty(Type::Pointer(buffer, 0));
    let main_ty = m.ty(Type::Function(void, vec![]));
    let main_ptr = m.ty(Type::Pointer(main_ty, 0));
    let thread_ty = m.ty(Type::Function(i32, vec![i32, i32]));
    let store_ty = m.ty(Type::Function(void, vec![i32, handle, i32, i32, i32, i32, i32, i32, i8, i32]));
    let annotate_ty = m.ty(Type::Function(handle, vec![i32, handle, props]));
    let create_ty = m.ty(Type::Function(handle, vec![i32, bind, i32, i1]));

    let main = m.function("main", main_ty, &[]);
    let thread = m.function("dx.op.threadId.i32", thread_ty, &[Attr::NoUnwind, Attr::ReadNone]);
    let store = m.function("dx.op.rawBufferStore.i32", store_ty, &[Attr::NoUnwind]);
    let annotate = m.function("dx.op.annotateHandle", annotate_ty, &[Attr::NoUnwind, Attr::ReadNone]);
    let create = m.function("dx.op.createHandleFromBinding", create_ty, &[Attr::NoUnwind, Attr::ReadNone]);

    let int = |m: &mut Module, ty, v| Value::Constant(m.constant(Constant::Int(ty, v)));
    let c217 = int(&mut m, i32, 217);
    let c93 = int(&mut m, i32, 93);
    let c216 = int(&mut m, i32, 216);
    let c140 = int(&mut m, i32, 140);
    let c0 = int(&mut m, i32, 0);
    let c2 = int(&mut m, i32, 2);
    let c4 = int(&mut m, i32, 4);
    let c1_8 = int(&mut m, i8, 1);
    let false_ = Value::Constant(m.constant(Constant::Int(i1, 0)));
    let undef = Value::Constant(m.constant(Constant::Undef(i32)));
    let zero = m.constant(Constant::Int(i32, 0));
    let one8 = m.constant(Constant::Int(i8, 1));
    let bind_value = Value::Constant(m.constant(Constant::Aggregate(bind, vec![zero, zero, zero, one8])));
    let k4107 = m.constant(Constant::Int(i32, 4107));
    let props_value = Value::Constant(m.constant(Constant::Aggregate(props, vec![k4107, zero])));

    m.define(
        main,
        vec![vec![
            (Instruction::Call(create, vec![c217, bind_value, c0, false_]), Some(handle)),
            (Instruction::Call(thread, vec![c93, c0]), Some(i32)),
            (Instruction::Binary(BinOp::Shl, Value::Result(1), c2), Some(i32)),
            (Instruction::Call(annotate, vec![c216, Value::Result(0), props_value]), Some(handle)),
            (
                Instruction::Call(
                    store,
                    vec![
                        c140,
                        Value::Result(3),
                        Value::Result(2),
                        undef,
                        Value::Result(1),
                        undef,
                        undef,
                        undef,
                        c1_8,
                        c4,
                    ],
                ),
                Some(void),
            ),
            (Instruction::Return(None), None),
        ]],
    );

    // Metadata: versions, shader model, the UAV, and the entry point.
    let md_int = |m: &mut Module, ty, v| {
        let c = m.constant(Constant::Int(ty, v));
        m.metadata(Metadata::Value(ty, Value::Constant(c)))
    };
    let one = md_int(&mut m, i32, 1);
    let six = md_int(&mut m, i32, 6);
    let version = m.metadata(Metadata::Node(vec![Some(one), Some(six)]));
    let nine = md_int(&mut m, i32, 9);
    let valver = m.metadata(Metadata::Node(vec![Some(one), Some(nine)]));
    let cs = m.metadata(Metadata::String("cs".into()));
    let model = m.metadata(Metadata::Node(vec![Some(cs), Some(six), Some(six)]));
    let zero_md = md_int(&mut m, i32, 0);
    let undef_buffer = m.constant(Constant::Undef(buffer_ptr));
    let buffer_md = m.metadata(Metadata::Value(buffer_ptr, Value::Constant(undef_buffer)));
    let empty = m.metadata(Metadata::String(String::new()));
    let eleven = md_int(&mut m, i32, 11);
    let false_md = md_int(&mut m, i1, 0);
    let uav = m.metadata(Metadata::Node(vec![
        Some(zero_md),
        Some(buffer_md),
        Some(empty),
        Some(zero_md),
        Some(zero_md),
        Some(one),
        Some(eleven),
        Some(false_md),
        Some(false_md),
        Some(false_md),
        None,
    ]));
    let uavs = m.metadata(Metadata::Node(vec![Some(uav)]));
    let resources = m.metadata(Metadata::Node(vec![None, Some(uavs), None, None]));
    let main_md = m.metadata(Metadata::Value(main_ptr, Value::Function(main)));
    let name = m.metadata(Metadata::String("main".into()));
    let sixty_four = md_int(&mut m, i32, 64);
    let threads = m.metadata(Metadata::Node(vec![Some(sixty_four), Some(one), Some(one)]));
    let four = md_int(&mut m, i32, 4);
    let flags = {
        let c = m.constant(Constant::Int(i64, 16));
        m.metadata(Metadata::Value(i64, Value::Constant(c)))
    };
    let properties = m.metadata(Metadata::Node(vec![Some(zero_md), Some(flags), Some(four), Some(threads)]));
    let entry = m.metadata(Metadata::Node(vec![Some(main_md), Some(name), None, Some(resources), Some(properties)]));
    m.named_metadata("dx.version", vec![version]);
    m.named_metadata("dx.valver", vec![valver]);
    m.named_metadata("dx.shaderModel", vec![model]);
    m.named_metadata("dx.resources", vec![resources]);
    m.named_metadata("dx.entryPoints", vec![entry]);

    let bitcode = m.bitcode();
    let compute = Compute {
        threads: [64, 1, 1],
        wave: (0, u32::MAX),
        bindings: vec![Binding { class: 7, space: 0, lower: 0, upper: 0, kind: 11, flags: 0 }],
        features: 0,
    };
    std::fs::write(out, container::compute(&bitcode, (6, 6), &compute, "main")).expect("write");
}
