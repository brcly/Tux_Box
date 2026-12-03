use super::*;

#[test]
fn types_are_added_once() {
    let mut m = Module::new();
    let a = m.ty(Type::Int(32));
    let b = m.ty(Type::Int(32));
    assert_eq!(a, b);
    assert_ne!(a, m.ty(Type::Int(8)));
}

#[test]
fn bitcode_starts_with_the_magic_and_a_module_block() {
    let mut m = Module::new();
    let void = m.ty(Type::Void);
    let main_ty = m.ty(Type::Function(void, vec![]));
    let main = m.function("main", main_ty, &[]);
    m.define(main, vec![vec![(Instruction::Return(None), None)]]);
    let bc = m.bitcode();
    assert_eq!(&bc[..4], b"BC\xc0\xde");
    assert_eq!(bc.len() % 4, 0);
}
