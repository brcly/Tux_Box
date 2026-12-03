//! Heap image stores in every UAV dimension, and D16 / A16 `image_store_mip`.

use super::{Emitter, Enc, Insn, Opnd, Res};
use crate::{ShaderExtract, Stage};

fn compute_extract() -> ShaderExtract {
    ShaderExtract {
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        stage: Stage::Compute,
        shader_model: (6, 6),
        required_features: Some(1 << 25),
        entry: Some("main".into()),
        isa: Vec::new(),
        isa_data: Vec::new(),
        isa_offset_in_fssm: 0,
        isa_preamble: [0, 64, 1, 1],
        fssm: Vec::new(),
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        psv_threads: None,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        primitive_sig: Vec::new(),
        has_input_sig: false,
        has_output_sig: false,
        has_root_sig: false,
        has_psv0: false,
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        root_sig: None,
    }
}

fn vop1(offset: usize, mnemonic: &str, dst: u8, src: Opnd) -> Insn {
    Insn {
        offset,
        enc: Enc::Vop1,
        op: 0,
        mnemonic: mnemonic.into(),
        dst: vec![Opnd::Vgpr(dst)],
        src: vec![src],
        aux: Default::default(),
        dwords: 1,
        raw: vec![0],
    }
}

fn vop2(offset: usize, mnemonic: &str, dst: u8, src0: Opnd, src1: Opnd) -> Insn {
    Insn {
        offset,
        enc: Enc::Vop2,
        op: 0,
        mnemonic: mnemonic.into(),
        dst: vec![Opnd::Vgpr(dst)],
        src: vec![src0, src1],
        aux: Default::default(),
        dwords: 1,
        raw: vec![0],
    }
}

fn mimg(offset: usize, mnemonic: &str, dim: i64, mask: u8, d16: bool, a16: bool, vdata: u8, addr0: u8) -> Insn {
    let mut word1 = 0u32;
    if a16 {
        word1 |= 1 << 30;
    }
    if d16 {
        word1 |= 1 << 31;
    }
    let mut ins = Insn {
        offset,
        enc: Enc::Mimg,
        op: 0,
        mnemonic: mnemonic.into(),
        dst: vec![Opnd::Vgpr(vdata)],
        src: vec![Opnd::Vgpr(addr0), Opnd::Sgpr(8), Opnd::Sgpr(12)],
        aux: Default::default(),
        dwords: 2,
        raw: vec![0, word1],
    };
    ins.aux.imm = dim;
    ins.aux.mask = mask;
    ins
}

#[test]
fn image_store_mip_d16_and_heap_stores_translate_cleanly() {
    // A packed A16 zero in the mip half is enough, even when the move is not adjacent.
    let insns_a16 = vec![
        vop2(0, "v_and_b32_e32", 3, Opnd::Literal(0xffff), Opnd::Vgpr(9)),
        vop1(4, "v_mov_b32", 4, Opnd::Vgpr(4)),
        mimg(8, "image_store_mip", 5, 0xf, false, true, 0, 2),
    ];
    let ex = compute_extract();
    let mut em1 = Emitter::new(&ex, insns_a16);
    em1.uav.insert(0, 5);
    em1.res.insert(2, vec![Res::Uav(0, 5)]);
    let store = em1.insns[2].clone();
    em1.emit_mimg(2, &store).unwrap();
    assert!(em1.body.contains("uav0[uint3("), "{}", em1.body);

    let mut bad_a16 = em1.insns.clone();
    bad_a16[0] = vop1(0, "v_mov_b32", 3, Opnd::Literal(0x0001_0000));
    let mut em_bad = Emitter::new(&ex, bad_a16);
    em_bad.uav.insert(0, 5);
    em_bad.res.insert(2, vec![Res::Uav(0, 5)]);
    let store = em_bad.insns[2].clone();
    let refused = em_bad.emit_mimg(2, &store).unwrap_err();
    assert!(refused.contains("statically zero relative mip"), "{refused}");

    // D16 integer image_store unpacks sign-extended halves.
    let insns_d16 = vec![vop1(0, "v_mov_b32", 4, Opnd::ConstInt(1)), mimg(4, "image_store", 1, 0x3, true, false, 0, 2)];
    let mut em2 = Emitter::new(&ex, insns_d16);
    em2.uav.insert(0, 1);
    em2.img_ty.insert((true, 0), 2);
    em2.res.insert(1, vec![Res::Uav(0, 1)]);
    let store = em2.insns[1].clone();
    em2.emit_mimg(1, &store).unwrap();
    assert!(
        em2.body.contains(
            "int4((asint(((v0 >> 0u) & 0xffffu) << 16) >> 16), (asint(((v0 >> 16u) & 0xffffu) << 16) >> 16), 0, 0)"
        ),
        "{}",
        em2.body
    );

    // Direct-heap image_store_mip: 3D, D16 float, statically zero mip.
    let insns_heap = vec![
        vop1(0, "v_cvt_pkrtz_f16_f32", 0, Opnd::Vgpr(10)),
        vop1(4, "v_mov_b32", 7, Opnd::ConstInt(0)),
        mimg(8, "image_store_mip", 2, 0xf, true, false, 0, 4),
    ];
    let mut em3 = Emitter::new(&ex, insns_heap);
    em3.compute_heap = true;
    em3.res.insert(2, vec![Res::HeapTexture(8, 2)]);
    em3.infer_tbuf_types();
    assert_eq!(em3.heap_store_ty.get(&2), Some(&0));
    let store = em3.insns[2].clone();
    em3.emit_mimg(2, &store).unwrap();
    assert!(em3.body.contains("tb_heap_rwt3_8[uint3(v4, v5, v6)] ="), "{}", em3.body);
    assert!(em3.body.contains("f16tof32("), "{}", em3.body);
}

/// A D16 typed load packs two 16-bit channels into each register. Through a heap
/// view read as integers it once wrote one channel per register, so `_d16_xy`
/// overwrote the register after its destination.
#[test]
fn heap_d16_typed_load_with_an_integer_view_packs_channels() {
    let ex = compute_extract();
    for (mnemonic, want, not_written) in [
        ("buffer_load_format_d16_xy", "((t0.x & 0xffffu) | (t0.y << 16))", "v5 ="),
        ("buffer_load_format_d16_xyzw", "((t0.z & 0xffffu) | (t0.w << 16))", "v6 ="),
        ("buffer_load_format_d16_hi_x", "((v4 & 0xffffu) | ((t0.x & 0xffffu) << 16))", "v5 ="),
    ] {
        let mut load = Insn {
            offset: 0,
            enc: Enc::Mubuf,
            op: 0,
            mnemonic: mnemonic.into(),
            dst: vec![Opnd::Vgpr(4)],
            src: vec![Opnd::Vgpr(0), Opnd::Sgpr(8), Opnd::ConstInt(0)],
            aux: Default::default(),
            dwords: 2,
            raw: vec![0, 0],
        };
        load.aux.mask = 2; // IDXEN
        let mut em = Emitter::new(&ex, vec![load.clone()]);
        em.res.insert(0, vec![Res::HeapRaw(8)]);
        em.heap_load_ty.insert(0, [false, true, false]);
        em.heap_typed_load(0, &load, 8).unwrap();
        assert!(em.body.contains(want), "{mnemonic}\n{}", em.body);
        assert!(!em.body.contains(not_written), "{mnemonic}\n{}", em.body);
    }
}
