use super::{Emitter, Res};
use crate::rdna2::disassemble;
use crate::{ShaderExtract, Stage};

fn compute_extract(words: &[u32]) -> ShaderExtract {
    let mut isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    isa.extend_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm
    ShaderExtract {
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        stage: Stage::Compute,
        shader_model: (6, 0),
        required_features: None,
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: Vec::new(),
        entry: Some("main".into()),
        isa_data: isa.clone(),
        isa,
        isa_offset_in_fssm: 0,
        psv_threads: Some([64, 1, 1]),
        isa_preamble: [0, 64, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: false,
        has_root_sig: false,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

fn mimg_word(op: u32, dmask: u32) -> [u32; 2] {
    [
        0xf000_0000 | ((op & 0x7f) << 18) | (1 << 3) | ((dmask & 0xf) << 8) | (op >> 7) | (1 << 13),
        0x0002_0200, // vaddr v0, vdata v2, srsrc s[0:7], ssamp s[8:15]
    ]
}

fn mubuf_word(op: u32, offen: bool) -> [u32; 2] {
    let flags = u32::from(offen) << 12 | (1 << 14); // OFFEN + GLC
    [0xe000_0000 | ((op & 0xff) << 18) | flags, 0x8002_0402] // vdata v4, vaddr v2, soffset 0
}

fn mtbuf_word(op: u32, dfmt: u32) -> [u32; 2] {
    [0xe800_0000 | ((op & 7) << 16) | (1 << 12) | ((dfmt & 0x7f) << 19), 0x8002_0402 | ((op >> 3) << 21)]
}

fn flat_word(op: u32) -> [u32; 2] {
    [0xdc00_0000 | ((op & 0x7f) << 18) | (1 << 16), 0x067f_0402] // vdst v6, vdata v4, vaddr v2, saddr null
}

#[test]
fn image_atomic_gap_ops_emit_interlocked_or_cas() {
    for (op, dmask, needle) in [
        (15u32, 1u32, "InterlockedExchange("),
        (18, 1, "(0u - v2)"),
        (20, 1, "min(asint("),
        (22, 1, "max(asint("),
        (24, 1, "InterlockedAnd("),
        (26, 1, "InterlockedXor("),
        (27, 1, ">= v2 ?"),
        (28, 1, "== 0u ||"),
        (29, 3, "asfloat("),
        (30, 1, "tb_min("),
        (31, 1, "tb_max("),
    ] {
        let ex = compute_extract(&mimg_word(op, dmask));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.res.insert(0, vec![Res::Uav(0, 1)]);
        em.uav.insert(0, 1);
        em.uav_uint.insert(0);
        em.emit_mimg(0, &insns[0]).expect(&insns[0].mnemonic);
        assert!(em.body.contains(needle), "{}: {}", insns[0].mnemonic, em.body);
    }
}

#[test]
fn mubuf_and_mtbuf_gap_ops_emit_cleanly() {
    // buffer_atomic_csub (52), fcmpswap (62), fmin (63), fmax (64)
    for (op, needle) in [(52u32, "< v4 ? 0u"), (62, "asfloat("), (63, "tb_min("), (64, "tb_max(")] {
        let ex = compute_extract(&mubuf_word(op, true));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw.insert((true, 0));
        em.res.insert(0, vec![Res::Raw(0, true)]);
        em.emit_mubuf(0, &insns[0]).expect(&insns[0].mnemonic);
        assert!(em.body.contains(needle), "{}: {}", insns[0].mnemonic, em.body);
    }

    // 64-bit buffer_atomic_add_x2 (82) and buffer_atomic_cmpswap_x2 (81) set uses_int64_atomics.
    for (op, needle) in
        [(82u32, "raw_ubuf0.InterlockedAdd64("), (81, "raw_ubuf0.InterlockedCompareExchange64("), (94, "tb_f64_eq(")]
    {
        let ex = compute_extract(&mubuf_word(op, true));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw.insert((true, 0));
        em.res.insert(0, vec![Res::Raw(0, true)]);
        em.emit_mubuf(0, &insns[0]).expect(&insns[0].mnemonic);
        assert!(em.uses_int64_atomics);
        assert!(em.body.contains(needle), "{}: {}", insns[0].mnemonic, em.body);
    }

    // D16 buffer loads/stores on raw and typed UAVs.
    for op in [32u32, 33, 34, 35, 36, 37, 25, 27] {
        let ex = compute_extract(&mubuf_word(op, true));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw.insert((true, 0));
        em.res.insert(0, vec![Res::Raw(0, true)]);
        em.emit_mubuf(0, &insns[0]).expect(&insns[0].mnemonic);
    }

    // Typed buffer store/load D16 (MTBUF op 7=store_xyzw, 9=load_d16_xy, 15=store_d16_xyzw).
    for op in [7u32, 9, 15] {
        let ex = compute_extract(&mtbuf_word(op, 69));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw.insert((true, 0));
        em.res.insert(0, vec![Res::Raw(0, true)]);
        em.emit_mtbuf(0, &insns[0]).expect(&insns[0].mnemonic);
        assert!(!em.body.is_empty());
    }
}

#[test]
fn proven_flat_and_global_ops_emit_and_unproven_stays_refused() {
    for (op, needle) in [
        (8u32, "raw_ubuf0.Load("),
        (9, "asint("),
        (28, "raw_ubuf0.Store("),
        (33, "& 0xffffu"),
        (22, "WaveGetLaneIndex()"),
        (23, "WaveGetLaneIndex()"),
        (50, "raw_ubuf0.InterlockedAdd("),
        (52, "< v4 ? 0u"),
        (82, "raw_ubuf0.InterlockedAdd64("),
    ] {
        let ex = compute_extract(&flat_word(op));
        let insns = disassemble(&ex.isa);
        let mut em = Emitter::new(&ex, insns.clone());
        em.raw.insert((true, 0));
        em.res.insert(0, vec![Res::Raw(0, true)]);
        em.pointer_loads.insert(0, 0);
        em.emit_flat(0, &insns[0]).expect(&insns[0].mnemonic);
        assert!(em.body.contains(needle), "{}: {}", insns[0].mnemonic, em.body);
    }

    // Without a proven buffer address, flat/global stores and atomics must stay refused.
    let err = crate::hlsl::translate(&compute_extract(&flat_word(28)))
        .err()
        .expect("unproven flat_store_dword must be refused");
    assert!(err.contains("no proven buffer address"), "{err}");
}
