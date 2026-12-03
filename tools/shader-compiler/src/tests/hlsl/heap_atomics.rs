//! 32-bit image atomics on table and heap UAVs, buffer atomics through a heap
//! descriptor, and direct-heap sampling and integer texel loads in every
//! dimension. Each case lowers one real RDNA2 encoding.

use super::{Emitter, Res};
use crate::rdna2::disassemble;
use crate::{ShaderExtract, Stage};

fn compute_extract(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        flat_inputs: Vec::new(),
        half_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        stage: Stage::Compute,
        shader_model: (6, 6),
        required_features: Some(1 << 25),
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: Vec::new(),
        entry: Some("main".into()),
        isa_data: isa.clone(),
        isa,
        isa_offset_in_fssm: 0,
        psv_threads: None,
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

/// First dword of a MIMG instruction: opcode, GLC, DMASK and dimension.
fn mimg(op: u32, glc: bool, dmask: u32, dim: u32) -> u32 {
    0xf000_0000 | (op << 18) | (u32::from(glc) << 13) | (dmask << 8) | (dim << 3)
}

/// Address v20.., data v24.., resource s[8:15], sampler s0.
const ATOMIC_OPERANDS: u32 = 0x0002_1814;

fn lower_mimg(words: [u32; 2], configure: impl FnOnce(&mut Emitter)) -> Result<(String, String), String> {
    let all = [words[0], words[1], 0xbf81_0000];
    let ex = compute_extract(&all);
    let insns = disassemble(&ex.isa);
    let mnemonic = insns[0].mnemonic.clone();
    let mut em = Emitter::new(&ex, insns.clone());
    configure(&mut em);
    em.emit_mimg(0, &insns[0])?;
    Ok((mnemonic, em.body))
}

fn table_atomic(op: u32, glc: bool, dmask: u32) -> Result<(String, String), String> {
    lower_mimg([mimg(op, glc, dmask, 1), ATOMIC_OPERANDS], |em| {
        em.uav.insert(0, 1);
        em.uav_uint.insert(0);
        em.res.insert(0, vec![Res::Uav(0, 1)]);
    })
}

#[test]
fn table_image_atomics_cover_every_32_bit_operation() {
    let target = "uav0[uint2(v20, v21)]";
    for (op, name, expect) in [
        (0x11, "image_atomic_add", format!("InterlockedAdd({target}, v24, t0);")),
        (0x12, "image_atomic_sub", format!("InterlockedAdd({target}, (0u - v24), t0);")),
        (0x15, "image_atomic_umin", format!("InterlockedMin({target}, v24, t0);")),
        (0x17, "image_atomic_umax", format!("InterlockedMax({target}, v24, t0);")),
        (0x18, "image_atomic_and", format!("InterlockedAnd({target}, v24, t0);")),
        (0x19, "image_atomic_or", format!("InterlockedOr({target}, v24, t0);")),
        (0x1a, "image_atomic_xor", format!("InterlockedXor({target}, v24, t0);")),
        (0x0f, "image_atomic_swap", format!("InterlockedExchange({target}, v24, t0);")),
    ] {
        let (mnemonic, body) = table_atomic(op, true, 1).unwrap();
        assert_eq!(mnemonic, name);
        assert!(body.contains(&format!("if (exec_lo & 1u) {expect}")), "{name}: {body}");
        // GLC returns the previous texel in the data register.
        assert!(body.contains("v24 = t0") || body.contains("= t0;"), "{name}: {body}");
    }
    for (op, name, update) in [
        (0x14, "image_atomic_smin", "asuint(min(asint(old0), asint(v24)))"),
        (0x16, "image_atomic_smax", "asuint(max(asint(old0), asint(v24)))"),
        (0x1b, "image_atomic_inc", "old0 >= v24 ? 0u : old0 + 1u"),
        (0x1c, "image_atomic_dec", "(old0 == 0u || old0 > v24) ? v24 : old0 - 1u"),
    ] {
        let (mnemonic, body) = table_atomic(op, false, 1).unwrap();
        assert_eq!(mnemonic, name);
        assert!(body.contains("[allow_uav_condition] do { old0 = t0;"), "{name}: {body}");
        assert!(body.contains(&format!("InterlockedCompareExchange({target}, old0, {update}, t0)")), "{name}: {body}");
    }
    let (mnemonic, body) = table_atomic(0x10, true, 3).unwrap();
    assert_eq!(mnemonic, "image_atomic_cmpswap");
    assert!(body.contains(&format!("InterlockedCompareExchange({target}, v25, v24, t0);")), "{body}");
    // Only the 32-bit forms with the right DMASK translate; a two-word add on a
    // 2D UAV is the visibility-buffer shape, which needs its own proof.
    assert!(table_atomic(0x11, false, 3).unwrap_err().contains("two-word visibility atomic"));
    assert!(table_atomic(0x11, false, 2).unwrap_err().contains("two-word binding"));
    assert!(table_atomic(0x10, false, 1).unwrap_err().contains("DMASK=3"));
}

#[test]
fn heap_image_atomics_use_a_scalar_uint_view_per_dimension() {
    for (dim, view, local, coords) in [
        (0, "RWTexture1D<uint>", "tb_heap_rwt1su_8", "v20"),
        (1, "RWTexture2D<uint>", "tb_heap_rwt2su_8", "uint2(v20, v21)"),
        (2, "RWTexture3D<uint>", "tb_heap_rwt3su_8", "uint3(v20, v21, v22)"),
        (4, "RWTexture1DArray<uint>", "tb_heap_rwt1asu_8", "uint2(v20, v21)"),
        (5, "RWTexture2DArray<uint>", "tb_heap_rwt2asu_8", "uint3(v20, v21, v22)"),
    ] {
        let (_, body) = lower_mimg([mimg(0x11, false, 1, dim), ATOMIC_OPERANDS], |em| {
            em.compute_heap = true;
            em.res.insert(0, vec![Res::HeapTexture(8, dim)]);
        })
        .unwrap();
        assert!(body.contains(&format!("{local} = ResourceDescriptorHeap[s8];")), "dim {dim}: {body}");
        assert!(body.contains(&format!("InterlockedAdd({local}[{coords}], v24, t0);")), "dim {dim}: {body}");
        let _ = view;
    }
    let (_, body) = lower_mimg([mimg(0x10, true, 3, 1), ATOMIC_OPERANDS], |em| {
        em.compute_heap = true;
        em.res.insert(0, vec![Res::HeapTexture(8, 1)]);
    })
    .unwrap();
    assert!(body.contains("InterlockedCompareExchange(tb_heap_rwt2su_8[uint2(v20, v21)], v25, v24, t0);"), "{body}");
    // 16-bit data and cube views have no atomic form.
    let d16 = lower_mimg([mimg(0x11, false, 1, 1), ATOMIC_OPERANDS | 0x8000_0000], |em| {
        em.compute_heap = true;
        em.res.insert(0, vec![Res::HeapTexture(8, 1)]);
    });
    assert!(d16.unwrap_err().contains("D16"));
}

#[test]
fn heap_buffer_atomics_address_the_descriptor_through_the_stride_table() {
    // buffer_atomic_add v4, v2, s[8:11], 0 idxen
    let words = [0xe0c8_2000u32, 0x8002_0402, 0xbf81_0000];
    let ex = compute_extract(&words);
    let insns = disassemble(&ex.isa);
    assert_eq!(insns[0].mnemonic, "buffer_atomic_add");
    let mut em = Emitter::new(&ex, insns.clone());
    em.heap_strides = true;
    em.res.insert(0, vec![Res::HeapRaw(8)]);
    em.emit_mubuf(0, &insns[0]).unwrap();
    assert!(em.body.contains("tb_heap_raww_8 = ResourceDescriptorHeap[s8];"), "{}", em.body);
    assert!(em.body.contains("tb_heap_strides.Load(s8 * 4u)"), "{}", em.body);
    assert!(em.body.contains("tb_heap_raww_8.InterlockedAdd(raw_addr0, v4, t"), "{}", em.body);
    // Indexed access without the stride table still has no byte address.
    let mut bare = Emitter::new(&ex, insns.clone());
    bare.res.insert(0, vec![Res::HeapRaw(8)]);
    assert!(bare.emit_mubuf(0, &insns[0]).unwrap_err().contains("descriptor stride"));
}

#[test]
fn heap_sampling_and_integer_loads_reach_every_dimension() {
    // image_sample_lz v18, v[7:9], s[8:15], s[0:3] in each dimension.
    for (dim, local) in [(0, "tb_heap_t1_8"), (2, "tb_heap_t3_8"), (4, "tb_heap_t1a_8")] {
        let (mnemonic, body) = lower_mimg([mimg(0x27, false, 1, dim), 0x0002_1207], |em| {
            em.compute_heap = true;
            em.res.insert(0, vec![Res::HeapTexture(8, dim), Res::Samp(0)]);
        })
        .unwrap();
        assert_eq!(mnemonic, "image_sample_lz");
        assert!(body.contains(&format!("{local}.SampleLevel(")), "dim {dim}: {body}");
    }
    // image_load v0, v[4:6], s[8:15]: an integer texel type selects the integer view.
    for (seen, local, cast) in [
        ([false, true, false], "tb_heap_t3u_8", "v0 = (t0.x);"),
        ([false, false, true], "tb_heap_t3i_8", "v0 = (uint)(t0.x);"),
    ] {
        let (_, body) = lower_mimg([mimg(0x00, false, 1, 2), 0x0002_0004], |em| {
            em.compute_heap = true;
            em.heap_load_ty.insert(0, seen);
            em.res.insert(0, vec![Res::HeapTexture(8, 2)]);
        })
        .unwrap();
        assert!(body.contains(&format!("{local}.Load(int4((int)v4, (int)v5, (int)v6, 0))")), "{body}");
        assert!(body.contains(cast), "{body}");
    }
}
