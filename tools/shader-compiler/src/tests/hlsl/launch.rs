use crate::meta::SigElement;
use crate::{ShaderExtract, Stage};

/// FSSM with user-data rows, no used-resource rows, and `SPI_PS_INPUT_ENA`.
fn fssm(user: &[[u32; 5]], enabled: u32) -> Vec<u8> {
    let mut program = vec![0u8; 0x260];
    program[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    program[0x248..0x24c].copy_from_slice(&enabled.to_le_bytes());
    for (rows, field, count) in [(user, 0xe8, 0xf8), (&[][..], 0xf0, 0xfc)] {
        let offset = (program.len() - 16) as u64;
        program[field..field + 8].copy_from_slice(&offset.to_le_bytes());
        program[count..count + 4].copy_from_slice(&(rows.len() as u32).to_le_bytes());
        program.extend(rows.iter().flatten().copied().flat_map(u32::to_le_bytes));
    }
    let size = (program.len() - 16) as u32;
    program[8..12].copy_from_slice(&size.to_le_bytes());
    program
}

/// A root-less pixel program: a descriptor table in s8, one root constant in s9
/// that no used-resource row names, so nothing binds it, and the fragment
/// position's x and y after the barycentrics.
fn pixel(words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = words.iter().chain(&[0xbf81_0000]).flat_map(|w| w.to_le_bytes()).collect();
    let element = |name: &str, sysval, comp_type, rw_mask| SigElement {
        interpolation: None,
        name: name.into(),
        index: 0,
        sysval,
        comp_type,
        register: 0,
        mask: 15,
        rw_mask,
    };
    ShaderExtract {
        stage: Stage::Pixel,
        shader_model: (6, 0),
        required_features: None,
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: fssm(&[[3, 0, 1, 0, 0x008], [0, 0, 1, 7, 0x109]], 0x302),
        entry: Some("main".into()),
        isa_data: isa.clone(),
        isa,
        isa_offset_in_fssm: 0,
        psv_threads: None,
        flat_inputs: Vec::new(),
        flat_outputs: Vec::new(),
        half_inputs: Vec::new(),
        isa_preamble: [0, 64, 1, 1],
        has_input_sig: true,
        has_output_sig: true,
        has_psv0: false,
        has_root_sig: false,
        input_sig: vec![element("SV_Position", 1, 3, 3)],
        output_sig: vec![element("SV_Target", 64, 1, 15)],
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

fn header(words: &[u32]) -> String {
    let hlsl = crate::hlsl::translate(&pixel(words)).expect("translates").hlsl;
    hlsl.lines().take(3).filter(|l| l.starts_with("// unsupplied")).collect()
}

#[test]
fn launch_registers_nothing_supplies_are_named() {
    // v_mov_b32 v4, s9; v_mov_b32 v5, v2; v_mov_b32 v6, s10; exp mrt0 v4, v5, v6, v6 done vm.
    // s9 is the unbound root constant and s10 the primitive mask after the user data.
    let words = [0x7e08_0209, 0x7e0a_0302, 0x7e0c_020a, 0xf800_180f, 0x0606_0504];
    assert_eq!(header(&words), "// unsupplied launch registers: s9 s10");
}

#[test]
fn supplied_and_bound_launch_registers_are_not_named() {
    // v_mov_b32 v4, v2; v_mov_b32 v5, v3; s_mov_b32 s0, s8; s_mov_b32 s1, s10; s_mov_b32 m0, s1;
    // v_mov_b32 v6, s2; exp mrt0 v4, v5, v4, v4 done vm. The position is supplied, s8 is the
    // descriptor table, the primitive mask only reaches M0, and s2 is below the user data.
    let words =
        [0x7e08_0302, 0x7e0a_0303, 0xbe80_0308, 0xbe81_030a, 0xbefc_0301, 0x7e0c_0202, 0xf800_180f, 0x0404_0504];
    assert_eq!(header(&words), "");
}

#[test]
fn a_primitive_mask_overwritten_by_a_wide_load_only_reaches_m0() {
    // s_mov_b32 s1, s10; s_mov_b32 m0, s1; s_load_dwordx4 s[8:11], s[2:3], 0x0; v_mov_b32 v4, s10.
    // s10 is read again only after the load writes it.
    let words: [u32; 5] = [0xbe81_030a, 0xbefc_0301, 0xf408_0201, 0xfa00_0000, 0x7e08_020a];
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let insns = crate::rdna2::disassemble(&isa);
    assert!(super::only_reaches_m0(&insns, 10));
    // Without the load, v_mov_b32 v4, s10 reads the mask itself.
    assert!(!super::only_reaches_m0(&[insns[0].clone(), insns[1].clone(), insns[3].clone()], 10));
}
