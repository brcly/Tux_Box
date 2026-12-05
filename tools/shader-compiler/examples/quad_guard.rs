//! Pixel programs that branch on a count over the quad, for GPU readback.
//!
//! Each counts the helper pixels of its quad with two FI=1 quad moves and
//! integer adds, as the console compiler does under whole-quad mode, and
//! branches on the count. The value they work on comes from `SV_Position`, so
//! the four pixels of a quad differ. Exports are exact unsigned integers.
//!
//! # Boundaries
//!
//! This example builds synthetic shader metadata and ISA and delegates
//! translation to `tuxbox_xshader`. It prints translated HLSL on stdout, or the
//! refusal on stderr with status 1.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};

/// Build the pixel program for `variant`.
///
/// - `counted`: where the quad has no helper pixel, the sum of the value over
///   the quad; otherwise the pixel's own value. Exports the result, whether the
///   quad had a helper, the pixel's own helper flag and the value.
/// - `vestigial`: the same guard around a quad sum of zero, which leaves zero
///   on both arms. Exports that result and the value.
/// - `one-row`: the count compares one row with itself, so the guard differs
///   within a quad. It must be refused.
fn shader(variant: &str) -> ShaderExtract {
    let mut words = vec![
        0xbe88047eu32, // s_mov_b64 s[8:9], exec: keep the raster coverage.
        0xbefe0a7e,    // s_wqm_b64 exec, exec: whole quads.
        0x7e040f02,
        0x7e060f03, // Pixel X and Y as unsigned integers.
        0x34060685,
        0x4a080702, // v4 = x + (y << 5).
        0x4a0808ff,
        99,         // f(x, y) = 99 + x + 32 * y.
        0x8a90087e, // s_andn2_b64 s[16:17], exec, s[8:9]: the helper pixels.
        0xd501000c,
        0x00410280, // v_cndmask_b32 v12, 0, 1, s[16:17]: 1 on a helper pixel.
        0x7e0e02fa,
        0xff0cb10c, // v7 = X(v12).
        0x4a100f0c, // v8 = v12 + v7: this row's helpers.
    ];
    if variant == "one-row" {
        words.push(0x7e1a0308); // v13 = v8: this row again.
    } else {
        words.extend([0x7e1a02fa, 0xff0c4e08]); // v13 = Y(v8): the other row's.
    }
    words.extend([
        0x4c0c1a80, // v6 = 0 - v13.
        0x7d8a0d08, // v_cmp_ne_u32 vcc, v8, v6: the quad has a helper pixel.
    ]);
    match variant {
        "counted" | "one-row" => words.extend([
            0xbf870007, // s_cbranch_vccnz to the own-value arm.
            0x7e1002fa, 0xff0cb104, // v8 = X(v4).
            0x4a100908, // v8 = v8 + v4.
            0x7e1a02fa, 0xff0c4e08, // v13 = Y(v8).
            0x4a101b08, // v8 = v8 + v13: the value summed over the quad.
            0xbf820001, // s_branch over the own-value arm.
            0x7e100304, // v8 = v4.
            0xd5010005, 0x01a90280, // v_cndmask_b32 v5, 0, 1, vcc: the arm taken.
            0x87fe087e, // Back to the raster coverage for the export.
            0xf800180f, 0x040c0508, // Export v8, v5, v12, v4 as uint RGBA.
        ]),
        "vestigial" => words.extend([
            0x7e140280, // v10 = 0.
            0xbf870009, // s_cbranch_vccnz over the quad sum.
            0x7e140280, // v10 = 0.
            0x7e1402fa, 0xff0cb10a, // v10 = X(v10).
            0x7e1602fa, 0xff0c4e0a, // v11 = Y(v10).
            0x0614150b, // v_add_f32 v10, v11, v10.
            0x7c021480, // v_cmp_lt_f32 vcc, 0, v10.
            0xd501000a, 0x01a98280, // v_cndmask_b32 v10, 0, -1, vcc.
            0x87fe087e, // Back to the raster coverage for the export.
            0xf800180f, 0x040a0a0a, // Export v10, v10, v10, v4 as uint RGBA.
        ]),
        _ => panic!("variant must be counted, vestigial or one-row"),
    }
    words.push(0xbf810000); // s_endpgm.
    let isa: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ShaderExtract {
        stage: Stage::Pixel,
        shader_model: (6, 6),
        required_features: None,
        bitcode_stripped: true,
        fspx_config: None,
        ps09_pixel_inputs: None,
        fssm: Vec::new(),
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
        input_sig: vec![tuxbox_xshader::meta::SigElement {
            interpolation: None,
            name: "SV_Position".into(),
            index: 0,
            sysval: 1,
            comp_type: 3,
            register: 0,
            mask: 15,
            rw_mask: 15,
        }],
        output_sig: vec![tuxbox_xshader::meta::SigElement {
            interpolation: None,
            name: "SV_Target".into(),
            index: 0,
            sysval: 64,
            comp_type: 1,
            register: 0,
            mask: 15,
            rw_mask: 15,
        }],
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: None,
    }
}

/// Translate the `counted`, `vestigial` or `one-row` command-line variant.
fn main() {
    let variant = std::env::args().nth(1).expect("variant: counted, vestigial, one-row");
    match hlsl::translate(&shader(&variant)) {
        Ok(t) => {
            assert_eq!(t.profile, "ps_6_6");
            assert_eq!(t.required_wave_size, None);
            print!("{}", t.hlsl);
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
