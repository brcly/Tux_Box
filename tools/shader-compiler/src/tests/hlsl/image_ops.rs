//! Image samples, gathers, loads, queries and atomics, for `tools/check_image_ops.py`.
//! Encodings are from llvm-mc `-mcpu=gfx1030`.
use crate::meta::{RootParam, RootParamKind, RootRange, RootSig};
use crate::{ShaderExtract, Stage};

const END: u32 = 0xbf81_0000;
/// `s_load_dwordx8 s[8:15], s[4:5], 0x20` and `s_load_dwordx4 s[16:19], s[6:7], 0x10`:
/// the image in slot 1 of the first table and the sampler in slot 1 of the second.
const DESCRIPTORS: [u32; 4] = [0xf40c_0202, 0xfa00_0020, 0xf408_0403, 0xfa00_0010];

/// `v_mov_b32 v{4 + n}, literal`.
const fn set(n: u32, value: u32) -> [u32; 2] {
    [0x7e08_02ff + (n << 17), value]
}

const U: u32 = 0x3ea0_0000; // 0.3125: texel 2 of 8, texel 1 of 4
const V: u32 = 0x3f10_0000; // 0.5625: texel 4 of 8, texel 2 of 4
const CORNER_U: u32 = 0x3ec0_0000; // 0.375: between texels 2 and 3
const CORNER_V: u32 = 0x3f20_0000; // 0.625: between texels 4 and 5
const ONE: u32 = 0x3f80_0000;

macro_rules! words {
    ($($part:expr),+) => {{
        const PARTS: &[&[u32]] = &[$(&$part),+];
        const LEN: usize = { let mut n = 0; let mut i = 0; while i < PARTS.len() { n += PARTS[i].len(); i += 1; } n };
        const JOINED: [u32; LEN] = {
            let mut out = [0u32; LEN];
            let (mut at, mut i) = (0, 0);
            while i < PARTS.len() { let mut j = 0; while j < PARTS[i].len() { out[at] = PARTS[i][j]; at += 1; j += 1; } i += 1; }
            out
        };
        &JOINED
    }};
}

/// One program: its name, what the check binds (`float`, `compare` or `uint`),
/// the result registers, what they must hold, and the instructions after the
/// descriptor loads. Results go to v12 on. In the expectation `x,y,m` is the
/// red channel of texel (x, y) of mip m, `g:`, `b:` and `a:` the other
/// channels, and anything else a literal word.
type Case = (&'static str, &'static str, &'static str, &'static str, &'static [u32]);

const CASES: &[Case] = &[
    // image_sample_lz v[12:15], v[4:5]
    (
        "sample-lz",
        "float",
        "v12 v13 v14 v15",
        "2,4,0 g:2,4,0 b:2,4,0 a:2,4,0",
        words!(set(0, U), set(1, V), [0xf09c_0f08, 0x0082_0c04]),
    ),
    // image_sample_l v[12:15], v[4:6]: the third coordinate is the level.
    (
        "sample-l",
        "float",
        "v12 v13 v14 v15",
        "1,2,1 g:1,2,1 b:1,2,1 a:1,2,1",
        words!(set(0, U), set(1, V), set(2, ONE), [0xf090_0f08, 0x0082_0c04]),
    ),
    // image_sample_d v[12:15], v[4:9]: four derivatives, then the coordinates.
    (
        "sample-d",
        "float",
        "v12 v13",
        "2,4,0 g:2,4,0",
        words!(set(0, 0), set(1, 0), set(2, 0), set(3, 0), set(4, U), set(5, V), [0xf088_0f08, 0x0082_0c04]),
    ),
    // image_sample_d_cl v[12:15], v[4:10]: the last is the lowest level allowed.
    (
        "sample-d-cl",
        "float",
        "v12 v13",
        "1,2,1 g:1,2,1",
        words!(
            set(0, 0),
            set(1, 0),
            set(2, 0),
            set(3, 0),
            set(4, U),
            set(5, V),
            set(6, ONE),
            [0xf08c_0f08, 0x0082_0c04]
        ),
    ),
    // image_gather4_lz v[12:15], v[4:5] dmask:1: the red channel of the four texels around a corner.
    (
        "gather4-lz",
        "float",
        "v12 v13 v14 v15",
        "2,5,0 3,5,0 3,4,0 2,4,0",
        words!(set(0, CORNER_U), set(1, CORNER_V), [0xf11c_0108, 0x0082_0c04]),
    ),
    // dmask:2 gathers green.
    (
        "gather4-lz-green",
        "float",
        "v12 v13 v14 v15",
        "g:2,5,0 g:3,5,0 g:3,4,0 g:2,4,0",
        words!(set(0, CORNER_U), set(1, CORNER_V), [0xf11c_0208, 0x0082_0c04]),
    ),
    (
        "gather4-l",
        "float",
        "v12 v13 v14 v15",
        "1,3,1 2,3,1 2,2,1 1,2,1",
        words!(set(0, CORNER_U), set(1, CORNER_V), set(2, ONE), [0xf110_0108, 0x0082_0c04]),
    ),
    (
        "gather4-l-fractional",
        "float",
        "v12 v13 v14 v15",
        "1,3,1 2,3,1 2,2,1 1,2,1",
        words!(set(0, CORNER_U), set(1, CORNER_V), set(2, 0x3f40_0000), [0xf110_0108, 0x0082_0c04]),
    ),
    // The _o forms take a packed texel offset first: one texel to the right.
    (
        "gather4-lz-o",
        "float",
        "v12 v13 v14 v15",
        "3,5,0 4,5,0 4,4,0 3,4,0",
        words!(set(0, 1), set(1, CORNER_U), set(2, CORNER_V), [0xf15c_0108, 0x0082_0c04]),
    ),
    (
        "gather4-l-o",
        "float",
        "v12 v13 v14 v15",
        "2,3,1 3,3,1 3,2,1 2,2,1",
        words!(set(0, 1), set(1, CORNER_U), set(2, CORNER_V), set(3, ONE), [0xf150_0108, 0x0082_0c04]),
    ),
    // image_load v[12:15], v[4:5] and image_load_mip v[12:15], v[4:6] take integer texels.
    (
        "load",
        "float",
        "v12 v13 v14 v15",
        "2,4,0 g:2,4,0 b:2,4,0 a:2,4,0",
        words!(set(0, 2), set(1, 4), [0xf000_0f08, 0x0002_0c04]),
    ),
    (
        "load-mip",
        "float",
        "v12 v13 v14 v15",
        "2,1,1 g:2,1,1 b:2,1,1 a:2,1,1",
        words!(set(0, 2), set(1, 1), set(2, 1), [0xf004_0f08, 0x0002_0c04]),
    ),
    // image_get_resinfo v[12:14], v4 dmask:0xb: width, height and level count of a level.
    ("resinfo", "float", "v12 v13 v14", "0x8 0x8 0x2", words!(set(0, 0), [0xf038_0b08, 0x0002_0c04])),
    ("resinfo-level-1", "float", "v12 v13 v14", "0x4 0x4 0x2", words!(set(0, 1), [0xf038_0b08, 0x0002_0c04])),
    // The same query on the other views. Sizes are the image the GPU check creates:
    // 1D is 8 wide, 3D is 8x8x4, a cube is 8 square, and both arrays have 4 elements.
    ("resinfo-1d", "resinfo1", "v12", "0x8", words!(set(0, 0), [0xf038_1100, 0x0002_0c04])),
    ("resinfo-3d", "resinfo3", "v12 v13 v14 v15", "0x8 0x8 0x4 0x2", words!(set(0, 0), [0xf038_1f10, 0x0002_0c04])),
    ("resinfo-cube", "resinfocube", "v12 v13", "0x8 0x8", words!(set(0, 0), [0xf038_1318, 0x0002_0c04])),
    ("resinfo-1d-array", "resinfo1a", "v12 v13", "0x8 0x4", words!(set(0, 0), [0xf038_1320, 0x0002_0c04])),
    (
        "resinfo-2d-array",
        "resinfo2a",
        "v12 v13 v14 v15",
        "0x8 0x8 0x4 0x2",
        words!(set(0, 0), [0xf038_1f28, 0x0002_0c04]),
    ),
    // image_sample_c_lz v12, v[4:6]: the reference comes first. The sampler passes
    // where the reference is at most the texel, which holds 42.
    (
        "sample-c-lz-pass",
        "compare",
        "v12",
        "0x3f800000",
        words!(set(0, 0x4224_0000), set(1, U), set(2, V), [0xf0bc_0108, 0x0082_0c04]),
    ),
    (
        "sample-c-lz-fail",
        "compare",
        "v12",
        "0x0",
        words!(set(0, 0x422c_0000), set(1, U), set(2, V), [0xf0bc_0108, 0x0082_0c04]),
    ),
    // image_sample_b v[12:15], v[4:6] and image_get_lod v[12:13], v[4:5] take the level
    // from the coordinates of neighbouring threads. Every thread has the same ones,
    // so the level is the most detailed: a bias can't lift it.
    (
        "implicit-sample-b",
        "float",
        "v12 v13",
        "2,4,0 g:2,4,0",
        words!(set(0, ONE), set(1, U), set(2, V), [0xf094_0f08, 0x0082_0c04]),
    ),
    ("implicit-get-lod", "float", "v12", "0x0", words!(set(0, U), set(1, V), [0xf180_0308, 0x0082_0c04])),
    // image_atomic_* v7, v[4:5] on texel (2, 4), which holds 0x1042, then image_load of it.
    (
        "atomic-or",
        "uint",
        "v12",
        "0x1f4f",
        words!(set(0, 2), set(1, 4), set(3, 0x0f0f), [0xf064_0108, 0x0002_0704], [0xf000_0f08, 0x0002_0c04]),
    ),
    (
        "atomic-umin",
        "uint",
        "v12",
        "0x10",
        words!(set(0, 2), set(1, 4), set(3, 0x10), [0xf054_0108, 0x0002_0704], [0xf000_0f08, 0x0002_0c04]),
    ),
    (
        "atomic-umax",
        "uint",
        "v12",
        "0xffff",
        words!(set(0, 2), set(1, 4), set(3, 0xffff), [0xf05c_0108, 0x0002_0704], [0xf000_0f08, 0x0002_0c04]),
    ),
    (
        "atomic-add",
        "uint",
        "v12",
        "0x1047",
        words!(set(0, 2), set(1, 4), set(3, 5), [0xf044_0108, 0x0002_0704], [0xf000_0f08, 0x0002_0c04]),
    ),
];

fn program(kind: &str, words: &[u32]) -> ShaderExtract {
    let isa: Vec<u8> = [&DESCRIPTORS[..], words, &[END]].concat().iter().flat_map(|w| w.to_le_bytes()).collect();
    // An atomic is checked by loading the texel again, so one thread runs it.
    let (range_type, threads) = if kind == "uint" { (1, 1) } else { (0, 32) };
    // Implicit levels need a thread group the host can split into quads.
    let implicit = words.iter().any(|&word| word == 0xf094_0f08 || word == 0xf180_0308);
    let table = |range_type| RootParam {
        visibility: 0,
        kind: RootParamKind::Table(vec![RootRange {
            range_type,
            num: 4,
            base_register: 0,
            space: 0,
            offset_in_table: 0,
        }]),
    };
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
        psv_threads: implicit.then_some([threads, 1, 1]),
        isa_preamble: [0, threads, 1, 1],
        has_input_sig: false,
        has_output_sig: false,
        has_psv0: false,
        has_root_sig: true,
        input_sig: Vec::new(),
        output_sig: Vec::new(),
        resources: Vec::new(),
        gs_info: None,
        mesh_info: None,
        primitive_sig: Vec::new(),
        root_sig: Some(RootSig {
            version: 1,
            flags: 0,
            num_static_samplers: 0,
            static_samplers: Vec::new(),
            params: vec![table(range_type), table(3)],
        }),
    }
}

#[test]
fn explicit_gather_mip_is_independent_of_entry_name() {
    let words = words!(set(0, CORNER_U), set(1, CORNER_V), set(2, 0x3f40_0000), [0xf110_0108, 0x0082_0c04]);
    let mut shader = program("float", words);
    // The descriptor loads select t3 and s0. Only the debug entry name changes.
    for data in [&mut shader.isa, &mut shader.isa_data] {
        data[4..8].copy_from_slice(&0xfa00_0060u32.to_le_bytes());
        data[12..16].copy_from_slice(&0xfa00_0000u32.to_le_bytes());
    }
    for entry in [None, Some("UnrelatedKernel"), Some("InstanceCull")] {
        shader.entry = entry.map(String::from);
        let hlsl = super::translate(&shader).unwrap().hlsl;
        assert!(hlsl.contains("clamp(round("), "mip selection changed for {entry:?}");
    }
}

#[test]
fn scalar_store_uses_the_bound_class_only_for_its_register_and_space() {
    use crate::hlsl::with_store_view;
    use tuxbox_dxbc::store_view::Component;
    let shader = program("uint", words!(set(0, 0), set(1, 0), set(2, 0), set(3, ONE), [0xf020_1110, 0x0002_0704]));
    #[cfg(feature = "direct-dxil")]
    let mut outputs = std::collections::BTreeSet::new();
    for (class, ty) in [(Component::Uint, "uint"), (Component::Sint, "int"), (Component::Float, "float")] {
        with_store_view(Some((1, 0, class)), || {
            let hlsl = super::translate(&shader).unwrap().hlsl;
            assert!(hlsl.contains(&format!("RWTexture3D<{ty}>")), "{hlsl}");
            #[cfg(feature = "direct-dxil")]
            assert!(outputs.insert(crate::hlsl::translate_compute_dxil(&shader, false).unwrap().bytes));
        });
    }
    #[cfg(feature = "direct-dxil")]
    with_store_view(Some((1, 1, Component::Sint)), || {
        assert!(crate::hlsl::translate_compute_dxil(&shader, false).is_err());
    });
    assert!(super::translate(&shader).unwrap().hlsl.contains("RWTexture3D<float4>"));
}

/// The programs `tools/check_image_ops.py` runs on the GPU.
#[test]
fn image_ops_for_the_gpu_check() {
    let mut text = String::new();
    for &(name, kind, results, expected, words) in CASES {
        let hlsl = super::translate(&program(kind, words)).unwrap_or_else(|why| panic!("{name}: {why}")).hlsl;
        assert_eq!(results.split(' ').count(), expected.split(' ').count(), "{name}");
        for register in results.split(' ') {
            assert!(hlsl.contains(&format!("{register} = ")), "{name} never writes {register}: {hlsl}");
        }
        text.push_str(&format!("//// {name} {kind} {results} | {expected}\n{hlsl}\n"));
    }
    println!("BEGIN_HLSL\n{text}END_HLSL");
}

/// Integer image formats retain their type with D16 (RDNA2 ISA, Table 41).
/// Saturation and odd-count high-half preservation follow the external gfx1036
/// report XCL-BT-028 at https://github.com/xcl-dev/xcl/issues/1489. These tests
/// compare the translation with that rule, not a local RDNA2 measurement.
/// A maintainer independently confirmed both behaviors on gfx1036 hardware:
/// https://github.com/brcly/TuxBox/pull/480#issuecomment-7257697184.
#[test]
fn integer_d16_images_for_the_gpu_check() {
    let mut text = String::new();
    for signed in [false, true] {
        for (dim, mip) in [(1u32, false), (1, true), (2, false), (2, true)] {
            for mask in [1u32, 2, 3, 7, 10, 15] {
                let kind = match (signed, dim) {
                    (false, 1) => "d16-uint",
                    (true, 1) => "d16-sint",
                    (false, _) => "d16-uint3d",
                    (true, _) => "d16-sint3d",
                };
                let level = u32::from(mip);
                let (x, y) = if mip { (1, 2) } else { (2, 4) };
                let words = [
                    set(0, x).as_slice(),
                    &set(1, y),
                    &set(2, if dim == 2 { 1 } else { level }),
                    &set(3, level),
                    &set(8, 0xcafe_5678),
                    &set(9, 0xbeef_1234),
                    &set(10, 0x1357_2468),
                    &[0xf000_0000 | (dim << 3) | (level << 18) | (mask << 8), 0x8002_0c04],
                    // A typed integer use corroborates the SRV declaration;
                    // it does not modify the packed results read back below.
                    &[if signed { 0x3028_1880 } else { 0x2c28_1880 }],
                ]
                .concat();
                let shader = program(kind, &words);
                let hlsl =
                    super::translate(&shader).unwrap_or_else(|why| panic!("{kind} mip={mip} mask={mask}: {why}")).hlsl;
                let ty = if signed { "int4" } else { "uint4" };
                let dimensions = if dim == 2 { 3 } else { 2 };
                assert!(hlsl.contains(&format!("Texture{dimensions}D<{ty}> tex1")), "{hlsl}");
                let base = i32::try_from(100 * level + 10 * y + x + if dim == 2 { 1000 } else { 0 }).unwrap();
                let channels = if signed {
                    [-40000 - base, -32768, base, 40000 + base].map(|v| (v.clamp(-32768, 32767) as u32) & 0xffff)
                } else {
                    [100000 + base as u32, 65535, 0x1234 + base as u32, 0].map(|v| v.min(65535))
                };
                let selected: Vec<_> = (0..4).filter(|ch| mask >> ch & 1 != 0).map(|ch| channels[ch]).collect();
                let mut expected = [0xcafe_5678u32, 0xbeef_1234, 0x1357_2468];
                for (index, pair) in selected.chunks(2).enumerate() {
                    expected[index] = pair[0] | pair.get(1).map_or(expected[index] & 0xffff_0000, |hi| hi << 16);
                }
                let expected = expected.map(|word| format!("{word:#x}")).join(" ");
                text.push_str(&format!("//// {kind}-m{level}-mask{mask:x} {kind} v12 v13 v14 | {expected}\n{hlsl}\n"));
            }
        }
    }
    println!("BEGIN_HLSL\n{text}END_HLSL");
}

#[cfg(feature = "direct-dxil")]
/// Print a direct DXIL fixture and the expected texels in lane-major order.
fn print_direct_case(name: &str, shader: &ShaderExtract, registers: &[u8], expected: &str) {
    use crate::hlsl::{DirectProbe, translate_compute_dxil, with_direct_probe};
    let stride = u32::try_from(registers.len()).unwrap();
    let probe = DirectProbe { outputs: registers.to_vec(), stride, ..Default::default() };
    let dxil = with_direct_probe(probe, || translate_compute_dxil(shader, false)).unwrap();
    let hex: String = dxil.bytes.iter().map(|b| format!("{b:02x}")).collect();
    println!("//// {name} float | {expected}\n{hex}");
}

#[cfg(feature = "direct-dxil")]
/// One group samples an 8x8 two-mip texture before, inside and after a counted
/// loop. Moving U by 1/4 per lane selects mip 1 with derivatives. The loop's
/// compatibility lowering selects mip 0, then the following sample uses quads again.
#[test]
fn direct_compute_sample_lod_for_the_gpu_check() {
    use crate::hlsl::translate_compute_dxil;

    let mut shader = program(
        "float",
        words!(
            [0x7e08_0d00, 0x1008_08ff, 0x3e80_0000], // v4 = float(local_id.x) * 0.25
            set(1, V),
            [0xf080_0108, 0x0082_1404],              // image_sample v20
            [0xbe9e_0382],                           // s30 = 2
            [0xf080_0108, 0x0082_1004],              // loop: image_sample v16
            [0x809e_811e, 0xbf07_801e, 0xbf85_fffb], // --s30; branch to loop if nonzero
            [0xf080_0108, 0x0082_0c04]               // image_sample v12
        ),
    );
    shader.psv_threads = Some([32, 1, 1]);
    let expected: Vec<_> = (0..32)
        .flat_map(|lane| {
            let mip1 = format!("{},2,1", lane.min(3));
            [mip1.clone(), format!("{},4,0", (lane * 2).min(7)), mip1]
        })
        .collect();
    println!("BEGIN_DIRECT");
    print_direct_case("mixed-loop", &shader, &[20, 16, 12], &expected.join(" "));

    shader.psv_threads = Some([3, 1, 1]);
    let error = translate_compute_dxil(&shader, false).err().expect("incompatible quad");
    assert!(error.contains("quad-compatible"), "{error}");

    // A loop-only bias is an explicit mip in the compatibility lowering. A
    // single thread can sample it, even though that group cannot take derivatives.
    let mut biased = program(
        "float",
        words!(
            set(0, ONE),
            set(1, U),
            set(2, V),
            [0xbe9e_0382],
            [0xf094_0108, 0x0082_0c04],
            [0x809e_811e, 0xbf07_801e, 0xbf85_fffb]
        ),
    );
    biased.psv_threads = Some([1, 1, 1]);
    print_direct_case("loop-bias", &biased, &[12], "1,2,1");

    // The two-entry cycle uses a dispatcher. Even the sample before the
    // first guest branch executes inside the dispatch loop, at explicit LOD 0.
    let mut dispatched = program(
        "float",
        words!(
            set(0, U),
            set(1, V),
            [0xf080_0108, 0x0082_0c04],
            [0xbe9e_0382, 0xbf06_821e, 0xbf85_0001], // enter the cycle at B or fall through to A
            [0xbf80_0000],                           // A: s_nop
            [0x809e_811e, 0xbf07_801e, 0xbf85_fffc]  // B: --s30; branch to A if nonzero
        ),
    );
    dispatched.psv_threads = Some([1, 1, 1]);
    print_direct_case("dispatched", &dispatched, &[12], "2,4,0");
    println!("END_DIRECT");
}
