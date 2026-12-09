//! A pixel light loop whose wave-wide light set the host can't reproduce.
use super::*;
use crate::meta;

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/light_loop_fixture.rs"));
}

fn main_body(hlsl: &str) -> &str {
    &hlsl[hlsl.find(" main(").expect("entry point")..]
}

#[test]
fn a_pixel_light_loop_runs_each_pixel_as_its_own_wave() {
    let t = translate(&fixture::shader()).unwrap();
    let body = main_body(&t.hlsl);
    for wave in ["Wave", "QuadRead"] {
        assert!(!body.contains(wave), "{wave} in\n{}", t.hlsl);
    }
    if std::env::var_os("TB_LIGHT_LOOP_HLSL").is_some() {
        println!("{}", t.hlsl);
    }
    assert_eq!(t.required_wave_size, None);
}

#[test]
fn a_pixel_light_loop_with_implicit_derivatives_stays_refused() {
    // Before the export: image_sample v[20:23], v[2:3], s[16:23], s[24:27] dmask:0xf.
    let sample = [0xf080_0f08, 0x00c4_1402, 0xbf8c_3f70];
    let mut words = fixture::WORDS.to_vec();
    let export = words.len() - 3;
    words.splice(export..export, sample);
    let mut ex = fixture::shader();
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    let alone = crate::hlsl::lone_lane::retry(|| crate::hlsl::translate_outputs_once(&ex, None, &[], None));
    let error = alone.err().expect("refused");
    assert!(error.contains("image_sample at 0x21c needs its quad's derivatives"), "{error}");
    // The same loop with an explicit level is not refused for it.
    words[export] = 0xf09c_0f08; // image_sample_lz
    ex.isa = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ex.isa_data = ex.isa.clone();
    let alone = crate::hlsl::lone_lane::retry(|| crate::hlsl::translate_outputs_once(&ex, None, &[], None));
    assert!(!alone.err().unwrap_or_default().contains("derivatives"));
    // The refusal reaches the caller as the original reason.
    assert!(translate(&ex).err().is_some_and(|e| !e.contains("lone lane")));
}
