//! Emit the synthetic compute DS_SWIZZLE_B32 loop that steps over its exchange
//! with a whole-wave VCC branch (`tools/check_compute_swizzle_loop_step.py`).
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};

// The fixture is shared by several programs, and each uses only some of its shaders.
#[allow(dead_code)]
mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/compute_swizzle_fixture.rs"));
}

fn main() {
    let offset = std::env::args().nth(1).expect("swizzle offset");
    let offset = u32::from_str_radix(offset.trim_start_matches("0x"), 16).expect("hexadecimal offset");
    assert!(offset <= 0xffff);
    let translated = hlsl::translate(&fixture::shader_loop_step(offset)).expect("translate the stepping loop");
    print!("{}", translated.hlsl);
}
