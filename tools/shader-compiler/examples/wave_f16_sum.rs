//! Emit a native single-wave half-precision sum in the verified DPP shape.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};
mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}
fn main() {
    let width: u32 = std::env::args().nth(1).expect("wave width").parse().expect("wave width");
    assert!(matches!(width, 32 | 64));
    let shader = fixture::extrema(width, "f16sum");
    let out = hlsl::translate(&shader).expect("translate half-precision sum");
    assert!(out.hlsl.contains("tb_f16_rne(f16tof32("), "the sum did not lower to a rounding half add");
    print!("{}", out.hlsl);
}
