//! Emit native single-wave extrema using the same verified DPP shuffle shape.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};
mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let width: u32 = args[1].parse().expect("wave width");
    assert!(matches!(width, 32 | 64));
    // `fmax-shared` ends in a jump to the lane read of a minimum that follows it.
    let shader =
        if args[2] == "fmax-shared" { fixture::shared_tail_extrema(19) } else { fixture::extrema(width, &args[2]) };
    if args[2] == "fmax-shared" {
        // As a host with 32-lane waves runs it: two console lanes a thread.
        let out = hlsl::translate_for_wave32_host(&shader).expect("translate the shared tail for 32-lane hosts");
        assert_eq!(out.required_wave_size, Some(32));
        print!("{}", out.hlsl);
        return;
    }
    let out = hlsl::translate(&shader).expect("translate native extrema");
    assert_eq!(out.required_wave_size, (width == 32).then_some(32));
    print!("{}", out.hlsl);
}
