//! Translate the synthetic 64-lane pixel light loop for GPU readback.
//!
//! Prints the translated HLSL on stdout, or the refusal on stderr with status 1.
//! `tools/check_pixel_light_loop.py` runs it and compares every pixel with a model.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl, meta};

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/light_loop_fixture.rs"));
}

fn main() {
    match hlsl::translate(&fixture::shader()) {
        Ok(t) => {
            assert_eq!(t.required_wave_size, None);
            print!("{}", t.hlsl);
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
