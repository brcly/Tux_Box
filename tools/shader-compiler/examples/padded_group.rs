//! Translate a synthetic wave64 compute program, supplied as native words, for a
//! thread group of at most 64 threads. Arguments: `any` or `wave32` (the
//! translation a host without 64-lane waves runs), the group as `XxYxZ`, then
//! the words. A refused program prints the reason and exits with status 65.
use tuxbox_xshader::{ShaderExtract, Stage, hlsl};

mod fixture {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/support/wave_guard_fixture.rs"));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let host = args.next().expect("any or wave32");
    assert!(matches!(host.as_str(), "any" | "wave32"));
    let group: Vec<u32> = args.next().expect("group").split('x').map(|n| n.parse().expect("integer")).collect();
    let [x, y, z] = group[..] else { panic!("group as XxYxZ") };
    assert!((1..=64).contains(&(x * y * z)));
    let words: Vec<u32> = args.map(|s| u32::from_str_radix(&s, 16).expect("hex native word")).collect();
    assert!(!words.is_empty() && words.len() <= 512 && words.last() == Some(&0xbf810000));
    let (mut shader, _, _): (ShaderExtract, _, _) = fixture::shader(64);
    shader.isa = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    shader.isa_data = shader.isa.clone();
    shader.isa_preamble = [0, x, y, z];
    shader.psv_threads = Some([x, y, z]);
    assert!(matches!(shader.stage, Stage::Compute));
    let translated = if host == "wave32" { hlsl::translate_for_wave32_host(&shader) } else { hlsl::translate(&shader) };
    match translated {
        Ok(result) => print!("{}", result.hlsl),
        Err(reason) => {
            eprintln!("{reason}");
            std::process::exit(65);
        }
    }
}
