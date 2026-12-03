//! Print the inline samplers `inline_sampler::sites` recovers from a shader.
//! usage: inline_sites <shader.dxbc>
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let ex = tuxbox_xshader::extract(&std::fs::read(&path).unwrap()).unwrap();
    for partial in [false, true] {
        let got = if partial {
            tuxbox_dxbc::inline_sampler::literal_sites(&ex.isa, 0)
        } else {
            tuxbox_dxbc::inline_sampler::sites(&ex.isa, 0)
        };
        match got {
            Some(s) => println!("partial={partial} descriptors={} sites={:x?}", s.descriptors.len(), s.sites),
            None => println!("partial={partial} none"),
        }
    }
    let root = ex.root_sig.as_ref();
    println!(
        "static samplers: {:?}",
        root.map(|r| r.static_samplers.iter().map(|s| (s[10], s[11])).collect::<Vec<_>>())
    );
}
