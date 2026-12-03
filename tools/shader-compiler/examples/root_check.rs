//! Parse each serialized root signature named on the command line and print what it holds.

fn main() {
    for p in std::env::args().skip(1) {
        let b = match std::fs::read(&p) {
            Ok(b) => b,
            Err(e) => {
                println!("ERR {p}: {e}");
                continue;
            }
        };
        match tuxbox_dxbc::rootsig::parse_rts0(&b) {
            Ok(r) => println!("ok params={} samplers={} flags={:#x}", r.params.len(), r.static_samplers.len(), r.flags),
            Err(e) => println!("ERR {p}: {e}"),
        }
    }
}
