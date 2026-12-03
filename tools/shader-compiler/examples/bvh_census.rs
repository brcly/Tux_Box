//! Print the entry point of each shader that contains image_bvh instructions.
//! usage: bvh_census <shader.dxbc>...
fn main() {
    for path in std::env::args().skip(1) {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(ex) = tuxbox_xshader::extract(&bytes) else { continue };
        let n = tuxbox_dxbc::rdna2::disassemble(&ex.isa).iter().filter(|i| i.mnemonic.starts_with("image_bvh")).count();
        if n > 0 {
            println!("{} {} {}", ex.entry.as_deref().unwrap_or("-"), n, path.rsplit('/').next().unwrap_or(""));
        }
    }
}
