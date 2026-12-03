//! Print a shader's entry point, stage, threads and instruction bytes.
//! usage: entry_name <shader.dxbc>...
fn main() {
    for path in std::env::args().skip(1) {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(ex) = tuxbox_xshader::extract(&bytes) else { continue };
        println!(
            "{:?} {:?} {:?} {} {}",
            ex.entry.as_deref().unwrap_or("-"),
            ex.stage,
            ex.psv_threads,
            ex.isa.len(),
            path.rsplit('/').next().unwrap_or("")
        );
    }
}
