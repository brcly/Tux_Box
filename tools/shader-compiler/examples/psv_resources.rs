//! Print a shader's PSV resource declarations.
//! usage: psv_resources <shader.dxbc>
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let ex = tuxbox_xshader::extract(&std::fs::read(&path).unwrap()).unwrap();
    for r in &ex.resources {
        println!("{r:?}");
    }
}
