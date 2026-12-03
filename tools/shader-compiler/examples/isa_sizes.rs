//! Print the sizes of a shader's extracted ISA views.
//! usage: isa_sizes <shader.dxbc>
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let ex = tuxbox_xshader::extract(&std::fs::read(&path).unwrap()).unwrap();
    println!(
        "isa {:#x} isa_data {:#x} fssm {:#x} isa_offset_in_fssm {:#x}",
        ex.isa.len(),
        ex.isa_data.len(),
        ex.fssm.len(),
        ex.isa_offset_in_fssm
    );
    let tail = &ex.isa_data[ex.isa.len().min(ex.isa_data.len())..];
    println!(
        "after isa: {:08x?}",
        tail.chunks(4).take(12).map(|c| u32::from_le_bytes(c.try_into().unwrap_or([0; 4]))).collect::<Vec<_>>()
    );
}
