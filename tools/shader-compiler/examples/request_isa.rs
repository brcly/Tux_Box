//! Print every program variant of a recorded shader request: its FSSM user-data
//! records and its disassembled RDNA 2 instructions with raw words.
//! usage: request_isa <request.dxbc>
use tuxbox_dxbc::{Dxbc, compute_table, fssm, rdna2, xdat};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let c = Dxbc::parse(&bytes).unwrap();
    let p = c.chunk(b"DXIL").unwrap();
    let dxil = &bytes[p.offset..p.offset + p.size];
    for (n, program) in xdat::programs(&dxil[24..]).unwrap().iter().enumerate() {
        let code = fssm::decode(program).unwrap();
        let ud: Vec<_> = compute_table::user_data_records(program).map(|r| r.collect()).unwrap_or_default();
        println!("=== variant {n} user data: {ud:?}");
        for op in rdna2::disassemble(&code.isa) {
            println!(
                "{:5x} {} {:?} <- {:?} imm={} raw={:x?}",
                op.offset, op.mnemonic, op.dst, op.src, op.aux.imm, op.raw
            );
        }
    }
}
