//! Write a request with the heap stride table appended to its root.
//! usage: stride_variant <in.dxbc> <out.dxbc>
fn main() {
    let mut a = std::env::args().skip(1);
    let (src, dst) = (a.next().unwrap(), a.next().unwrap());
    let v = tuxbox_dxbc::rootsig::stride_table_variant(&std::fs::read(&src).unwrap()).expect("no embedded root");
    std::fs::write(dst, v).unwrap();
}
