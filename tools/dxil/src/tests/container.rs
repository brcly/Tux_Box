use super::*;

/// The PSV0 DXC 1.9.2609 writes for `[numthreads(64, 1, 1)]` with one raw UAV at u0.
const REFERENCE: &str = "340000000000000000000000000000000000000000000000ffffffff050000000000000000000000400000000100000001000000010000000100000018000000070000000000000000000000000000000b0000000000000008000000006d61696e00000000000000";

#[test]
fn compute_psv0_matches_dxc() {
    let compute = Compute {
        threads: [64, 1, 1],
        wave: (0, u32::MAX),
        bindings: vec![Binding { class: 7, space: 0, lower: 0, upper: 0, kind: 11, flags: 0 }],
        features: 0,
    };
    let hex: String = psv0(&compute, "main").iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, REFERENCE);
}
