use super::*;

#[test]
fn packed_records_follow_the_first_occurrence_of_each_semantic_name() {
    let varying = |name: &str, index, register, first| Element {
        name: name.into(),
        index,
        register,
        first,
        system: 0,
        semantic: 0,
        component: 3,
        columns: 1,
        interpolation: 2,
        used: 1,
    };
    // COLOR is already in the string table when TEXCOORD and COLOR share register 1.
    let inputs = [varying("COLOR", 0, 0, 0), varying("TEXCOORD", 0, 1, 0), varying("COLOR", 1, 1, 1)];
    let sig = signature(&inputs, false, ValidatorVersion::V1_9);
    let records: Vec<_> = sig[8..8 + 3 * 32].chunks_exact(32).map(|row| (row[24], row[8])).collect();
    assert_eq!(records, [(1, 0), (2, 1), (1, 0)]);
}

#[test]
fn version_1_6_keeps_user_names_separate_and_shares_system_names() {
    let element = |name: &str, index, semantic, register, first| Element {
        name: name.into(),
        index,
        semantic,
        system: if semantic == 16 { 64 } else { 0 },
        component: 3,
        register,
        first,
        columns: 1,
        interpolation: 0,
        used: 1,
    };
    let inputs = [element("TEXCOORD", 0, 0, 0, 0), element("TEXCOORD", 1, 0, 0, 1)];
    let outputs = [element("SV_Target", 0, 16, 0, 0), element("SV_Target", 1, 16, 1, 0)];
    let names = |rows: &[Element], output| {
        let part = signature(rows, output, ValidatorVersion::V1_6);
        part[8 + rows.len() * 32..].to_vec()
    };
    assert!(packed_names(&inputs));
    assert!(!packed_names(&outputs));
    assert!(ValidatorVersion::raster(Kind::Pixel, &inputs, 0) == ValidatorVersion::V1_6);
    assert!(ValidatorVersion::raster(Kind::Pixel, &inputs, 0x100) == ValidatorVersion::V1_9);
    assert_eq!(names(&inputs, false), b"TEXCOORD\0TEXCOORD\0");
    assert_eq!(names(&outputs, true), b"SV_Target\0");
}
