use super::*;

#[test]
fn a_host_without_doubles_keeps_the_ordinary_keys() {
    let source = "ab".repeat(32);
    assert_eq!(ordinary(&source, false), (source.clone(), "dxbc"));
    assert_eq!(narrow(&source, false), (format!("{source}_w32"), "wave32"));
    assert_eq!(ordinary(&source, true), (format!("{source}_f64"), "f64"));
    assert_eq!(narrow(&source, true), (format!("{source}_w32_f64"), "wave32f64"));
}

#[test]
fn one_device_without_doubles_settles_the_process() {
    assert_eq!(joined(UNKNOWN, true), DOUBLES);
    assert_eq!(joined(DOUBLES, true), DOUBLES);
    assert_eq!(joined(UNKNOWN, false), NO_DOUBLES);
    assert_eq!(joined(DOUBLES, false), NO_DOUBLES);
    assert_eq!(joined(NO_DOUBLES, true), NO_DOUBLES);
}
