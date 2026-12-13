use super::*;

#[test]
fn only_a_compute_program_with_doubles_has_the_doubles_key() {
    let source = "cd".repeat(32);
    assert_eq!(stage_key(Stage::Compute, &source, true), (format!("{source}_f64"), "f64"));
    assert_eq!(stage_key(Stage::Compute, &source, false), (source.clone(), "dxbc"));
    // A raster program's refusal is stored under its plain key, doubles or not.
    for (name, stage) in [("pixel", Stage::Pixel), ("vertex", Stage::Vertex)] {
        assert_eq!(stage_key(stage, &source, true), (source.clone(), "dxbc"), "{name}");
    }
}
