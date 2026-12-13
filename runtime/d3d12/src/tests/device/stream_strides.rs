use super::*;

#[test]
fn a_root_whose_stages_all_translate_keeps_its_reflected_table() {
    let choice = untranslated_choice(None, || -> bool { panic!("no stage refused") }, || Ok(1));
    assert_eq!(choice, Choice::Keep);
}

#[test]
fn a_stage_refused_for_want_of_the_stride_takes_the_strided_table() {
    // Run 586: VS 51d44051 with PS 5bdf13f9 on a root with two leading
    // tables. The pixel stage reads a heap buffer by s_load, which needs each
    // slot's stride; with the stride table both stages translate.
    assert_eq!(untranslated_choice(Some(1), || true, || Ok(7)), Choice::Strided(7));
}

#[test]
fn a_stage_refused_for_another_reason_or_untranslated_with_strides_keeps_the_guest_root() {
    let mut retried = false;
    let choice = untranslated_choice(
        Some(0),
        || false,
        || {
            retried = true;
            Ok(7)
        },
    );
    assert_eq!(choice, Choice::GuestRoot("not refused for want of the stride"));
    assert!(!retried, "no strided root is built for another refusal");
    assert_eq!(
        untranslated_choice(Some(1), || true, || Err::<u8, _>("strided root not built")),
        Choice::GuestRoot("strided root not built"),
        "the trace says why"
    );
}
