#[test]
fn counts_each_kind_separately() {
    let mut counts = Vec::new();
    assert_eq!(super::bump(&mut counts, "compute"), 1);
    assert_eq!(super::bump(&mut counts, "compute"), 2);
    assert_eq!(super::bump(&mut counts, "raster stream"), 1);
    assert_eq!(super::bump(&mut counts, "compute"), 3);
}

#[test]
fn skip_list_keeps_hex_prefixes_of_at_least_eight_digits() {
    let too_long = "0".repeat(65);
    let list = super::skip_list(&format!(" E8058408 ,b9e00ed9a1,7417c5d,not-hex!,,{too_long}"));
    assert_eq!(list, ["e8058408", "b9e00ed9a1"]);
    assert!(super::skip_list("").is_empty());
}

#[test]
fn a_listed_prefix_matches_only_digests_that_start_with_it() {
    let list = super::skip_list("e8058408");
    assert!(super::listed(&list, "e8058408c0ffee"));
    assert!(!super::listed(&list, "0e8058408c0ffee"));
    assert!(!super::listed(&[], "e8058408c0ffee"));
}

#[test]
fn the_first_named_stage_of_a_pipeline_is_found() {
    let list = super::skip_list("af7d9fb0");
    let stages = ["d1333f3f00".to_string(), "af7d9fb0aa".to_string()];
    assert_eq!(super::first_listed(&list, &stages), Some("af7d9fb0aa"));
    assert_eq!(super::first_listed(&list, &stages[..1]), None);
    assert_eq!(super::first_listed(&[], &stages), None);
}
