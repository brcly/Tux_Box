#[test]
fn sha256_matches_known_vectors() {
    assert_eq!(super::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(super::sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(
        super::sha256_hex(b"The quick brown fox jumps over the lazy dog"),
        "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
    );
}

#[test]
fn parses_hints_and_rejects_malformed_entries() {
    let hints = super::parse_stride_hints(
        r#"{"strides": [
        {"kind": "srv", "register": 12, "space": 0, "stride_bytes": 32},
        {"kind": "uav", "register": 3, "space": 1, "stride_bytes": 100, "extent_bytes": 96, "rejected_hint": null}]}"#,
    )
    .unwrap();
    assert_eq!(hints.get(&(false, 12, 0)), Some(&32));
    assert_eq!(hints.get(&(true, 3, 1)), Some(&100));
    assert!(
        super::parse_stride_hints(r#"{"strides": [{"kind": "cbv", "register": 1, "space": 0, "stride_bytes": 4}]}"#)
            .is_err()
    );
    assert!(super::parse_stride_hints(r#"{"strides": [{"kind": "srv", "register": 1, "space": 0}]}"#).is_err());
    assert!(
        super::parse_stride_hints(r#"{"strides": [{"kind": "srv", "register": -1, "space": 0, "stride_bytes": 4}]}"#)
            .is_err()
    );
    assert!(super::parse_stride_hints("[]").is_err());
    assert!(super::parse_stride_hints("not json").is_err());
}

#[test]
fn formats_stride_report_and_capabilities_json() {
    let report = super::format_stride_report(&[
        tuxbox_xshader::hlsl::StrideGuess {
            uav: false,
            register: 4,
            space: 0,
            extent_bytes: 100,
            stride_bytes: 112,
            rejected_hint: None,
        },
        tuxbox_xshader::hlsl::StrideGuess {
            uav: true,
            register: 2,
            space: 1,
            extent_bytes: 100,
            stride_bytes: 112,
            rejected_hint: Some(64),
        },
    ]);
    assert!(report.contains(r#""kind": "srv""#), "{report}");
    assert!(report.contains(r#""rejected_hint": null"#), "{report}");
    assert!(report.contains(r#""kind": "uav""#), "{report}");
    assert!(report.contains(r#""rejected_hint": 64"#), "{report}");

    let caps = super::capabilities_json();
    assert!(caps.contains(r#""--stride-report""#), "{caps}");
    assert!(caps.contains(r#""--stride-hints""#), "{caps}");
    assert!(caps.contains(r#""--f64-host""#), "{caps}");
    // Direct DXIL output is offered only where the retired backend is built.
    assert_eq!(caps.contains(r#""--dxil-out""#), cfg!(feature = "direct-dxil"), "{caps}");
}
