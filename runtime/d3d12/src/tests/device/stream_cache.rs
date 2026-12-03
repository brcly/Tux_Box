use super::*;

fn key(tag: u8) -> SharedStreamKey {
    SharedStreamKey::new(StreamPsoKey {
        ordered_buffer_store: false,
        host_ptr: 0x5eed,
        root_ptr: 0,
        root_fnv: 0,
        root_len: 0,
        stream: Box::new([tag; 24]),
        stages: Box::new([(0, 64, [tag; 16], 0)]),
        input_layout: Box::new([tag; 8]),
    })
}

#[test]
fn followers_wait_for_the_leader_and_the_flight_is_released() {
    let waits_before = STREAM_PSO_LOOKUPS[2].load(Ordering::Relaxed);
    let retries_before = STREAM_PSO_LOOKUPS[3].load(Ordering::Relaxed);
    let caller_key = key(7);
    let FlightRole::Leader(lead) = join_stream_flight(&caller_key) else {
        panic!("first call leads");
    };
    assert!(Arc::ptr_eq(&lead.key, &caller_key));
    let followers: Vec<_> = (0..2)
        .map(|_| std::thread::spawn(|| matches!(join_stream_flight(&key(7)), FlightRole::Follower(None))))
        .collect();
    // Give both followers time to block on the flight.
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(followers.iter().all(|f| !f.is_finished()));
    lead.finish(None);
    assert!(followers.into_iter().all(|f| f.join().unwrap()));
    assert!(!stream_flights().lock().unwrap().contains_key(&key(7)));
    assert!(STREAM_PSO_LOOKUPS[2].load(Ordering::Relaxed) >= waits_before + 2);
    assert!(STREAM_PSO_LOOKUPS[3].load(Ordering::Relaxed) >= retries_before + 2);
    // A later call leads a fresh flight; dropping it unfinished releases it too.
    let FlightRole::Leader(again) = join_stream_flight(&key(7)) else {
        panic!("released flight");
    };
    drop(again);
    assert!(!stream_flights().lock().unwrap().contains_key(&key(7)));
}

#[test]
fn retained_key_bytes_and_limit_parser_match_expected_bounds() {
    let k = key(3);
    assert_eq!(stream_key_bytes(&k), 24 + 8 + std::mem::size_of::<(u8, usize, [u8; 16], u64)>());
    assert_eq!(parse_cache_limit(None), DEFAULT_CACHE_LIMIT);
    assert_eq!(parse_cache_limit(Some("0")), 0);
    assert_eq!(parse_cache_limit(Some("1024")), 1024);
    assert_eq!(parse_cache_limit(Some("999999")), DEFAULT_CACHE_LIMIT);
    assert_eq!(parse_cache_limit(Some("invalid")), DEFAULT_CACHE_LIMIT);
}

// Record layout of a mesh stream: root, MS, PS, blend, depth1, sample desc.
fn padded_stream(fill: u8) -> Vec<u8> {
    let tags: [(i32, usize); 6] = [(0, 16), (25, 24), (2, 24), (8, 336), (21, 64), (17, 16)];
    let mut out = Vec::new();
    for (tag, bytes) in tags {
        let start = out.len();
        out.resize(start + bytes, fill);
        out[start..start + 4].copy_from_slice(&tag.to_ne_bytes());
    }
    out
}

#[test]
fn padding_is_zeroed_and_fields_are_kept() {
    let mut a = padded_stream(0xab);
    let mut b = padded_stream(0x5c);
    zero_stream_padding(&mut a);
    zero_stream_padding(&mut b);
    let fresh = padded_stream(0xab);
    let zeroed: Vec<usize> = (0..a.len()).filter(|&i| a[i] != fresh[i] && a[i] == 0 && b[i] == 0).collect();
    let mut expected: Vec<usize> = Vec::new();
    for record in [0usize, 16, 40] {
        expected.extend(record + 4..record + 8); // tag-to-pointer gap
    }
    let blend = 64;
    for target in 0..8 {
        // Three bytes after each RenderTargetWriteMask.
        let mask = blend + 4 + 8 + target * 40 + 36;
        expected.extend(mask + 1..mask + 4);
    }
    expected.extend(blend + 332..blend + 336); // blend tail
    let depth = blend + 336;
    expected.extend(depth + 4 + 18..depth + 4 + 20); // after StencilWriteMask
    expected.extend(depth + 60..depth + 64); // depth1 tail
    let sample = depth + 64;
    expected.extend(sample + 12..sample + 16); // sample desc tail
    assert_eq!(zeroed, expected);
    // Every other byte (fields and tags) is unchanged.
    for i in (0..a.len()).filter(|i| !expected.contains(i)) {
        assert_eq!(a[i], fresh[i], "byte {i} changed");
    }
}

#[test]
fn unknown_tag_stops_the_walk() {
    let mut s = padded_stream(0xab);
    const UNKNOWN_TAG: i32 = 99;
    s[16..20].copy_from_slice(&UNKNOWN_TAG.to_ne_bytes());
    let before = s.clone();
    zero_stream_padding(&mut s);
    assert_eq!(s[4..8], [0; 4]);
    assert_eq!(s[16..], before[16..]);
}
