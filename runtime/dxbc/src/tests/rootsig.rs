use super::*;

fn serialize(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[test]
fn appended_heap_map_keeps_guest_bindings_and_sampler_words() {
    for version in [1, 2] {
        let mut words = vec![version, 3, 24, 1, 100, 0x400];
        words.extend([0, 5, 60, 1, 0, 68, 3, 7, 80]);
        words.extend([1, 100 + 52, 9, 8, 4, 6, 7]);
        if version == 2 {
            words.push(2);
        }
        while words.len() < 25 {
            words.push(0);
        }
        words.extend([17; 13]);
        words.extend([0, 3, 5, 6]);
        if version == 2 {
            words.push(2);
        }
        words.push(u32::MAX);
        let original = serialize(&words);
        let before = parse_rts0(&original).unwrap();
        let bytes = append_heap_index_map(&original).unwrap();
        assert_eq!(bytes, append_heap_index_map(&original).unwrap());
        assert_eq!(&bytes[12..original.len()], &original[12..]);
        let after = parse_rts0(&bytes).unwrap();
        assert_eq!(after.version, 2); // 1.1 carries DATA_VOLATILE.
        assert_eq!(format!("{:?}", before.params), format!("{:?}", &after.params[..3]));
        assert_eq!(before.static_samplers, after.static_samplers);
        assert_eq!(before.flags, after.flags);
        assert_eq!(after.params[3].visibility, 0);
        assert!(matches!(after.params[3].kind, RootParamKind::Descriptor { kind: 3, register: 0, space: 32766 }));
        let [_, _, headers, ..] = super::words::<6>(&bytes).unwrap();
        let [3, 0, descriptor] = super::words::<3>(&bytes[headers as usize + 36..]).unwrap() else {
            panic!("map header")
        };
        assert_eq!(super::words::<3>(&bytes[descriptor as usize..]).unwrap(), [0, 32766, 2]);
    }
    assert!(append_heap_index_map(&[0; 4]).is_err());
}

#[test]
fn index_map_requests_replace_only_the_root_and_keep_the_directory_order() {
    // A one-parameter root, padded to an unaligned size: the root is first on
    // disk and last in the directory, as in a title's mesh program.
    let mut root = serialize(&[2, 1, 24, 0, 0, 0x400, 1, 0, 36, 7, 0, 4]);
    root.push(0);
    let code = serialize(&[0x000d_0065, 2, 0x4c49_5844]);
    let mut request = Vec::from(*b"DXBC");
    request.extend_from_slice(&[9; 16]);
    request.extend(serialize(&[1, 0, 2, 0, 0]));
    let root_at = request.len();
    request.extend_from_slice(b"RTS0");
    request.extend(serialize(&[root.len() as u32]));
    request.extend_from_slice(&root);
    request.extend_from_slice(&[0; 3]);
    let code_at = request.len();
    request.extend_from_slice(b"DXIL");
    request.extend(serialize(&[code.len() as u32]));
    request.extend_from_slice(&code);
    let total = request.len() as u32;
    request[24..28].copy_from_slice(&total.to_le_bytes());
    request[32..36].copy_from_slice(&(code_at as u32).to_le_bytes());
    request[36..40].copy_from_slice(&(root_at as u32).to_le_bytes());
    crate::Dxbc::parse(&request).unwrap();

    let mapped = with_index_map(&request).unwrap();
    assert_eq!(mapped, with_index_map(&request).unwrap());
    let parsed = crate::Dxbc::parse(&mapped).unwrap();
    assert_eq!(parsed.digest, [0; 16]);
    assert_eq!(parsed.total_size as usize, mapped.len());
    let [dxil, rts0] = parsed.chunks.as_slice() else { panic!("expected two parts") };
    assert_eq!((dxil.fourcc, rts0.fourcc), (*b"DXIL", *b"RTS0"));
    assert_eq!(&mapped[dxil.offset..dxil.offset + dxil.size], &code[..]);
    assert_eq!((dxil.offset - 8 - code_at) % 4, 0);
    assert_eq!(&mapped[rts0.offset..rts0.offset + rts0.size], append_heap_index_map(&root).unwrap());
    let signature = parse_rts0(&mapped[rts0.offset..rts0.offset + rts0.size]).unwrap();
    assert!(matches!(signature.params[0].kind, RootParamKind::Constants { register: 7, space: 0, num32: 4 }));
    assert!(matches!(signature.params[1].kind, RootParamKind::Descriptor { kind: 3, register: 0, space: 32766 }));

    let mut rootless = request.clone();
    rootless[28..32].copy_from_slice(&1u32.to_le_bytes());
    assert!(with_index_map(&rootless).is_err());
}

#[test]
fn texture_spans_resolve_append_and_keep_bindless_conservative() {
    let range =
        |range_type, num, offset_in_table| RootRange { range_type, num, offset_in_table, base_register: 0, space: 0 };
    let table = |ranges| RootParam { visibility: 0, kind: RootParamKind::Table(ranges) };
    let mut root = RootSig {
        version: 2,
        flags: 0,
        params: vec![table(vec![range(3, 1, 0)]), table(vec![range(2, 2, 4), range(0, 3, u32::MAX), range(1, 1, 16)])],
        num_static_samplers: 0,
        static_samplers: vec![],
    };
    assert_eq!(root.placed_texture_tables(), Some(vec![(1, 6..9), (1, 16..17)]));
    assert_eq!(root.constant_buffer_tables(), Some(vec![(1, 4..6)]));
    root.flags = 0x400;
    assert_eq!(root.constant_buffer_tables(), None);
    assert_eq!(root.placed_texture_tables(), None);
    root.flags = 0;
    root.params.push(table(vec![range(0, u32::MAX, 0)]));
    assert_eq!(root.placed_texture_tables(), None);
}

#[test]
fn resolves_offsets_and_preserves_register_spaces_and_sampler_bits() {
    // Parameter headers follow the static sampler. Descriptor rows and
    // constants appear in a different physical order from their headers.
    for version in [1, 2] {
        let mut data = vec![version, 3, 76, 1, 24, 0x41];
        let sampler = [17, 3, 2, 4, 0xff00_1122, 16, 8, 2, 0, 0x7f80_0000, 7, 5, 4];
        data.extend_from_slice(&sampler);
        data.extend([0, 5, 124, 4, 3, 132, 1, 0, 112]); // headers
        data.extend([9, 8, 6]); // constants
        let first_range = if version == 1 { 140 } else { 144 };
        data.extend([2, first_range]); // table
        data.extend([7, 11]); // root UAV
        if version == 2 {
            data.push(8);
        }
        data.extend([0, u32::MAX, 12, 15]);
        if version == 2 {
            data.push(2);
        }
        data.push(u32::MAX);
        data.extend([2, 7, 19, 23]);
        if version == 2 {
            data.push(4);
        }
        data.push(31);

        let root = parse_rts0(&serialize(&data)).unwrap();
        assert_eq!((root.version, root.flags, root.num_static_samplers), (version, 0x41, 1));
        assert_eq!(root.static_samplers, [sampler]);
        let [table, desc, constants] = root.params.as_slice() else { panic!("parameter count") };
        assert_eq!(table.visibility, 5);
        let RootParamKind::Table(ranges) = &table.kind else { panic!("descriptor table") };
        assert_eq!(ranges.len(), 2);
        assert_eq!((ranges[0].num, ranges[0].offset_in_table), (u32::MAX, u32::MAX));
        let range = &ranges[1];
        assert_eq!(
            (range.range_type, range.num, range.base_register, range.space, range.offset_in_table),
            (2, 7, 19, 23, 31)
        );
        assert!(matches!(desc.kind, RootParamKind::Descriptor { kind: 4, register: 7, space: 11 }));
        assert!(matches!(constants.kind, RootParamKind::Constants { register: 9, space: 8, num32: 6 }));
    }
}

#[test]
fn counts_each_owned_copy_of_shared_ranges_toward_the_limit() {
    let mut words = vec![1, 2, 24, 1, 76, 0]; // one static sampler
    words.extend([0, 1, 48, 0, 5, 48]); // both headers point to the same table
    words.extend([1, 56, 0, 4, 7, 0, 0]); // one range at offset 56
    words.extend([0; 13]);
    let body = serialize(&words);
    let bytes =
        2 * (std::mem::size_of::<RootParam>() + std::mem::size_of::<RootRange>()) + std::mem::size_of::<[u32; 13]>();
    let root = parse_rts0_with_limit(&body, bytes).unwrap();
    assert_eq!(root.params.len(), 2);
    for param in root.params {
        let RootParamKind::Table(ranges) = param.kind else {
            panic!("expected descriptor table");
        };
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].base_register, 7);
    }
    assert!(parse_rts0_with_limit(&body, bytes - 1).is_err());
}

#[test]
fn rejects_invalid_offsets_counts_and_short_versioned_records() {
    let valid = [2, 1, 24, 0, 0, 0, 2, 5, 36, 4, 7, 2];
    let bytes = serialize(&valid);
    assert!(parse_rts0(&bytes).is_ok());
    for n in 0..bytes.len() {
        assert!(parse_rts0(&bytes[..n]).is_err(), "accepted prefix {n}");
    }
    for (index, bad) in
        [(0, 3), (1, u32::MAX), (2, 4), (2, u32::MAX), (3, u32::MAX), (4, u32::MAX), (6, 9), (8, 16), (8, 44)]
    {
        let mut corrupt = valid;
        corrupt[index] = bad;
        assert!(parse_rts0(&serialize(&corrupt)).is_err(), "field {index}");
    }
    let incomplete_range = [2, 1, 24, 0, 0, 0, 0, 0, 36, 1, 44, 0, 1, 2, 3, 4];
    assert!(parse_rts0(&serialize(&incomplete_range)).is_err());
    assert!(parse_rts0(&serialize(&[1, 0, 0, 0, 0, 0])).unwrap().params.is_empty());
}

/// A shader container whose v1.1 root has one table parameter and one static
/// sampler, and the tag offset of the chunk after RTS0.
fn one_table_shader() -> (Vec<u8>, usize) {
    // A minimal v1.1 root signature: one table parameter, one static sampler.
    let version = 2u32;
    let params_offset = 24u32;
    let table_offset = params_offset + 12; // after one header
    let ranges_offset = table_offset + 8;
    let samplers_start = ranges_offset + 24; // one v1.1 range (24 bytes)
    let _sampler_size = 52usize;
    let mut body = Vec::new();
    body.extend_from_slice(&version.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes()); // num_params
    body.extend_from_slice(&params_offset.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes()); // num_static_samplers
    body.extend_from_slice(&samplers_start.to_le_bytes());
    body.extend_from_slice(&0x41u32.to_le_bytes()); // flags
    body.extend_from_slice(&0u32.to_le_bytes()); // tag: table
    body.extend_from_slice(&0u32.to_le_bytes()); // visibility
    body.extend_from_slice(&table_offset.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes()); // count
    body.extend_from_slice(&ranges_offset.to_le_bytes());
    // one v1.1 range: type, num, base, space, flags, offset_in_table
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&[0u8; 52]); // one zero sampler

    let rtso_tag = 32 + 8; // header (32) + two directory entries (2*4)
    let mut shader = Vec::new();
    shader.extend_from_slice(b"DXBC");
    shader.extend_from_slice(&[0u8; 16]); // digest
    shader.extend_from_slice(&1u32.to_le_bytes()); // container version
    shader.extend_from_slice(&0u32.to_le_bytes()); // total size placeholder
    shader.extend_from_slice(&2u32.to_le_bytes()); // two chunks
    shader.extend_from_slice(&(rtso_tag as u32).to_le_bytes()); // RTS0 directory entry
    shader.extend_from_slice(&((rtso_tag + 8 + body.len()) as u32).to_le_bytes()); // ACCC entry (placeholder)
    shader.extend_from_slice(b"RTS0");
    shader.extend_from_slice(&(body.len() as u32).to_le_bytes());
    shader.extend_from_slice(&body);
    shader.extend_from_slice(b"ACCC");
    shader.extend_from_slice(&24u32.to_le_bytes());
    shader.extend_from_slice(&[0u8; 24]);
    let second_tag = rtso_tag + 8 + body.len();
    // Patch the second directory entry (after the RTS0 tag) and the header's total size.
    shader[36..40].copy_from_slice(&(second_tag as u32).to_le_bytes());
    let total = shader.len();
    shader[24..28].copy_from_slice(&(total as u32).to_le_bytes());
    (shader, second_tag)
}

#[test]
fn stride_table_variant_appends_volatile_srv_and_shifts_container() {
    let (shader, second_tag) = one_table_shader();
    let original_size = shader.len();

    let variant = stride_table_variant(&shader).expect("variant builds");
    // One extra header (12) + one extra stride body (12 for v1.1).
    assert_eq!(variant.len(), original_size + 24);
    assert_eq!(u32::from_le_bytes(variant[24..28].try_into().unwrap()) as usize, variant.len());

    let container = crate::Dxbc::parse(&variant).expect("variant parses");
    let chunk = container.chunk(b"RTS0").expect("RTS0 survives");
    let body_bytes = &variant[chunk.offset..chunk.offset + chunk.size];
    let root = parse_rts0(body_bytes).expect("variant's RTS0 parses");
    assert_eq!(root.num_static_samplers, 1);
    assert_eq!(root.params.len(), 2);
    match &root.params[1].kind {
        RootParamKind::Descriptor { register, space, .. } => {
            assert_eq!(*register, 1);
            assert_eq!(*space, 32766);
        }
        other @ (RootParamKind::Table(_) | RootParamKind::Constants { .. }) => {
            panic!("last param is a descriptor, got {other:?}")
        }
    }
    match &root.params[0].kind {
        RootParamKind::Table(ranges) => assert_eq!(ranges.len(), 1),
        other @ (RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. }) => {
            panic!("first param is a table, got {other:?}")
        }
    }
    let second = container.chunks.iter().find(|c| c.fourcc == *b"ACCC").unwrap();
    assert_eq!(second.offset, second_tag + 24 + 8); // tag+8, not tag
}

#[test]
fn heap_writes_variant_appends_the_bitmap_uav() {
    let (shader, _) = one_table_shader();
    let variant = heap_writes_variant(&shader).expect("variant builds");
    assert_eq!(variant.len(), shader.len() + 24);
    let container = crate::Dxbc::parse(&variant).expect("variant parses");
    let chunk = container.chunk(b"RTS0").expect("RTS0 survives");
    let root = parse_rts0(&variant[chunk.offset..chunk.offset + chunk.size]).expect("RTS0 parses");
    assert_eq!(root.params.len(), 2);
    match &root.params[1].kind {
        RootParamKind::Descriptor { kind, register, space } => {
            assert_eq!((*kind, *register, *space), (4, crate::heap_writes::REGISTER, crate::heap_writes::SPACE));
        }
        other @ (RootParamKind::Table(_) | RootParamKind::Constants { .. }) => {
            panic!("last param is a descriptor, got {other:?}")
        }
    }
    // The stride variant still appends its SRV at t1.
    let strided = stride_table_variant(&shader).expect("stride variant builds");
    let container = crate::Dxbc::parse(&strided).unwrap();
    let chunk = container.chunk(b"RTS0").unwrap();
    let root = parse_rts0(&strided[chunk.offset..chunk.offset + chunk.size]).unwrap();
    assert!(matches!(root.params[1].kind, RootParamKind::Descriptor { kind: 3, register: 1, space: 32766 }));
}

/// A v1.1 root in the order the Direct3D serializer writes: header, parameter
/// bodies, static samplers, then the parameter headers. Two tables of one and
/// two ranges, four root constants and a root SRV, with `samplers` static
/// samplers of distinct bytes.
fn headers_last_root(samplers: u32) -> Vec<u8> {
    let mut words: Vec<u32> = vec![2, 4, 0, samplers, 0, 0x400];
    let at = |words: &Vec<u32>| 4 * u32::try_from(words.len()).unwrap();
    // Table 0: one range. Table 1: two ranges, written before their table body.
    let table0 = at(&words);
    words.extend([1, table0 + 8]);
    words.extend([0, 1, 7, 0, 0, 5]);
    let ranges1 = at(&words);
    words.extend([0, 1, 11, 1, 2, 0, 2, 1, 4, 2, 2, 9]);
    let table1 = at(&words);
    words.extend([2, ranges1]);
    let constants = at(&words);
    words.extend([500, 0, 4]);
    let descriptor = at(&words);
    words.extend([2, 3, 0]);
    let sampler_offset = at(&words);
    for sampler in 0..samplers {
        words.extend((0..13).map(|word| 0x5a00_0000 | (sampler << 8) | word));
    }
    let params_offset = at(&words);
    words.extend([0, 0, table0, 0, 0, table1, 1, 0, constants, 3, 0, descriptor]);
    words[2] = params_offset;
    words[4] = if samplers == 0 { 0 } else { sampler_offset };
    serialize(&words)
}

/// A container holding `root` as its RTS0 chunk, followed by another chunk.
fn container_of(root: &[u8]) -> Vec<u8> {
    let rts0_tag = 32 + 8;
    let mut shader = Vec::new();
    shader.extend_from_slice(b"DXBC");
    shader.extend_from_slice(&[0u8; 16]);
    shader.extend_from_slice(&1u32.to_le_bytes());
    shader.extend_from_slice(&0u32.to_le_bytes());
    shader.extend_from_slice(&2u32.to_le_bytes());
    shader.extend_from_slice(&u32::try_from(rts0_tag).unwrap().to_le_bytes());
    shader.extend_from_slice(&u32::try_from(rts0_tag + 8 + root.len()).unwrap().to_le_bytes());
    shader.extend_from_slice(b"RTS0");
    shader.extend_from_slice(&u32::try_from(root.len()).unwrap().to_le_bytes());
    shader.extend_from_slice(root);
    shader.extend_from_slice(b"ACCC");
    shader.extend_from_slice(&24u32.to_le_bytes());
    shader.extend_from_slice(&[0xc3u8; 24]);
    let total = u32::try_from(shader.len()).unwrap();
    shader[24..28].copy_from_slice(&total.to_le_bytes());
    shader
}

fn root_of(shader: &[u8]) -> (RootSig, Vec<u8>) {
    let container = crate::Dxbc::parse(shader).expect("the container parses");
    let chunk = container.chunk(b"RTS0").expect("RTS0 is there");
    let body = shader[chunk.offset..chunk.offset + chunk.size].to_vec();
    (parse_rts0(&body).expect("the root parses"), body)
}

#[test]
fn a_root_with_its_parameter_headers_last_takes_the_stride_table_too() {
    for samplers in [0, 2] {
        let shader = container_of(&headers_last_root(samplers));
        let (before, old_body) = root_of(&shader);
        assert_eq!(before.params.len(), 4);
        let variant = stride_table_variant(&shader).expect("the variant builds for this order");
        assert_eq!(variant.len(), shader.len() + 24);
        assert_eq!(u32::from_le_bytes(variant[24..28].try_into().unwrap()) as usize, variant.len());
        let (after, new_body) = root_of(&variant);
        // Every parameter the root had is as it was, and the stride table follows.
        assert_eq!(after.params.len(), 5);
        assert_eq!(format!("{:?}", &after.params[..4]), format!("{:?}", before.params));
        assert!(matches!(after.params[4].kind, RootParamKind::Descriptor { kind: 3, register: 1, space: 32766 }));
        assert_eq!(after.params[4].visibility, 0);
        assert_eq!((after.version, after.flags), (before.version, before.flags));
        // The static samplers are the same bytes.
        assert_eq!(after.static_samplers, before.static_samplers);
        assert_eq!(after.num_static_samplers, samplers);
        // The appended descriptor is volatile data, as the runtime's is.
        let params_offset = u32::from_le_bytes(new_body[8..12].try_into().unwrap()) as usize;
        let last = params_offset + 4 * 12;
        let descriptor = u32::from_le_bytes(new_body[last + 8..last + 12].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(new_body[descriptor + 8..descriptor + 12].try_into().unwrap()), 2);
        assert_eq!(new_body.len(), old_body.len() + 24);
        // The chunk after RTS0 moved by the growth and kept its bytes.
        let container = crate::Dxbc::parse(&variant).unwrap();
        let next = container.chunks.iter().find(|c| c.fourcc == *b"ACCC").unwrap();
        assert_eq!(&variant[next.offset..next.offset + next.size], &[0xc3u8; 24]);
        // The bitmap variant goes through the same rebuild.
        let (bitmap, _) = root_of(&heap_writes_variant(&shader).expect("the bitmap variant builds"));
        assert!(matches!(bitmap.params[4].kind, RootParamKind::Descriptor { kind: 4, .. }));
        assert_eq!(format!("{:?}", &bitmap.params[..4]), format!("{:?}", before.params));
    }
}

#[test]
fn a_root_as_the_title_serialises_it_keeps_its_bytes() {
    // The order the builder always handled: its output is what it was.
    let (shader, _) = one_table_shader();
    let variant = stride_table_variant(&shader).expect("variant builds");
    let (_, body) = root_of(&variant);
    // Header, the old parameter header with its offset moved by one header, the
    // new header, then the old table body.
    assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), 24);
    assert_eq!(u32::from_le_bytes(body[24 + 8..24 + 12].try_into().unwrap()), 36 + 12);
    assert_eq!(u32::from_le_bytes(body[36..40].try_into().unwrap()), 3);
    // The stride descriptor sits between the table's range and the samplers.
    let descriptor = u32::from_le_bytes(body[36 + 8..36 + 12].try_into().unwrap()) as usize;
    assert_eq!(descriptor, 48 + 8 + 24);
    assert_eq!(u32::from_le_bytes(body[16..20].try_into().unwrap()) as usize, descriptor + 12);
}

#[test]
fn a_root_whose_parts_run_into_its_parameter_headers_is_refused() {
    // A parameter body that claims to start inside the header array.
    let mut root = headers_last_root(1);
    let params_offset = u32::from_le_bytes(root[8..12].try_into().unwrap()) as usize;
    let inside = u32::try_from(params_offset + 4).unwrap();
    root[params_offset + 8..params_offset + 12].copy_from_slice(&inside.to_le_bytes());
    assert_eq!(stride_table_variant(&container_of(&root)), None);
    // Ranges that run past the end of the root.
    let mut root = headers_last_root(1);
    root[24..28].copy_from_slice(&1000u32.to_le_bytes());
    assert_eq!(stride_table_variant(&container_of(&root)), None);
    // Static samplers that run past the end of the root.
    let mut root = headers_last_root(1);
    root[12..16].copy_from_slice(&500u32.to_le_bytes());
    assert_eq!(stride_table_variant(&container_of(&root)), None);
}

/// A v1.1 root with parts on both sides of its parameter headers: one table's
/// body before them; its ranges, the constants and two static samplers after.
fn headers_in_the_middle_root() -> Vec<u8> {
    let mut words: Vec<u32> = vec![2, 2, 0, 2, 0, 0];
    let at = |words: &Vec<u32>| 4 * u32::try_from(words.len()).unwrap();
    let table = at(&words);
    words.extend([1, 0]);
    let params_offset = at(&words);
    words.extend([0, 0, table, 1, 0, 0]);
    let ranges = at(&words);
    words.extend([1, 1, 3, 4, 2, 6]);
    let constants = at(&words);
    words.extend([501, 2, 3]);
    let sampler_offset = at(&words);
    for sampler in 0..2 {
        words.extend((0..13).map(|word| 0x6b00_0000 | (sampler << 8) | word));
    }
    words[2] = params_offset;
    words[4] = sampler_offset;
    words[7] = ranges;
    let second_header = usize::try_from(params_offset).unwrap() / 4 + 3;
    words[second_header + 2] = constants;
    serialize(&words)
}

#[test]
fn parts_after_the_parameter_headers_move_with_them() {
    let shader = container_of(&headers_in_the_middle_root());
    let (before, old_body) = root_of(&shader);
    let variant = stride_table_variant(&shader).expect("the variant builds for this order");
    let (after, new_body) = root_of(&variant);
    assert_eq!(after.params.len(), 3);
    assert_eq!(format!("{:?}", &after.params[..2]), format!("{:?}", before.params));
    assert!(matches!(after.params[2].kind, RootParamKind::Descriptor { kind: 3, register: 1, space: 32766 }));
    assert_eq!(after.static_samplers, before.static_samplers);
    assert_eq!(after.static_samplers.len(), 2);
    // What came after the headers moved by the descriptor and the new header;
    // the table body before them stayed where it was.
    let word = |body: &[u8], at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap()) as usize;
    let old_params = word(&old_body, 8);
    let new_params = word(&new_body, 8);
    assert_eq!(new_params, old_params + 12);
    assert_eq!(word(&new_body, new_params + 8), word(&old_body, old_params + 8));
    assert_eq!(word(&new_body, new_params + 12 + 8), word(&old_body, old_params + 12 + 8) + 24);
    assert_eq!(word(&new_body, 16), word(&old_body, 16) + 24);
    assert_eq!(word(&new_body, 24 + 4), word(&old_body, 24 + 4) + 24);
    // Static samplers that would run past the end of the root are refused.
    let mut root = headers_in_the_middle_root();
    root[12..16].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(stride_table_variant(&container_of(&root)), None);
}

#[test]
fn the_stride_table_follows_an_appended_index_map() {
    // The provider derives a mesh stage's request this way: the title's root,
    // then the index map (which leaves the parameter headers last), then the
    // stride table.
    let title = serialize(&[2, 1, 24, 0, 0, 0x400, 1, 0, 36, 4, 5, 4]);
    let mapped = with_index_map(&container_of(&title)).expect("the map is appended");
    let strided = stride_table_variant(&mapped).expect("the stride table is appended");
    let (root, _) = root_of(&strided);
    assert_eq!(root.flags, 0x400);
    assert_eq!(root.params.len(), 3);
    assert!(matches!(root.params[0].kind, RootParamKind::Constants { register: 4, space: 5, num32: 4 }));
    assert!(matches!(root.params[1].kind, RootParamKind::Descriptor { kind: 3, register: 0, space: 32766 }));
    assert!(matches!(root.params[2].kind, RootParamKind::Descriptor { kind: 3, register: 1, space: 32766 }));
    // The chunk after the root keeps its bytes.
    let container = crate::Dxbc::parse(&strided).unwrap();
    let next = container.chunks.iter().find(|c| c.fourcc == *b"ACCC").unwrap();
    assert_eq!(&strided[next.offset..next.offset + next.size], &[0xc3u8; 24]);
}
