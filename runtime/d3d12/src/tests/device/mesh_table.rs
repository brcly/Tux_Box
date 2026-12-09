use super::*;
use tuxbox_dxbc::rootsig::RootParam;

fn mirror(ranges: Vec<RootRange>) -> RootSig {
    RootSig {
        version: 2,
        flags: 0,
        params: vec![RootParam { visibility: 5, kind: RootParamKind::Table(ranges) }],
        num_static_samplers: 0,
        static_samplers: Vec::new(),
    }
}

fn range(kind: u32, first: u32, space: u32, count: u32, offset: u32) -> RootRange {
    RootRange { range_type: kind, num: count, base_register: first, space, offset_in_table: offset }
}

#[test]
fn refinement_requires_a_well_formed_portable_pixel_container() {
    let mut bytes = b"DXBC".to_vec();
    bytes.extend([0u8; 20]);
    for word in [72u32, 1, 36] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(b"DXIL");
    for word in [28u32, 0x60, 7, u32::from_le_bytes(*b"DXIL"), 0x100, 16, 4] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(b"BC\xc0\xde");
    assert!(super::super::shader_cache::portable_pixel(&bytes));
    let mut compute = bytes.clone();
    compute[44..48].copy_from_slice(&0x50060u32.to_le_bytes());
    assert!(!super::super::shader_cache::portable_pixel(&compute));
    bytes[68..72].copy_from_slice(b"NOBC");
    assert!(!super::super::shader_cache::portable_pixel(&bytes));
    assert!(!super::super::shader_cache::portable_pixel(&bytes[..68]));
}

#[test]
fn a_resource_free_pixel_stage_consumes_none_of_a_wide_mirror() {
    let root = mirror(vec![range(0, 0, 1, 9, 0)]);
    assert_eq!(pixel_mirror_accesses(&root, &[(0, 1)], &[]), Some(vec![(0, Vec::new())]));
}

#[test]
fn sparse_pixel_accesses_do_not_consume_the_holes_between_them() {
    let root = mirror(vec![range(0, 0, 1, 9, 0)]);
    assert_eq!(
        pixel_mirror_accesses(&root, &[(0, 1)], &[[4, 1, 2, 2], [3, 1, 8, 8]]),
        Some(vec![(0, vec![(0, 2..3), (0, 8..9)])])
    );
}

#[test]
fn arrays_intersect_register_spaces_classes_and_appended_range_offsets() {
    let root = mirror(vec![range(0, 4, 2, 3, 2), range(2, 8, 2, 4, u32::MAX), range(1, 4, 2, 2, 12)]);
    assert_eq!(
        pixel_mirror_accesses(&root, &[(0, 1)], &[[4, 2, 3, 5], [2, 2, 9, 10], [6, 2, 5, 6], [4, 3, 4, 6]]),
        Some(vec![(0, vec![(0, 2..4), (1, 13..14), (2, 6..8)])])
    );
}

#[test]
fn unrelated_and_sampler_resources_do_not_expand_a_resource_mirror() {
    let root = mirror(vec![range(0, 0, 1, 9, 0)]);
    assert_eq!(
        pixel_mirror_accesses(&root, &[(0, 1)], &[[1, 1, 0, 0], [4, 2, 0, 8], [4, 1, 10, 20]]),
        Some(vec![(0, Vec::new())])
    );
}

#[test]
fn unknown_or_inverted_resource_metadata_does_not_replace_conservative_spans() {
    let root = mirror(vec![range(0, 0, 1, 9, 0)]);
    for resources in [[[99, 1, 0, 0]], [[4, 1, 8, 2]], [[1, 1, 8, 2]]] {
        assert!(pixel_mirror_accesses(&root, &[(0, 1)], &resources).is_none());
    }
}

#[test]
fn invalid_mirror_parameters_do_not_look_resource_free() {
    let mut root = mirror(vec![range(0, 0, 1, 9, 0)]);
    assert!(pixel_mirror_accesses(&root, &[(1, 1)], &[]).is_none());
    root.params[0].visibility = 7;
    assert!(pixel_mirror_accesses(&root, &[(0, 1)], &[]).is_none());
}

#[test]
fn copies_of_root_constants_and_descriptors_leave_the_table_mirrors_refined() {
    // A mesh table also gives the pixel stage copies of the root constants and
    // descriptors it moves. They hold no table records, so a resource-free
    // pixel stage still consumes none of the table mirror's, whose holes may
    // hold anything (Lanes `mesh-descriptor-empty`).
    let mut root = mirror(vec![range(0, 0, 1, 9, 0)]);
    root.params.push(RootParam { visibility: 5, kind: RootParamKind::Constants { register: 500, space: 0, num32: 1 } });
    root.params.push(RootParam { visibility: 5, kind: RootParamKind::Descriptor { kind: 3, register: 0, space: 1 } });
    assert_eq!(pixel_mirror_accesses(&root, &[(1, 2), (0, 1), (2, 3)], &[]), Some(vec![(0, Vec::new())]));
    assert_eq!(pixel_mirror_accesses(&root, &[(0, 1), (1, 2)], &[[4, 1, 8, 8]]), Some(vec![(0, vec![(0, 8..9)])]));
}

#[test]
fn unbounded_overflowing_or_unknown_ranges_stay_conservative_even_without_resources() {
    for ranges in [
        vec![range(0, 0, 1, u32::MAX, 0)],
        vec![range(0, u32::MAX, 1, 2, 0)],
        vec![range(0, 0, 1, 9, u32::MAX - 4)],
        vec![range(3, 0, 1, 9, 0)],
    ] {
        assert!(pixel_mirror_accesses(&mirror(ranges), &[(0, 1)], &[]).is_none());
    }
}

#[test]
fn duplicate_resource_rows_do_not_duplicate_materialization() {
    let root = mirror(vec![range(0, 0, 1, 9, 0)]);
    assert_eq!(
        pixel_mirror_accesses(&root, &[(0, 1)], &[[4, 1, 2, 2], [4, 1, 2, 2]]),
        Some(vec![(0, vec![(0, 2..3)])])
    );
}

/// A container holding one console mesh program, which reads a structured
/// buffer at t7 in space 1 from slot 2 of the table in root parameter 0.
fn console_mesh() -> Vec<u8> {
    console_mesh_reading([3, 16, 1, 7, 0x009], [0x300, 16, 7, 64, 0x00904], [5, 1, 7, 7])
}

/// A container holding one console mesh program with one user-data row, one
/// used-resource row and the PSV resource row that names what it reads.
fn console_mesh_reading(user: [u32; 5], used: [u32; 5], resource: [u32; 4]) -> Vec<u8> {
    let words = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
    let mut program = vec![0u8; 0x100];
    program[..8].copy_from_slice(b"FSSM\x01\x01\0\0");
    for (field, count, row) in [(0xe8, 0xf8, user), (0xf0, 0xfc, used)] {
        let offset = (program.len() - 16) as u64;
        program[field..field + 8].copy_from_slice(&offset.to_le_bytes());
        program[count..count + 4].copy_from_slice(&1u32.to_le_bytes());
        program.extend(words(&row));
    }
    let size = (program.len() - 16) as u32;
    program[8..12].copy_from_slice(&size.to_le_bytes());
    // One stored deflate block and its Adler-32.
    let mut zlib = vec![0x78, 0x01, 0x01];
    zlib.extend((program.len() as u16).to_le_bytes());
    zlib.extend((!(program.len() as u16)).to_le_bytes());
    zlib.extend(&program);
    let (a, b) = program.iter().fold((1u32, 0u32), |(a, b), &byte| {
        let a = (a + u32::from(byte)) % 65521;
        (a, (b + a) % 65521)
    });
    zlib.extend((b << 16 | a).to_be_bytes());
    let mut section = b"XBCH".to_vec();
    section.extend(3u32.to_le_bytes());
    section.extend((zlib.len() as u64).to_le_bytes());
    section.extend((program.len() as u64).to_le_bytes());
    section.extend(zlib);
    let mut dxil = words(&[13 << 16 | 0x60, 0]);
    dxil.extend(b"DXIL");
    dxil.extend([0; 12]);
    dxil.extend(b"XDAT");
    dxil.extend(words(&[1, 36, 13, 48, section.len() as u32]));
    dxil.extend(section);
    dxil.resize(dxil.len().next_multiple_of(4), 0);
    let mut psv = words(&[0, 1, 16]);
    psv.extend(words(&resource));
    let mut bytes = b"DXBC".to_vec();
    bytes.extend([0u8; 16]);
    let total = 40 + 8 + dxil.len() + 8 + psv.len();
    bytes.extend(words(&[1, total as u32, 2, 40, (48 + dxil.len()) as u32]));
    for (tag, part) in [(b"DXIL", &dxil), (b"PSV0", &psv)] {
        bytes.extend(tag);
        bytes.extend((part.len() as u32).to_le_bytes());
        bytes.extend(part);
    }
    bytes
}

/// A mesh request uses the bound root byte for byte, including its static
/// samplers and paging parameters. Replacing it preserves the console program.
#[test]
fn mesh_request_replaces_the_embedded_root_and_reuses_an_exact_match() {
    use super::super::shader_cache::mesh_request;
    use std::borrow::Cow;
    let root: Vec<_> = [2u32, 1, 24, 0, 0, 0, 1, 7, 36, 501, 0, 1].into_iter().flat_map(u32::to_le_bytes).collect();
    let shader = console_mesh();
    let original = mesh_request(&shader, &root).unwrap();
    assert!(matches!(mesh_request(&original, &root), Some(Cow::Borrowed(_))));
    let mut changed = root;
    changed[36..40].copy_from_slice(&502u32.to_le_bytes());
    let replaced = mesh_request(&original, &changed).unwrap();
    let dxbc = tuxbox_dxbc::Dxbc::parse(&replaced).unwrap();
    let part = dxbc.chunk(b"RTS0").unwrap();
    assert_eq!(&replaced[part.offset..part.offset + part.size], changed);
    assert_eq!(replaced, mesh_request(&shader, &changed).unwrap());
}

/// A draw with a reflected table is not skipped under descriptor paging, and
/// its programs read `ResourceDescriptorHeap` with the title's indices. Without
/// the map those select other descriptors in the smaller visible heap.
#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn a_table_whose_root_indexes_the_heap_directly_has_the_index_map() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut device: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
        return;
    }
    let device = device.unwrap();
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 4,
        RegisterSpace: 1,
        ..Default::default()
    };
    let table = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range },
        },
    };
    for direct in [false, true] {
        let flags =
            if direct { D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED } else { Default::default() };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &table,
                    Flags: flags,
                    ..Default::default()
                },
            },
        };
        let mut blob = None;
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        let root = RootSource::new(unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())
        });
        let table = reflected(&device, &root, &console_mesh(), None, 0, &[], MeshRoot::Mapped)
            .unwrap()
            .expect("a reflected table");
        assert_eq!(table.layout.direct_resources, direct);
        assert_eq!(table.index_map.is_some(), direct, "direct indexing {direct}");
        // Without a translation that can read the map the root gets none.
        let plain = reflected(&device, &root, &console_mesh(), None, 0, &[], MeshRoot::Title)
            .unwrap()
            .expect("a reflected table");
        assert!(plain.index_map.is_none());
        // The stride table goes with the map, after it, and only when asked for.
        assert!(table.heap_strides.is_none() && plain.heap_strides.is_none());
        let strided = reflected(&device, &root, &console_mesh(), None, 0, &[], MeshRoot::Strided)
            .unwrap()
            .expect("a reflected table");
        assert_eq!(strided.heap_strides.is_some(), direct, "direct indexing {direct}");
        assert_eq!(root_gains(&strided), if direct { MeshRoot::Strided } else { MeshRoot::Title });
        assert_eq!(root_gains(&table), if direct { MeshRoot::Mapped } else { MeshRoot::Title });
        for pipeline in [&plain, &table, &strided] {
            let mesh = console_mesh();
            let request = super::super::shader_cache::mesh_request(&mesh, pipeline.layout.payload()).unwrap();
            let dxbc = tuxbox_dxbc::Dxbc::parse(&request).unwrap();
            let part = dxbc.chunk(b"RTS0").unwrap();
            let root = parse_rts0(&request[part.offset..part.offset + part.size]).unwrap();
            assert!(MeshLayout::from_shader(&mesh, &root).unwrap().replacements.is_empty());
            assert_eq!(root.params[0].visibility, 7);
            let paging: Vec<_> = root
                .params
                .iter()
                .filter_map(|parameter| match parameter.kind {
                    RootParamKind::Descriptor { kind: 3, register, space: 32766 } => Some(register),
                    RootParamKind::Table(_) | RootParamKind::Constants { .. } | RootParamKind::Descriptor { .. } => {
                        None
                    }
                })
                .collect();
            let expected: Vec<_> =
                (0..u32::from(pipeline.index_map.is_some()) + u32::from(pipeline.heap_strides.is_some())).collect();
            assert_eq!(paging, expected);
        }
        if direct {
            assert!(strided.heap_strides > strided.index_map.map(|map| map.slot));
        }
        assert!(plain.index_map.is_none());
    }
}

/// A container with only a PSV0 part, naming `resources`.
fn psv_only(resources: &[[u32; 4]]) -> Vec<u8> {
    let words = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
    let mut psv = words(&[0, resources.len() as u32, 16]);
    psv.extend(resources.iter().flat_map(|row| words(row)));
    let mut bytes = b"DXBC".to_vec();
    bytes.extend([0u8; 16]);
    bytes.extend(words(&[1, (36 + 8 + psv.len()) as u32, 1, 36]));
    bytes.extend(b"PSV0");
    bytes.extend((psv.len() as u32).to_le_bytes());
    bytes.extend(psv);
    bytes
}

/// The pixel program of a mesh pipeline is translated against the title's
/// root, so it names a root constant or descriptor by the register that root
/// declares. A mesh program that reads the same parameter at another register
/// gets it mesh-only, at its own register; the pixel stage then needs a copy
/// at the declared one, as a rewritten table has. ProjectScarlett's deferred
/// mesh materials read b501 where their root declares b500, and without the
/// copy vkd3d-proton refused each pipeline ("Failed to remap CBV 0:500").
#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn a_rewritten_root_parameter_keeps_a_pixel_copy_at_its_declared_register() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut device: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
        return;
    }
    let device = device.unwrap();
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 500, RegisterSpace: 0, Num32BitValues: 2 },
        },
    };
    let buffer = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 1, RegisterSpace: 3, ..Default::default() },
        },
    };
    // The mesh program reads parameter 0 from s17 on, under its own register.
    // Its pixel program's records name that register or the declared one.
    let cases = [
        (constants, [0, 0, 2, 501, 0x009], [2, 0, 501, 0, 0x00904], [2, 0, 501, 501], [2, 0, 500, 500]),
        (buffer, [1, 0, 2, 4, 0x009], [0x100, 0, 4, 1, 0x00904], [4, 3, 4, 4], [4, 3, 1, 1]),
    ];
    for (parameter, user, used, resource, pixel) in
        cases.into_iter().flat_map(|(parameter, user, used, resource, root)| {
            [resource, root].map(|pixel| (parameter, user, used, resource, pixel))
        })
    {
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &parameter,
                    ..Default::default()
                },
            },
        };
        let mut blob = None;
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        let root = RootSource::new(unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize())
        });
        let declared = format!("{:?}", parse_rts0(root.payload()).unwrap().params[0].kind);
        let mesh = console_mesh_reading(user, used, resource);
        let table = reflected(&device, &root, &mesh, Some(&psv_only(&[pixel])), 0, &[], MeshRoot::Title)
            .unwrap_or_else(|error| panic!("pixel records {pixel:?}: {error}"))
            .expect("a reflected table");
        let host = parse_rts0(table.layout.payload()).unwrap();
        assert_eq!(host.params[0].visibility, 7, "the rewritten parameter is the mesh program's");
        assert_ne!(format!("{:?}", host.params[0].kind), declared);
        let &(copy, _) = table.mirrors.iter().find(|&&(_, guest)| guest == 0).expect("a pixel copy of parameter 0");
        let copy = &host.params[copy as usize];
        assert_eq!((copy.visibility, format!("{:?}", copy.kind)), (5, declared));
    }
}

/// With read residency a draw's whole heap is narrowed to the views its
/// programs note reading, so a mesh stage that indexes the heap must note its
/// reads too. It does only where the bitmap's root UAV is visible to it.
/// ProjectScarlett's deferred meshes read their vertex colours from a heap
/// Texture1D: hidden from the bitmap, the texture was never gathered, read
/// zero, and the pixel stage wrote zero albedo (black walls).
#[test]
#[cfg_attr(miri, ignore = "calls D3D12CreateDevice, which Miri cannot emulate")]
fn a_mesh_stage_that_indexes_the_heap_sees_the_bitmap_it_notes_reads_in() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    if !crate::device::placement::read_residency_enabled() {
        return;
    }
    let mut device: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
        return;
    }
    let device = device.unwrap();
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 4,
        RegisterSpace: 1,
        ..Default::default()
    };
    let table = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range },
        },
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &table,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    let mut blob = None;
    unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let root =
        RootSource::new(unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()) });
    for gains in [MeshRoot::Mapped, MeshRoot::Strided] {
        let table =
            reflected(&device, &root, &console_mesh(), None, 0, &[], gains).unwrap().expect("a reflected table");
        let slot = table.heap_writes.expect("a root that indexes the heap takes the bitmap");
        let host = parse_rts0(table.layout.payload()).unwrap();
        let bitmap = &host.params[slot as usize];
        assert!(
            matches!(
                bitmap.kind,
                RootParamKind::Descriptor {
                    kind: 4,
                    register: tuxbox_dxbc::heap_writes::REGISTER,
                    space: tuxbox_dxbc::heap_writes::SPACE
                }
            ),
            "{:?}",
            bitmap.kind
        );
        // 0 is every stage, 7 the mesh stage; the amplification stage (6)
        // indexes the heap through the same root.
        assert_eq!(bitmap.visibility, 0, "{gains:?}");
    }
}
