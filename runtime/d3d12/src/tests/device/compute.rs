use super::*;

#[test]
fn wave_range_compatibility_checks_interval_overlap() {
    let wave64_refusal = check_wave_range((64, 64), (32, 32)).unwrap();
    assert_eq!(wave64_refusal.tag, "host-lacks-wave64");
    assert!(wave64_refusal.detail.contains("host lacks wave64"));
    assert_eq!(check_wave_range((64, 64), (32, 64)), None);
    assert_eq!(check_wave_range((64, 64), (64, 64)), None);
    assert_eq!(check_wave_range((32, 32), (32, 32)), None);
    assert_eq!(check_wave_range((32, 32), (32, 64)), None);
    assert_eq!(check_wave_range((32, 64), (32, 32)), None);
    let wave32_refusal = check_wave_range((32, 32), (64, 64)).unwrap();
    assert_eq!(wave32_refusal.tag, "host-lacks-wave32");
    let range_refusal = check_wave_range((64, 128), (32, 32)).unwrap();
    assert_eq!(range_refusal.tag, "host-wave-range-32-32-excludes-64-128");
    assert_eq!(check_wave_range((64, 64), (0, 0)), None);
    assert_eq!(check_wave_range((64, 64), (64, 32)), None);
}

#[test]
fn only_a_64_lane_program_on_a_32_lane_host_is_translated_again() {
    assert!(needs_narrow_waves(Some((64, 64)), (32, 32)));
    assert!(!needs_narrow_waves(Some((64, 64)), (32, 64)));
    assert!(!needs_narrow_waves(Some((64, 64)), (64, 64)));
    assert!(!needs_narrow_waves(Some((32, 32)), (32, 32)));
    assert!(!needs_narrow_waves(None, (32, 32)));
    // The translation runs waves of 32, so a host limited below that cannot use it.
    assert!(!needs_narrow_waves(Some((64, 64)), (16, 16)));
}

#[test]
fn compute_compile_labels_distinguish_rooted_narrow_and_original_attempts() {
    let guest = "a".repeat(64);
    let rooted = "b".repeat(64);
    let narrow = format!("{rooted}_w32");
    assert_eq!(
        compute_compile_label(Some(&guest), Some(&rooted), 123),
        format!("CS aaaaaaaa request={rooted} bytes=123")
    );
    assert_eq!(
        compute_compile_label(Some(&guest), Some(&narrow), 456),
        format!("CS aaaaaaaa request={narrow} bytes=456")
    );
    assert_eq!(compute_compile_label(Some(&guest), None, 789), "CS aaaaaaaa request=original bytes=789");
}

#[test]
fn static_sampler_address_sanitization_maps_console_only_modes() {
    assert_eq!(sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE_WRAP), D3D12_TEXTURE_ADDRESS_MODE_WRAP);
    assert_eq!(
        sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE),
        D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE
    );
    assert_eq!(sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE(6)), D3D12_TEXTURE_ADDRESS_MODE_BORDER);
    assert_eq!(sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE(7)), D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE);
    assert_eq!(sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE(8)), D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE);
    assert_eq!(sanitize_static_sampler_address(D3D12_TEXTURE_ADDRESS_MODE(99)), D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
}

#[test]
fn xbox_root_flags_and_console_samplers_trigger_root_sanitization() {
    let rts0 = |flags: u32, addr_u: u32, addr_v: u32, addr_w: u32| -> Vec<u8> {
        let mut words = vec![2u32, 0, 24, 1, 24, flags];
        let mut sampler = [0u32; 13];
        sampler[1] = addr_u;
        sampler[2] = addr_v;
        sampler[3] = addr_w;
        words.extend(sampler);
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    assert!(!needs_root_sanitization(&rts0(0x400, 1, 2, 3)));
    assert!(needs_root_sanitization(&rts0(0x0100_0000, 1, 2, 3)));
    assert!(needs_root_sanitization(&rts0(0x0200_0000, 1, 2, 3)));
    assert!(needs_root_sanitization(&rts0(0x0300_0400, 1, 2, 3)));
    assert!(needs_root_sanitization(&rts0(0x400, 6, 3, 3)));
    assert!(needs_root_sanitization(&rts0(0x400, 3, 7, 3)));
    assert!(needs_root_sanitization(&rts0(0x400, 3, 3, 8)));
}

#[test]
fn sanitize_root_signature_desc_strips_xbox_flags_and_fixes_sampler_addresses() {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(6),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(7),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(8),
        ..Default::default()
    };
    let mut desc_1_1 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: 1,
                pStaticSamplers: &raw const sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAGS(0x0300_0000 | 0x400),
                ..Default::default()
            },
        },
    };
    let kept = unsafe { sanitize_root_signature_desc(&mut desc_1_1) }.expect("1_1 desc");
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].AddressU, D3D12_TEXTURE_ADDRESS_MODE_BORDER);
    assert_eq!(kept[0].AddressV, D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE);
    assert_eq!(kept[0].AddressW, D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE);
    assert_eq!(unsafe { desc_1_1.Anonymous.Desc_1_1.Flags.0 }, 0x400);

    let mut desc_1_0 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                Flags: D3D12_ROOT_SIGNATURE_FLAGS(0x0100_0000),
                ..Default::default()
            },
        },
    };
    let empty = unsafe { sanitize_root_signature_desc(&mut desc_1_0) }.expect("1_0 desc without samplers");
    assert!(empty.is_empty());
    assert_eq!(unsafe { desc_1_0.Anonymous.Desc_1_0.Flags.0 }, 0);
}
