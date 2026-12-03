use super::declarations;

fn compile(name: &str, decls: &str, threads: u32, guest_words: usize) {
    let home = std::env::var("HOME").unwrap_or_default();
    let dxc = std::path::PathBuf::from(&home).join(".local/bin/dxc");
    let dxv = std::path::PathBuf::from(&home).join(".local/bin/dxv");
    if !dxc.is_file() || !dxv.is_file() {
        return;
    }
    let hlsl = format!(
        "RWStructuredBuffer<uint> o : register(u0);\ngroupshared uint guest[{guest_words}];\n{decls}\n\
         [numthreads({threads}, 1, 1)]\nvoid main(uint3 gtid : SV_GroupThreadID) {{\n\
             uint tb_wave_tid = gtid.x;\n    tb_page_init(tb_wave_tid);\n\
             guest[tb_wave_tid % {guest_words}u] = tb_wave_tid;\n\
             uint acc = 0u;\n\
             [loop] for (uint k = 0u; k < 5u; ++k) {{\n\
                 uint2 m = tb_page_ballot(tb_wave_tid, ((tb_wave_tid + k) & 3u) == 0u);\n\
                 acc += countbits(m.x) + countbits(m.y) + tb_page_read(tb_wave_tid, tb_wave_tid * k, k);\n\
             }}\n    o[tb_wave_tid] = acc + guest[(tb_wave_tid + 1u) % {guest_words}u];\n}}\n"
    );
    let dir = std::env::temp_dir().join(format!("tuxbox_page_waves_{name}"));
    let _ = std::fs::create_dir_all(&dir);
    let (h, c) = (dir.join("s.hlsl"), dir.join("s.cso"));
    std::fs::write(&h, &hlsl).unwrap();
    let out = std::process::Command::new(&dxc)
        .args(["-O3", "-T", "cs_6_6", "-E", "main", "-Fo"])
        .arg(&c)
        .arg(&h)
        .output()
        .unwrap();
    assert!(out.status.success(), "{name}: {}\n{hlsl}", String::from_utf8_lossy(&out.stderr));
    let v = std::process::Command::new(&dxv).arg(&c).output().unwrap();
    assert!(v.status.success(), "{name}: {}", String::from_utf8_lossy(&v.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn banked_and_legacy_forms_respect_lds_and_validate() {
    // Plenty of room: 3-bank ballot + double-buffered read.
    let roomy = declarations([256, 1, 1], false, Some(4));
    assert!(roomy.contains("page_bits[24]") && roomy.contains("tb_pr_bank"), "{roomy}");
    compile("roomy", &roomy, 256, 1);

    // 128-thread mesh layout uses 4 words/bank (12 total) and 128 lanes/bank (256 total).
    let mesh = declarations([128, 1, 1], false, Some(8));
    assert!(mesh.contains("page_bits[12]") && mesh.contains("page_lane_values[256]"), "{mesh}");
    compile("mesh128", &mesh, 128, 2);

    let bl = declarations([8, 8, 1], true, Some(4));
    assert!(bl.contains("page_bits[192]"), "{bl}");
    compile("branchless", &bl, 64, 1);

    // Unknown guest LDS or a nearly full allocation keeps the original form.
    for lds in [None, Some(32768 - 4 * (8 + 256))] {
        let legacy = declarations([256, 1, 1], false, lds);
        assert!(legacy.contains("page_bits[8]") && !legacy.contains("tb_pb_bank"), "{legacy}");
    }
    let full_words = (32768 - 4 * (8 + 256)) / 4;
    compile("legacy_full", &declarations([256, 1, 1], false, Some(full_words * 4)), 256, full_words);

    // 3-bank ballot fits but double-buffered read does not.
    let mid = 32768 - 4 * (24 + 256);
    let single_read = declarations([256, 1, 1], false, Some(mid));
    assert!(single_read.contains("page_bits[24]") && !single_read.contains("tb_pr_bank"), "{single_read}");
    compile("single_read", &single_read, 256, mid / 4);
}

#[test]
fn groupshared_bytes_sizes_arrays_and_defines() {
    use super::super::groupshared_bytes;
    assert_eq!(groupshared_bytes("groupshared uint a[4];\ngroupshared uint2 b;"), Some(24));
    assert_eq!(groupshared_bytes("#define TB_LDS_WORDS 1024u\ngroupshared uint tb_lds[TB_LDS_WORDS];"), Some(4096));
    assert_eq!(
        groupshared_bytes("#define TB_LDS_WORDS 1024u\ngroupshared uint64_t tb_lds64[TB_LDS_WORDS / 2u];"),
        Some(4096)
    );
    assert_eq!(groupshared_bytes("groupshared CustomStruct s[4];"), None);
}
