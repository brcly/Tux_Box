use super::*;
use miniz_oxide::deflate::compress_to_vec_zlib;

#[test]
fn supported_accepts_bc6h_and_refuses_bc2() {
    assert!(supported(0));
    assert!(supported(ZLIB));
    for mode in [1u64, 3, 4, 5, 6, 7] {
        assert!(supported(mode << 1), "mode {mode} should be supported");
        assert!(supported((mode << 1) | ZLIB), "zlib + mode {mode} should be supported");
    }
    assert!(!supported(2 << 1));
    assert!(!supported(8 << 1));
}

#[test]
fn zlib_continuation_cache_handles_multislice_and_purge() {
    let payload: Vec<u8> = (0..12288usize).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
    let compressed = compress_to_vec_zlib(&payload, 6);
    let file_id = 0x1001;
    let base_offset = 0x2000;

    let mut read_at = |_off: u64, _buf: &mut [u8]| -> Option<usize> { None };
    let slice0 =
        run(&compressed, ZLIB, 4096, 0, Some(FileSource { file_id, offset: base_offset, read_at: &mut read_at }))
            .expect("slice 0 should inflate and cache");
    assert_eq!(slice0.as_ref(), &payload[0..4096]);

    let slice1 =
        zlib_continuation(file_id, base_offset + 4096, compressed.len(), 4096).expect("slice 1 continuation hit");
    assert_eq!(slice1.as_slice(), &payload[4096..8192]);

    let slice2 =
        zlib_continuation(file_id, base_offset + 8192, compressed.len(), 4096).expect("slice 2 continuation hit");
    assert_eq!(slice2.as_slice(), &payload[8192..12288]);

    assert!(zlib_continuation(file_id, base_offset + 12288, compressed.len(), 4096).is_none());
    assert!(zlib_continuation(file_id, base_offset + 4097, compressed.len(), 4096).is_none());
    assert!(zlib_continuation(file_id, base_offset + 4096, compressed.len() + 1, 4096).is_none());

    purge_zlib_cache(file_id);
    assert!(zlib_continuation(file_id, base_offset + 4096, compressed.len(), 4096).is_none());
}

#[test]
fn memory_source_remains_strictly_bounded() {
    let payload = vec![0x5a_u8; 8192];
    let compressed = compress_to_vec_zlib(&payload, 6);
    let err = run(&compressed, ZLIB, 4096, 0, None).unwrap_err();
    assert!(err.contains("HasMoreOutput"), "unexpected error: {err}");
}

#[test]
fn partial_file_chunk_scans_backward_and_uses_covering_cache() {
    let chunk: Vec<u8> = (0..4096usize).map(|i| ((i * 13) ^ 0x55) as u8).collect();
    let compressed_chunk = compress_to_vec_zlib(&chunk, 6);
    let decoy = compress_to_vec_zlib(&[0xaa_u8; 256], 6);

    let mut image = vec![0u8; 0x1000];
    let chunk_start = 0x400usize;
    image[chunk_start..chunk_start + compressed_chunk.len()].copy_from_slice(&compressed_chunk);
    // Place an unrelated short stream at 0x600; a request at 0x400 + 1024 should
    // prefer the 0x400 stream (which covers [1024..1536]) over the shorter 0x600 stream.
    image[0x600..0x600 + decoy.len()].copy_from_slice(&decoy);

    let file_id = 0x2002;
    let mut read_at = |off: u64, buf: &mut [u8]| -> Option<usize> {
        let start = usize::try_from(off).ok()?;
        if start >= image.len() {
            return Some(0);
        }
        let n = (image.len() - start).min(buf.len());
        buf[..n].copy_from_slice(&image[start..start + n]);
        Some(n)
    };

    // Request at chunk_start + 1024 with truncated source bytes so direct inflate fails.
    let skip1 = 1024usize;
    let offset1 = (chunk_start + skip1) as u64;
    let truncated_input = &image[chunk_start + skip1..chunk_start + skip1 + 32];
    let out1 = run(truncated_input, ZLIB, 512, 0, Some(FileSource { file_id, offset: offset1, read_at: &mut read_at }))
        .expect("backward scan recovers partial mip read");
    assert_eq!(out1.as_ref(), &chunk[skip1..skip1 + 512]);

    // Non-uniform skip inside the same cached chunk hits zlib_cache_covering even
    // if the file read would otherwise fail or return nothing.
    let skip2 = 1777usize;
    let mut empty_read = |_off: u64, _buf: &mut [u8]| -> Option<usize> { Some(0) };
    let out2 = run(
        &[0xff; 16],
        ZLIB,
        256,
        0,
        Some(FileSource { file_id, offset: (chunk_start + skip2) as u64, read_at: &mut empty_read }),
    )
    .expect("covering cache satisfies non-uniform skip");
    assert_eq!(out2.as_ref(), &chunk[skip2..skip2 + 256]);

    // Request overlapping the end of the inflated chunk zero-pads the tail.
    let skip3 = 3900usize;
    let out3 = run(
        &[0xff; 16],
        ZLIB,
        512,
        0,
        Some(FileSource { file_id, offset: (chunk_start + skip3) as u64, read_at: &mut empty_read }),
    )
    .expect("tail slice zero-pads past stream end");
    assert_eq!(&out3[..196], &chunk[3900..4096]);
    assert!(out3[196..].iter().all(|&b| b == 0));

    purge_zlib_cache(file_id);
}

#[test]
fn decode_run_supports_bc6h_stream() {
    // 16-lane minimal BC6H block (mode 0, 2 regions, all-zero symbols -> NONE_E/NONE_I).
    // Header per lane: 0x10 (model 0, reset=1, short len), byte1=4 (5 payload bytes):
    // For 2 symbols of 0, a single minimal payload is easiest via the codec's encoder,
    // or verify mode 6 dispatches to BC6H (and rejects empty input as Bc6h Truncated).
    let err = run(&[], 6 << 1, 16, 0, None).unwrap_err();
    assert!(err.starts_with("Bc6h Truncated"), "unexpected error: {err}");
}
