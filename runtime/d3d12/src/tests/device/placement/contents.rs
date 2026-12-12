use super::Digest;
use super::digest::Hasher;
use super::{Mip, same_mips};
use windows::Win32::Graphics::Direct3D12::*;

#[test]
fn gpu_page_alias_validation_rejects_overlapping_writes_only_when_remapped() {
    use super::remapped::{Span, conflicts};
    let span = |from, to, mapped, write| Span { from, to, mapped, write };
    let writer = span(0x1000, 0x3000, true, true);
    assert!(conflicts(&mut [span(0x2000, 0x4000, false, false), writer]));
    assert!(conflicts(&mut [span(0x2000, 0x4000, true, true), writer]));
    assert!(conflicts(&mut [span(0x2000, 0x4000, true, false), span(0x1000, 0x3000, false, true)]));
    assert!(!conflicts(&mut [span(0x3000, 0x4000, true, true), writer]));
    assert!(!conflicts(&mut [span(0x2000, 0x4000, false, true), span(0x1000, 0x3000, false, false)]));
    assert!(!conflicts(&mut [span(0x2000, 0x4000, true, false), span(0x1000, 0x3000, false, false)]));
}

fn mip(source: u64, end: u64) -> Mip {
    Mip {
        slice: 0,
        level: 0,
        source: source..end,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
        elements: 4,
        element_bytes: 256,
        rows: 2,
        bytes: 512,
    }
}

#[test]
fn same_mips_only_match_identical_plans() {
    assert!(same_mips(&[mip(0, 512)], &[mip(0, 512)]));
    assert!(!same_mips(&[mip(0, 512)], &[mip(1, 512)]));
    assert!(!same_mips(&[mip(0, 512), mip(512, 1024)], &[mip(0, 512)]));
    let mut moved = mip(0, 512);
    moved.elements = 8;
    assert!(!same_mips(&[mip(0, 512)], &[moved]));
}

#[test]
#[cfg_attr(miri, ignore = "takes too long under Miri")]
fn a_change_to_any_one_byte_is_noticed() {
    let mut bytes: Vec<u8> = (0..4096 + 17).map(|i| (i * 31 % 251) as u8).collect();
    let before = Digest::of(&bytes);
    assert_eq!(before, Digest::of(&bytes.clone()));
    for at in 0..bytes.len() {
        for bit in [1, 0x80] {
            bytes[at] ^= bit;
            assert_ne!(Digest::of(&bytes), before, "byte {at} bit {bit:#x}");
            bytes[at] ^= bit;
        }
    }
}

#[test]
fn changes_that_cancel_in_a_sum_are_noticed() {
    let mut bytes = vec![0u8; 256];
    (bytes[0], bytes[32]) = (1, 2);
    let before = Digest::of(&bytes);
    (bytes[0], bytes[32]) = (2, 1);
    assert_ne!(Digest::of(&bytes), before, "two words of one lane swapped");
    (bytes[0], bytes[32], bytes[8]) = (0, 0, 3);
    assert_ne!(Digest::of(&bytes), before);
}

#[test]
fn zeros_of_different_lengths_differ() {
    let zeros = [0u8; 96];
    let digests: Vec<_> = (1..=zeros.len()).map(|length| Digest::of(&zeros[..length])).collect();
    for (i, digest) in digests.iter().enumerate() {
        assert!(!digests[i + 1..].contains(digest), "length {}", i + 1);
    }
}

#[test]
fn a_digest_built_from_pieces_equals_the_whole() {
    let bytes: Vec<u8> = (0..3 * 4096 + 77).map(|i| (i * 131 % 251) as u8).collect();
    for length in [0, 1, 31, 32, 33, 95, 96, 4095, 4096, 4097, 8192 + 40, bytes.len()] {
        let whole = Digest::of(&bytes[..length]);
        for step in [1, 3, 7, 32, 33, 100, 1000] {
            let mut hasher = Hasher::new();
            bytes[..length].chunks(step).for_each(|piece| hasher.update(piece));
            assert_eq!(hasher.finish(), whole, "length {length} in pieces of {step}");
        }
        // Uneven pieces, including empty ones.
        let mut hasher = Hasher::new();
        let mut at = 0;
        for (i, size) in [0, 5, 0, 27, 64, 1, 300].iter().cycle().enumerate() {
            if at >= length || i > 10_000 {
                break;
            }
            let end = (at + size).min(length);
            hasher.update(&bytes[at..end]);
            at = end;
        }
        assert_eq!(hasher.finish(), whole, "length {length} in uneven pieces");
    }
}

/// The GPU digests each 4 KiB chunk of a mip on its own and the CPU folds
/// them in order (`queue_copies::into_title`), so a digest must be exactly
/// that fold.
#[test]
fn a_digest_is_the_fold_of_its_4_kib_chunks() {
    let bytes: Vec<u8> = (0..5 * 4096 + 13).map(|i| (i * 37 % 253) as u8).collect();
    for length in [0, 1, 32, 100, 4096, 4097, 2 * 4096, bytes.len()] {
        let chunks: Vec<[u64; 4]> = bytes[..length].chunks(4096).map(super::digest::chunk_lanes).collect();
        assert_eq!(Digest::from_chunks(&chunks, length), Digest::of(&bytes[..length]), "length {length}");
    }
    // Chunks digested in another order give another digest.
    let mut chunks: Vec<[u64; 4]> = bytes[..2 * 4096].chunks(4096).map(super::digest::chunk_lanes).collect();
    chunks.swap(0, 1);
    assert_ne!(Digest::from_chunks(&chunks, 2 * 4096), Digest::of(&bytes[..2 * 4096]));
}

#[test]
#[cfg_attr(miri, ignore = "calls GetModuleHandleW, which Miri cannot emulate")]
fn a_guarded_digest_of_guest_memory_equals_the_digest_of_a_copy() {
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    assert!(super::guarded_copy::available());
    const PAGE: usize = 4096;
    let base = unsafe { VirtualAlloc(None, 3 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    let memory = unsafe { std::slice::from_raw_parts_mut(base, 3 * PAGE) };
    memory.iter_mut().enumerate().for_each(|(i, b)| *b = (i * 7 + i / 251) as u8);
    for (start, length) in [(0, 0), (0, 1), (3, 29), (5, 64), (31, 33), (0, 3 * PAGE), (17, 2 * PAGE + 100)] {
        for split in [0, 1, 32, 45, 4097] {
            let split = split.min(length);
            let mut hasher = Hasher::new();
            unsafe {
                assert!(hasher.update_guest(base.add(start), split));
                assert!(hasher.update_guest(base.add(start + split), length - split));
            }
            assert_eq!(
                hasher.finish(),
                Digest::of(&memory[start..start + length]),
                "{start}+{length} split at {split}"
            );
        }
    }
    // A page the title protects after any check fails the digest; the thread goes on.
    let mut old = PAGE_PROTECTION_FLAGS::default();
    unsafe { VirtualProtect(base.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old).unwrap() };
    for (start, length) in [(0, 2 * PAGE), (PAGE - 8, 16), (PAGE + 5, 3), (PAGE - 64, 64 + 31)] {
        let mut hasher = Hasher::new();
        assert!(!unsafe { hasher.update_guest(base.add(start), length) }, "{start}+{length}");
    }
    let mut hasher = Hasher::new();
    assert!(unsafe { hasher.update_guest(base, PAGE) });
    assert_eq!(hasher.finish(), Digest::of(&memory[..PAGE]));
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE).unwrap() };
}

pub(super) fn hardware_device() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    let mut index = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
            continue;
        }
        let mut device = None;
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
            return device;
        }
    }
    None
}

/// What each placement sub-step costs per MiB of guest texture, for the
/// layouts titles place. Run with `--ignored --nocapture` on a GPU.
#[test]
#[ignore]
fn placement_step_cost() {
    use super::{Images, Texture, upload::Transfer};
    use crate::submit_profile::{Step, Tally};
    use std::sync::Arc;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    let Some(device) = hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let images = Arc::new(Images::default());
    let mut transfer = Transfer::new(&device).unwrap();
    for (name, format, layout, mips) in [
        ("BC1 0x105", DXGI_FORMAT_BC1_UNORM, 0x105, 12),
        ("BC7 0x10a", DXGI_FORMAT_BC7_UNORM, 0x10a, 12),
        ("RGBA8 0x105", DXGI_FORMAT_R8G8B8A8_UNORM, 0x105, 12),
        ("RGBA8 0x100", DXGI_FORMAT_R8G8B8A8_UNORM, 0x100, 1),
    ] {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2048,
            Height: 2048,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(layout),
            ..Default::default()
        };
        let Ok(plane) = super::color_plane(&desc) else {
            println!("{name}: no plane");
            continue;
        };
        let size = plane.size as usize;
        let memory = unsafe { VirtualAlloc(None, size + (1 << 16), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let address = (memory as u64).next_multiple_of(plane.alignment);
        let texture = match Texture::new(&device, &images, address, &desc, None) {
            Ok(texture) => texture,
            Err(error) => {
                println!("{name}: {error}");
                unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
                continue;
            }
        };
        let guest = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, size) };
        let mib = size as f64 / 1048576.0;
        let report = |what: &str, tally: &Tally, steps: &[Step]| {
            let mut line = format!("{name} {mib:.1} MiB {what}:");
            for &step in steps {
                let (ns, units) = tally.time(step);
                line += &format!(" {} {:.3} ms/MiB ({units})", step.name(), ns as f64 * 1e-6 / mib);
            }
            println!("{line}");
        };
        for round in 0..3u8 {
            guest.iter_mut().enumerate().for_each(|(i, b)| *b = (i as u8).wrapping_mul(31).wrapping_add(round));
            transfer.back(&device, &images, std::slice::from_ref(&texture)).unwrap();
            let mut tally = Tally::on();
            transfer
                .refresh(
                    &device,
                    std::slice::from_ref(&texture),
                    crate::device::placement::tracking::arrival(),
                    &mut tally,
                )
                .unwrap();
            report("changed", &tally, &[Step::Read, Step::Digest, Step::Upload, Step::Detile]);
            let mut tally = Tally::on();
            transfer
                .refresh(
                    &device,
                    std::slice::from_ref(&texture),
                    crate::device::placement::tracking::arrival(),
                    &mut tally,
                )
                .unwrap();
            report("unchanged", &tally, &[Step::Read, Step::Digest, Step::Upload]);
        }
        drop(texture);
        unsafe { VirtualFree(memory, 0, MEM_RELEASE).unwrap() };
    }
}

#[test]
fn a_future_mapping_preserves_disjoint_byte_offsets_and_can_repeat_a_page() {
    use super::remapped::{Span, conflicts, possible_pages};
    let mut spans = Vec::new();
    let mut add =
        |range, mapped, write| possible_pages(range, |r| spans.push(Span { from: r.start, to: r.end, mapped, write }));
    // The first four bytes and the final four of this texture use different tiles.
    add(0x1fffc..0x20004, true, false);
    add(0x91234..0x91238, false, true);
    assert!(!conflicts(&mut spans));
    possible_pages(0x90002..0x90003, |r| spans.push(Span { from: r.start, to: r.end, mapped: false, write: true }));
    assert!(conflicts(&mut spans));
    let mut repeated = Vec::new();
    possible_pages(0x18000..0x28001, |r| repeated.push(Span { from: r.start, to: r.end, mapped: true, write: true }));
    assert!(conflicts(&mut repeated));
}
