use super::super::{Images, Texture, color_plane};
use super::{Ahead, key};
use std::collections::HashMap;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

/// Three 256x256 textures, four pages each, at adjacent 64 KiB-aligned
/// addresses. The page tables the tests give them name fewer pages.
fn textures(run: impl FnOnce(Vec<Arc<Texture>>)) {
    made(256, 65536, run);
}

/// Three `size`x`size` textures `apart` bytes or more apart.
fn made(size: u64, apart: u64, run: impl FnOnce(Vec<Arc<Texture>>)) {
    let Some(device) = crate::device::placement::tests::hardware_device() else {
        println!("no hardware adapter");
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: size,
        Height: size as u32,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x105),
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let plane = color_plane(&desc).unwrap();
    let stride = plane.size.max(apart).next_multiple_of(plane.alignment);
    let mem = unsafe { VirtualAlloc(None, stride as usize * 4, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let first = (mem as u64).next_multiple_of(65536.max(plane.alignment));
    let images = Arc::new(Images::default());
    let made: Vec<Arc<Texture>> =
        (0..3).map(|i| Texture::new(&device, &images, first + i * stride, &desc, None).unwrap()).collect();
    run(made);
    unsafe { VirtualFree(mem, 0, MEM_RELEASE) }.unwrap();
}

/// Host pages per texture, by address.
fn hosts(table: &HashMap<u64, Vec<Option<u64>>>) -> impl Fn(&Texture, &mut Vec<Option<u64>>) -> Option<()> + '_ {
    |texture, pages| {
        pages.extend_from_slice(table.get(&texture.address)?);
        Some(())
    }
}

/// No import noted since the count a plan passes.
fn no_imports(seen: u64) -> (Vec<core::ops::Range<u64>>, u64) {
    (Vec::new(), seen)
}

fn keys(list: &[Arc<Texture>]) -> Vec<usize> {
    list.iter().map(key).collect()
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn planning_reuses_page_storage_but_resolves_each_texture_again() {
    textures(|t| {
        let ahead = Ahead::default();
        let table = HashMap::from([(t[0].address, vec![Some(0x10000)])]);
        ahead.mark(&t[..1], |_| false, hosts(&table));
        let calls = std::cell::Cell::new(0);
        let plan = ahead.plan(&t[1..], &[], no_imports, |texture, pages| {
            assert!(pages.is_empty(), "no pages retained from the previous texture");
            calls.set(calls.get() + 1);
            if texture.address == t[1].address {
                pages.extend([Some(0x20000), None]);
            } else {
                assert!(pages.capacity() >= 2, "reuse the first texture's allocation");
                pages.push(Some(0x10000));
            }
            Some(())
        });
        assert_eq!(calls.get(), 2);
        assert_eq!(keys(&plan.publish), [key(&t[0])], "only the second read aliases the owner");
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn a_written_texture_over_its_own_pages_is_current_and_stays_ahead() {
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let table = HashMap::from([(t[0].address, vec![Some(0x10000), None])]);
        ahead.mark(&t[..1], |_| false, hosts(&table));
        let plan = ahead.plan(&t[..1], &[], no_imports, hosts(&table));
        assert!(plan.publish.is_empty());
        assert!(plan.current.contains(&key(&t[0])));
        assert!(!ahead.is_empty());
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn another_image_over_an_owned_page_publishes_its_owners_in_write_order() {
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let table = HashMap::from([
            (t[0].address, vec![Some(0x10000), Some(0x20000)]),
            (t[1].address, vec![Some(0x20000)]),
            (t[2].address, vec![Some(0x30000), Some(0x10000)]),
        ]);
        // t[0] is written first, then t[1] over one of its pages.
        ahead.mark(&t[..1], |_| false, hosts(&table));
        ahead.mark(&t[1..2], |_| false, hosts(&table));
        // t[2] reads a page t[0] still owns: only t[0] must land.
        let plan = ahead.plan(&t[2..], &[], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[..1]));
        assert!(plan.current.is_empty());
        // t[1] is still current over its page; t[0] is gone from the registry.
        let plan = ahead.plan(&t[1..2], &[], no_imports, hosts(&table));
        assert!(plan.publish.is_empty() && plan.current.contains(&key(&t[1])));
        let plan = ahead.plan(&t[..1], &[], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[1..2]), "t[0] reads t[1]'s page again");
        assert!(ahead.is_empty());
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_owner_overwritten_in_part_lands_before_the_newer_owner() {
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let table = HashMap::from([
            (t[0].address, vec![Some(0x10000), Some(0x20000)]),
            (t[1].address, vec![Some(0x20000)]),
            (t[2].address, vec![Some(0x20000), Some(0x10000)]),
        ]);
        ahead.mark(&t[..1], |_| false, hosts(&table));
        ahead.mark(&t[1..2], |_| false, hosts(&table));
        let plan = ahead.plan(&t[2..], &[], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[..2]));
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_owner_whose_pages_moved_is_not_current() {
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let mut table = HashMap::from([(t[0].address, vec![Some(0x10000)])]);
        ahead.mark(&t[..1], |_| false, hosts(&table));
        table.insert(t[0].address, vec![Some(0x40000)]);
        let plan = ahead.plan(&t[..1], &[], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[..1]));
        assert!(plan.current.is_empty());
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn forced_imported_and_orphaned_owners_are_published() {
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let table = HashMap::from([
            (t[0].address, vec![Some(0x10000)]),
            (t[1].address, vec![Some(0x20000)]),
            (t[2].address, vec![Some(0x30000)]),
        ]);
        ahead.mark(t, |_| false, hosts(&table));
        assert_eq!(keys(&ahead.overlapping(&[t[1].range()])), keys(&t[1..2]));
        let plan = ahead.plan(&[], &t[1..2], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[1..2]));
        let imported = t[2].range();
        let plan = ahead.plan(&[], &[], |seen| (vec![imported.clone()], seen + 1), hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[2..]));
        ahead.published(&t[..1]);
        assert!(ahead.is_empty());
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn an_owner_only_the_registry_holds_is_published() {
    textures(|mut made| {
        let ahead = Ahead::default();
        let table = HashMap::from([(made[0].address, vec![Some(0x10000)])]);
        ahead.mark(&made[..1], |_| false, hosts(&table));
        let first = key(&made[0]);
        // Held elsewhere: it stays ahead.
        assert!(ahead.plan(&[], &[], no_imports, hosts(&table)).publish.is_empty());
        made.remove(0);
        let plan = ahead.plan(&[], &[], no_imports, hosts(&table));
        assert_eq!(keys(&plan.publish), vec![first]);
        assert!(ahead.is_empty());
    });
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn imports_are_checked_when_an_owner_is_written_and_when_new_ones_appear() {
    // Every batch checked every owner against every live import, ~20 of the
    // ~45 sampled units of placement in ProjectScarlett's world (run 168). An
    // owner can only meet an import that was there when it was written, or
    // one noted later.
    textures(|made| {
        let t = &made[..];
        let ahead = Ahead::default();
        let table = HashMap::from([
            (t[0].address, vec![Some(0x10000)]),
            (t[1].address, vec![Some(0x20000)]),
            (t[2].address, vec![Some(0x30000)]),
        ]);
        let old = t[0].range();
        let checks = std::cell::Cell::new(0);
        let imported = |range: &core::ops::Range<u64>| {
            checks.set(checks.get() + 1);
            range.start < old.end && old.start < range.end
        };
        ahead.mark(t, imported, hosts(&table));
        assert_eq!(checks.get(), 3, "once per owner, when written");
        let asked = std::cell::Cell::new(Vec::new());
        let since = |seen: u64| {
            asked.set([asked.take(), vec![seen]].concat());
            (Vec::new(), seen + 2)
        };
        let plan = ahead.plan(&[], &[], since, hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[..1]), "the owner written over an import");
        assert!(ahead.plan(&[], &[], since, hosts(&table)).publish.is_empty());
        assert_eq!(asked.take(), vec![0, 2], "each plan asks only for imports after the last it saw");
        assert_eq!(checks.get(), 3, "plans check no owner against the old imports");
        let new = t[2].range();
        let plan = ahead.plan(&[], &[], |seen| (vec![new.clone()], seen + 1), hosts(&table));
        assert_eq!(keys(&plan.publish), keys(&t[2..]), "an owner under a new import");
    });
}

/// Two small images packed into one page own only their own bytes: writing
/// one leaves the other current, and reading one publishes only owners of
/// its bytes (run 480).
#[test]
#[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
fn images_packed_into_one_page_own_only_their_bytes() {
    made(32, 0, |made| {
        let t = &made[..];
        if t[0].address / 65536 != t[1].address / 65536 || t[0].range().end > t[1].address {
            println!("skipped: the images do not share a page apart");
            return;
        }
        let ahead = Ahead::default();
        let table = HashMap::from([(t[0].address, vec![Some(0x10000)]), (t[1].address, vec![Some(0x10000)])]);
        ahead.mark(&t[..1], |_| false, hosts(&table));
        ahead.mark(&t[1..2], |_| false, hosts(&table));
        let plan = ahead.plan(&t[..2], &[], no_imports, hosts(&table));
        assert!(plan.publish.is_empty(), "neither image's bytes were taken");
        assert!(plan.current.contains(&key(&t[0])) && plan.current.contains(&key(&t[1])));
    });
}
