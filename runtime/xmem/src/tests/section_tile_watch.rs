use super::*;

#[test]
#[cfg_attr(miri, ignore = "calls GlobalMemoryStatusEx and VirtualProtect, which Miri cannot emulate")]
fn a_section_page_under_a_gpu_tile_is_watched_for_cpu_stores() {
    // A GPU tile reads a section page through XMem's own view of the page's
    // chunk. Left out of the section watch, every texture over such pages
    // was untracked and gathered before every batch. The CPU views are
    // protected as for any section page; the tile's view stays writable for
    // the GPU, whose writes the provider records itself, so the watch says
    // held rather than clean.
    use crate::physical_pages::section_watch::is_protected;
    let _serial = crate::physical_pages::backing_mode(true);
    let _on = SectionWatchOn::new();
    let pages = Pages::new(1);
    let (host, hold) = gpu_tile(pages.address());
    let at_title = Watch::new(pages.address(), PAGE as u64);
    let at_tile = Watch::new(host, PAGE as u64);
    for watch in [&at_title, &at_tile] {
        assert_eq!(watch.rearm(), REASON_HELD_WATCHED, "watched, and the GPU can write it");
        assert_eq!(watch.cell(), HELD);
    }
    assert!(is_protected(pages.cpu as usize), "the CPU view is protected");
    scan_physical_writes();
    assert_eq!((at_title.cell(), at_tile.cell()), (HELD, HELD), "nothing wrote the page");
    let written = |watch: &Watch| watch.cell() & WRITTEN != 0;
    let rearm = || {
        for watch in [&at_title, &at_tile] {
            assert_eq!(watch.rearm(), REASON_HELD_WATCHED);
        }
    };
    // A store through the title's view.
    pages.write(5);
    scan_physical_writes();
    assert!(written(&at_title) && written(&at_tile), "a CPU store into the page");
    rearm();
    assert!(is_protected(pages.cpu as usize), "the rearm protects it again");
    // A kernel write through the tile's view, as the provider makes one.
    let data = [7u8; 64];
    let mut done = 0;
    prepare_kernel_write(host + 9, data.len() as u64);
    assert_ne!(
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                (host as *mut u8).add(9).cast(),
                data.as_ptr().cast(),
                64,
                &mut done,
            )
        },
        0
    );
    assert_eq!(unsafe { pages.cpu.add(9).read_volatile() }, 7, "the tile shows the page");
    finish_kernel_write(host + 9, data.len() as u64);
    scan_physical_writes();
    assert!(written(&at_title) && written(&at_tile), "a prepared kernel write at the tile");
    rearm();
    scan_physical_writes();
    assert_eq!((at_title.cell(), at_tile.cell()), (HELD, HELD));
    // A GPU write the provider notes at the tile's address.
    note_physical_write(host, PAGE as u64);
    assert!(written(&at_title) && written(&at_tile), "a noted write at the tile");
    rearm();
    // Without the tile, the page is a plain section page again.
    drop(at_tile);
    release_physical_backing(hold);
    assert_eq!(at_title.rearm(), 0, "watched, and only the CPU can write it");
    assert_eq!(at_title.cell(), 0);
    assert!(is_protected(pages.cpu as usize));
    drop(at_title);
    assert!(!is_protected(pages.cpu as usize));
    pages.free(true);
}
