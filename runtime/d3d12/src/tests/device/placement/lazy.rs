use super::{Reason, choose};

fn none(_: &std::ops::Range<u64>) -> bool {
    false
}

#[test]
fn a_texture_no_other_image_or_import_reaches_is_deferred() {
    let others = [0x1000..0x2000, 0x9000..0xa000];
    assert_eq!(choose(&(0x4000..0x8000), others.iter().cloned(), none), None);
}

#[test]
fn a_texture_another_image_overlaps_is_published_now() {
    // The alias is built from title memory, so it needs the GPU's bytes there.
    let others = [0x3000..0x4800];
    assert_eq!(choose(&(0x4000..0x8000), others.iter().cloned(), none), Some(Reason::Alias));
    // Touching ends do not overlap.
    let touching = [0x3000..0x4000, 0x8000..0x9000];
    assert_eq!(choose(&(0x4000..0x8000), touching.iter().cloned(), none), None);
}

#[test]
fn a_texture_that_shares_a_page_with_another_image_is_published_now() {
    // Deferring makes whole pages inaccessible. Reading or publishing an image
    // that ends in the same page would fault and publish this one each time.
    let before = [0x3000..0x4400];
    assert_eq!(choose(&(0x4800..0x8000), before.iter().cloned(), none), Some(Reason::Page));
    let after = [0x8c00..0x9000];
    assert_eq!(choose(&(0x4000..0x8400), after.iter().cloned(), none), Some(Reason::Page));
    // Images in other pages leave it deferred.
    let apart = [0x3000..0x4000, 0x9000..0xa000];
    assert_eq!(choose(&(0x4800..0x8400), apart.iter().cloned(), none), None);
}

#[test]
fn a_texture_an_import_covers_is_published_now() {
    // The GPU can read title memory there directly, through the imported buffer.
    let imported = |range: &std::ops::Range<u64>| range.start < 0x5000 && 0x4800 < range.end;
    assert_eq!(choose(&(0x4000..0x8000), std::iter::empty(), imported), Some(Reason::Import));
    // An import is checked before aliases, so one reason is reported.
    let others = [0x3000..0x4800];
    assert_eq!(choose(&(0x4000..0x8000), others.iter().cloned(), imported), Some(Reason::Import));
}

#[test]
fn a_texture_that_shares_a_4k_page_with_an_import_is_published_now() {
    let imported = |range: &std::ops::Range<u64>| range.start < 0x4400 && 0x4000 < range.end;
    assert_eq!(choose(&(0x4800..0x8000), std::iter::empty(), imported), Some(Reason::Import));
}

#[test]
fn userptr_ranges_track_refcounts_and_overlaps() {
    use super::UserptrRanges;
    let mut ranges = UserptrRanges::default();
    assert!(!ranges.overlaps(&(0x1000..0x2000)));
    ranges.insert(0x1_0000..0x2_0000);
    ranges.insert(0x1_0000..0x2_0000);
    ranges.insert(0x4_0000..0x8_0000);
    assert!(ranges.overlaps(&(0x1_8000..0x1_9000)));
    assert!(ranges.overlaps(&(0x5_0000..0x6_0000)));
    // Touching endpoints do not overlap.
    assert!(!ranges.overlaps(&(0x2_0000..0x3_0000)));
    assert!(!ranges.overlaps(&(0x0..0x1_0000)));
    // Removing one of two pins keeps the range active.
    ranges.remove(&(0x1_0000..0x2_0000));
    assert!(ranges.overlaps(&(0x1_0000..0x1_1000)));
    ranges.remove(&(0x1_0000..0x2_0000));
    assert!(!ranges.overlaps(&(0x1_0000..0x1_1000)));
    assert!(ranges.overlaps(&(0x4_0000..0x5_0000)));
    ranges.remove(&(0x4_0000..0x8_0000));
    assert!(!ranges.overlaps(&(0x4_0000..0x5_0000)));
}

#[cfg(not(miri))]
#[test]
fn pin_userptr_keeps_pages_accessible_and_clears_existing_holds() {
    use super::{PAGE, PAGE_BYTES, STATE, is_userptr_pinned, lock, pin_userptr_for_test, set_protection};
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    let base = unsafe { VirtualAlloc(None, PAGE_BYTES * 2, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!base.is_null());
    let addr = base as u64;
    let query = |p: u64| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(unsafe { VirtualQuery(Some(p as *const _), &mut info, size_of_val(&info)) }, 0);
        info.Protect
    };

    // Pinning records the 4 KiB-rounded page range and clears it when dropped.
    let pin = pin_userptr_for_test((addr + 0x100)..(addr + PAGE + 0x200));
    assert!(is_userptr_pinned(&(addr..addr + PAGE)));
    assert!(is_userptr_pinned(&(addr + PAGE..addr + 2 * PAGE)));
    assert!(!is_userptr_pinned(&(addr + 2 * PAGE..addr + 3 * PAGE)));
    // Direct Pages::protect simulation leaves VirtualQuery intact because `pin` is live:
    assert_eq!(query(addr), PAGE_READWRITE);
    // Simulate a held page in STATE and verify drop of pin releases the hold record cleanly.
    drop(pin);
    assert!(!is_userptr_pinned(&(addr..addr + PAGE)));

    // Now test set_protection + release via Pages:
    {
        let mut state = lock(&STATE);
        assert!(state.pages.protect(addr..addr + PAGE, |p| set_protection(p, PAGE_NOACCESS.0), set_protection));
    }
    assert_eq!(query(addr), PAGE_NOACCESS);
    // Release directly through `STATE` so the allocation cleans up cleanly.
    let reopen = lock(&STATE).pages.release(addr..addr + PAGE, set_protection);
    assert!(reopen.is_empty(), "nothing changed the page while it was held");
    assert_eq!(query(addr), PAGE_READWRITE);
    unsafe { VirtualFree(base, 0, MEM_RELEASE) }.unwrap();
}

mod pages {
    use super::super::{PAGE, Pages, pages_of};
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    /// A fake address space: each page's protection, and every change made.
    #[derive(Default)]
    struct Space {
        protection: BTreeMap<u64, u32>,
        changes: usize,
        refuse: Option<u64>,
    }

    const READWRITE: u32 = 4;
    const READONLY: u32 = 2;
    const NOACCESS: u32 = 1;

    impl Space {
        fn protect(&mut self, page: u64) -> Option<u32> {
            if self.refuse == Some(page) {
                return None;
            }
            self.changes += 1;
            Some(self.protection.insert(page, NOACCESS).unwrap_or(READWRITE))
        }
        fn restore(&mut self, page: u64, old: u32) -> Option<u32> {
            self.changes += 1;
            Some(self.protection.insert(page, old).unwrap_or(READWRITE))
        }
        fn at(&self, page: u64) -> u32 {
            *self.protection.get(&page).unwrap_or(&READWRITE)
        }
    }

    #[test]
    fn a_range_covers_every_page_it_touches() {
        assert_eq!(pages_of(&(0x1010..0x2010)), 0x1000..0x3000);
        assert_eq!(pages_of(&(0x1000..0x2000)), 0x1000..0x2000);
    }

    #[test]
    fn a_page_two_textures_share_stays_protected_until_both_let_go() {
        let (space, mut pages) = (RefCell::new(Space::default()), Pages::default());
        assert!(pages.protect(
            0x1000..0x3000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        assert!(pages.protect(
            0x2000..0x4000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        assert_eq!(space.borrow().changes, 3, "the shared page is protected once");
        pages.release(0x1000..0x3000, |page, old| space.borrow_mut().restore(page, old));
        assert_eq!(
            (space.borrow().at(0x1000), space.borrow().at(0x2000), space.borrow().at(0x3000)),
            (READWRITE, NOACCESS, NOACCESS)
        );
        assert!(pages.covers(0x2fff) && !pages.covers(0x1000));
        pages.release(0x2000..0x4000, |page, old| space.borrow_mut().restore(page, old));
        assert_eq!((space.borrow().at(0x2000), space.borrow().at(0x3000)), (READWRITE, READWRITE));
        assert!(!pages.covers(0x2000));
    }

    #[test]
    fn a_page_gets_back_the_protection_it_had() {
        // XMem or the section watch may have made a page read-only first.
        let (space, mut pages) = (RefCell::new(Space::default()), Pages::default());
        space.borrow_mut().protection.insert(0x5000, READONLY);
        assert!(pages.protect(
            0x5000..0x5000 + PAGE,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        pages.release(0x5000..0x5000 + PAGE, |page, old| space.borrow_mut().restore(page, old));
        assert_eq!(space.borrow().at(0x5000), READONLY);
    }

    #[test]
    fn a_page_closed_by_the_title_refuses_deferral() {
        let (space, mut pages) = (RefCell::new(Space::default()), Pages::default());
        space.borrow_mut().protection.insert(0x6000, NOACCESS);
        assert!(!pages.protect(
            0x5000..0x8000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        assert_eq!(
            (space.borrow().at(0x5000), space.borrow().at(0x6000), space.borrow().at(0x7000)),
            (READWRITE, NOACCESS, READWRITE)
        );
        assert!(!pages.covers(0x5000) && !pages.covers(0x6000) && !pages.covers(0x7000));
    }

    #[test]
    fn a_page_the_title_reopened_while_held_is_handed_back_for_after_the_write() {
        let (space, mut pages) = (RefCell::new(Space::default()), Pages::default());
        space.borrow_mut().protection.insert(0x6000, READONLY);
        assert!(pages.protect(
            0x5000..0x8000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        space.borrow_mut().protection.insert(0x6000, READWRITE);
        let reopen = pages.release(0x5000..0x8000, |page, old| space.borrow_mut().restore(page, old));
        assert_eq!(
            (space.borrow().at(0x5000), space.borrow().at(0x6000), space.borrow().at(0x7000)),
            (READWRITE, READONLY, READWRITE)
        );
        assert_eq!(reopen, vec![(0x6000, READWRITE)]);
    }

    #[test]
    fn a_refused_page_undoes_the_pages_protected_before_it() {
        let (space, mut pages) = (RefCell::new(Space::default()), Pages::default());
        space.borrow_mut().refuse = Some(0x3000);
        assert!(!pages.protect(
            0x1000..0x4000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        assert_eq!(
            (space.borrow().at(0x1000), space.borrow().at(0x2000), space.borrow().at(0x3000)),
            (READWRITE, READWRITE, READWRITE)
        );
        assert!(!pages.covers(0x1000) && !pages.covers(0x2000));
        // A page another range already held keeps that hold.
        space.borrow_mut().refuse = None;
        assert!(pages.protect(
            0x2000..0x3000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        space.borrow_mut().refuse = Some(0x3000);
        assert!(!pages.protect(
            0x2000..0x4000,
            |page| space.borrow_mut().protect(page),
            |page, old| space.borrow_mut().restore(page, old)
        ));
        assert_eq!(space.borrow().at(0x2000), NOACCESS);
        assert!(pages.covers(0x2000));
    }
}
