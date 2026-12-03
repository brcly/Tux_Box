use super::*;

fn extents(entries: &[(u64, u64)]) -> BTreeMap<u64, u64> {
    entries.iter().copied().collect()
}

#[test]
fn a_structure_over_older_ones_releases_only_those_it_covers() {
    let reserved = extents(&[(0x1000, 0x200), (0x1200, 0x100), (0x1400, 0x400), (0x2000, 0x100)]);
    // Ends inside the third structure, which starts before the new end.
    assert_eq!(overlapping(&reserved, 0x1100, 0x380), vec![0x1000, 0x1200, 0x1400]);
}

#[test]
fn adjacent_structures_stay_live() {
    let reserved = extents(&[(0x1000, 0x100), (0x1200, 0x100)]);
    assert!(overlapping(&reserved, 0x1100, 0x100).is_empty());
}

#[test]
fn a_rebuild_at_the_same_address_is_not_an_overlap() {
    let reserved = extents(&[(0x1000, 0x100)]);
    assert!(overlapping(&reserved, 0x1000, 0x400).is_empty());
}

#[test]
fn a_structure_inside_an_older_one_releases_it() {
    let reserved = extents(&[(0x1000, 0x1000)]);
    assert_eq!(overlapping(&reserved, 0x1800, 0x100), vec![0x1000]);
}

/// Two compacted copies, the second packed right after the first. The host's
/// size for a full build of the first is larger than the space between them.
#[test]
fn an_update_in_place_takes_no_more_than_the_structure_there() {
    let (first, second, full) = (0x1000, 0x9100, 0xd200);
    let mut reserved = extents(&[(first, 0x100), (second, 0x100)]);
    let extent = updated_extent(&reserved, first, full);
    assert!(overlapping(&reserved, first, extent).is_empty(), "the copy packed after it stays");
    // Nor does the updated structure reach the copy when that is updated.
    reserved.insert(first, extent);
    let extent = updated_extent(&reserved, second, full);
    assert!(overlapping(&reserved, second, extent).is_empty(), "the copy packed before it stays");
}

#[test]
fn an_update_in_place_of_a_full_build_keeps_its_extent() {
    let reserved = extents(&[(0x1000, 0x400), (0x1400, 0x100)]);
    assert_eq!(updated_extent(&reserved, 0x1000, 0x400), 0x400);
    // The host can ask for more than the title reserved, or for less.
    assert_eq!(updated_extent(&reserved, 0x1000, 0x500), 0x400);
    assert_eq!(updated_extent(&reserved, 0x1000, 0x300), 0x300);
}

#[test]
fn an_update_of_an_unknown_structure_is_bounded_by_a_full_build() {
    assert_eq!(updated_extent(&BTreeMap::new(), 0x1000, 0xd200), 0xd200);
}

#[test]
fn tlas_dependencies_replace_retire_and_roll_back() {
    let mut deps = BTreeMap::new();
    let mut previous = Vec::new();
    let mut retired = Vec::new();
    super::super::lifetime::replace_tlas_dep(&mut deps, &mut previous, &mut retired, 0x5000, Some(10u32));
    assert_eq!(deps.get(&0x5000), Some(&10));
    assert!(retired.is_empty());

    super::super::lifetime::replace_tlas_dep(&mut deps, &mut previous, &mut retired, 0x5000, Some(20u32));
    assert_eq!(deps.get(&0x5000), Some(&20));
    assert_eq!(retired, vec![10]);

    super::super::lifetime::replace_tlas_dep(&mut deps, &mut previous, &mut retired, 0x5000, None);
    assert_eq!(deps.get(&0x5000), None);
    assert_eq!(retired, vec![10, 20]);

    super::super::lifetime::rollback_tlas_deps(&mut deps, previous);
    assert_eq!(deps.get(&0x5000), None);

    let mut previous = Vec::new();
    let mut retired = Vec::new();
    deps.insert(0x6000, 1u32);
    super::super::lifetime::replace_tlas_dep(&mut deps, &mut previous, &mut retired, 0x6000, Some(2u32));
    assert_eq!(retired, vec![1]);
    super::super::lifetime::rollback_tlas_deps(&mut deps, previous);
    assert_eq!(deps.get(&0x6000), Some(&1));
}

#[test]
fn tlas_dependencies_copy_and_roll_back() {
    let mut deps = BTreeMap::new();
    deps.insert(0x5000, 42u32);
    deps.insert(0x6000, 99u32);
    let mut previous = Vec::new();
    let mut retired = Vec::new();

    super::super::lifetime::copy_tlas_dep(&mut deps, &mut previous, &mut retired, 0x5000, 0x6000);
    assert_eq!(deps.get(&0x6000), Some(&42));
    assert_eq!(retired, vec![99]);

    super::super::lifetime::rollback_tlas_deps(&mut deps, previous);
    assert_eq!(deps.get(&0x6000), Some(&99));
}

/// Title memory, with a structure pool over it.
struct Title(*mut core::ffi::c_void);

impl Title {
    fn new() -> Self {
        use windows::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc};
        let memory = unsafe { VirtualAlloc(None, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!memory.is_null());
        Self(memory)
    }

    fn address(&self) -> u64 {
        self.0.addr() as u64
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        use windows::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let _ = unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
    }
}

/// What is left of a structure is what a later copy of it reads.
#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_refused_build_leaves_no_structure_to_copy() {
    let title = Title::new();
    let (refused, neighbour) = (title.address(), title.address() + 0x400);
    let registry = Buffers::default();
    let pool = registry.structure_pool(refused).unwrap();
    for at in [refused, neighbour] {
        lock(&pool.targets).insert(at, None);
        lock(&pool.extents).insert(at, 0x400);
    }
    // No device: the entries stand for the storage.
    registry.publish_refused(refused, "test");
    assert_eq!(lock(&pool.targets).keys().copied().collect::<Vec<_>>(), [neighbour]);
    assert_eq!(lock(&pool.extents).keys().copied().collect::<Vec<_>>(), [neighbour]);
    assert_eq!(lock(&pool.mappings).addresses.get(&refused), Some(&0));
}

/// Sizes a title's scenes had: one instance to about 5,700 in a run whose
/// first frame in the world had 3,058.
#[test]
fn a_scene_has_room_to_grow_where_it_was_first_built() {
    assert!(reserved_instances(1) >= 2000);
    assert!(reserved_instances(3058) >= 5700);
    for count in [0, 1, 511, 512, 513, 3058, 5700, 1 << 23, (1 << 24) - 1, 1 << 24, u32::MAX] {
        assert!(reserved_instances(count) >= count, "{count}");
    }
    assert_eq!(reserved_instances(1 << 23), 1 << 24, "the host's largest scene");
}

#[test]
fn storage_holds_the_structure_and_its_reserve() {
    assert_eq!(storage_width(0x100, 0), Some(0x10000));
    assert_eq!(storage_width(0x100, 0x30000), Some(0x30000));
    assert_eq!(storage_width(0x30001, 0x100), Some(0x40000), "a reserve never shrinks it");
    assert_eq!(storage_width(u64::MAX, 0), None);
}
