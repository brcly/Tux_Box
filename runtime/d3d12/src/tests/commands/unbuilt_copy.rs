use super::{Sizes, Unbuilt, runs, unbuilt};

const STORED: (bool, bool) = (true, true);
const UNBUILT: (bool, bool) = (false, true);
/// A resource of the title's, or an address the provider does not know.
const NATIVE: (bool, bool) = (false, false);
const RELOCATED: (bool, bool) = (true, false);

#[test]
fn a_source_in_title_memory_without_storage_is_not_given_to_the_host() {
    // Whatever the destination is: a title address, storage of ours, or a resource.
    for destination in [UNBUILT, STORED, RELOCATED, NATIVE] {
        assert_eq!(unbuilt(UNBUILT, destination), Some(Unbuilt::Source));
    }
}

#[test]
fn the_host_does_not_write_a_structure_to_a_title_address() {
    assert_eq!(unbuilt(NATIVE, UNBUILT), Some(Unbuilt::Destination));
}

#[test]
fn copies_between_structures_the_host_has_run() {
    for source in [STORED, RELOCATED] {
        for destination in [UNBUILT, STORED, RELOCATED, NATIVE] {
            assert_eq!(unbuilt(source, destination), None);
        }
    }
    for destination in [STORED, RELOCATED, NATIVE] {
        assert_eq!(unbuilt(NATIVE, destination), None);
    }
}

#[test]
fn a_size_query_asks_the_host_only_about_structures_it_has() {
    assert_eq!(runs(&[Some(1), Some(2)]), [(0, Sizes::Host(vec![1, 2]))]);
    assert_eq!(
        runs(&[None, Some(1), Some(2), None, None, Some(3)]),
        [(0, Sizes::Zero(1)), (1, Sizes::Host(vec![1, 2])), (3, Sizes::Zero(2)), (5, Sizes::Host(vec![3]))]
    );
    assert!(runs(&[]).is_empty());
}
