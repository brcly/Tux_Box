use super::rejection_text;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT};

#[test]
fn a_rejection_names_its_queue_and_the_error() {
    assert_eq!(
        rejection_text(D3D12_COMMAND_LIST_TYPE_COMPUTE, E_INVALIDARG),
        "Project TuxBox: compute queue rejected a guest command-list batch (0x80070057); its later batches are dropped\n\0"
    );
    assert!(rejection_text(D3D12_COMMAND_LIST_TYPE_DIRECT, E_INVALIDARG).starts_with("Project TuxBox: direct queue "));
}

#[test]
fn writable_alias_transfers_run_between_guest_lists_in_order() {
    let guest = [1, 2, 3, 4, 5];
    let run = |copies: &[(usize, u8)]| {
        let mut runs = Vec::new();
        let result = super::interleaved(&guest, copies.iter().copied(), |range, _| runs.push(range.to_vec()));
        (result.map_err(|err| err.code().0), runs)
    };
    assert_eq!(
        run(&[(0, 6), (2, 7), (2, 8), (5, 9)]),
        (Ok(()), vec![vec![6], vec![1, 2], vec![7], vec![8], vec![3, 4, 5], vec![9]])
    );
    assert_eq!(run(&[]), (Ok(()), vec![guest.to_vec()]));
    for bad in [&[(1, 7), (0, 8)][..], &[(1, 7), (6, 8)]] {
        assert_eq!(run(bad), (Err(E_INVALIDARG.0), vec![]), "validate all boundaries before the first command");
    }
}

#[test]
fn closed_alias_prefixes_keep_their_guest_list_position() {
    let tails = ['a', 'e', 'f', 'h'];
    let prefixes = [(1, 'b'), (1, 'c'), (1, 'd'), (3, 'g')];
    let expanded = super::expand_prefixes(&tails, prefixes.into_iter()).unwrap();
    assert_eq!(expanded, ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']);
}
