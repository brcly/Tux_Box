use super::{Tally, append};
use tuxbox_dxbc::loop_report::{BYTES, ENTRY_WORDS, LOST, key};
use windows::Win32::Graphics::Direct3D12::*;

fn region(entries: &[(u32, &[(usize, u32)])], lost: u32) -> Vec<u32> {
    let mut words = vec![0u32; (BYTES / 4) as usize];
    for (index, (key, counts)) in entries.iter().enumerate() {
        let at = index * ENTRY_WORDS;
        words[at] = *key;
        for &(bucket, count) in *counts {
            words[at + 1 + bucket] = count;
        }
    }
    words[LOST as usize / 4] = lost;
    words
}

fn constants(num: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: num },
        },
        ..Default::default()
    }
}

#[test]
fn the_report_uav_is_appended_at_u1_space32766_only_when_wanted_and_with_room() {
    let mut parameters = vec![constants(62)];
    assert_eq!(append(&mut parameters, false), None);
    assert_eq!(append(&mut parameters, true), Some(1));
    let pushed = &parameters[1];
    assert_eq!(pushed.ParameterType, D3D12_ROOT_PARAMETER_TYPE_UAV);
    // SAFETY: the type tag selects the descriptor member.
    let descriptor = unsafe { pushed.Anonymous.Descriptor };
    assert_eq!((descriptor.ShaderRegister, descriptor.RegisterSpace), (1, 32766));
    // 64 DWORDs used: no room for another.
    assert_eq!(append(&mut parameters, true), None);
    assert_eq!(parameters.len(), 2);
}

#[test]
fn only_loops_that_ran_long_are_named_longest_first() {
    let mut tally = Tally::default();
    tally.add(&region(&[(key(0xb3078, 5), &[(0, 40), (9, 3)]), (key(0x37616, 2), &[(0, 10), (3, 10)])], 0));
    tally.add(&region(&[(key(0x57717, 1), &[(0, 2), (16, 1)]), (key(0xb3078, 5), &[(0, 2), (9, 1)])], 0));
    let lines = tally.lines().expect("two loops ran long");
    assert_eq!(lines, ["57717 site 1: 2 entries, 2^16:1", "b3078 site 5: 42 entries, 2^9:4"]);
}

#[test]
fn short_loops_alone_log_nothing_but_a_full_table_does() {
    let mut tally = Tally::default();
    tally.add(&region(&[(key(0x37616, 2), &[(0, 10), (7, 10)])], 0));
    assert_eq!(tally.lines(), None);
    tally.add(&region(&[], 3));
    assert_eq!(tally.lines().expect("a full table"), ["3 reports found the table full"]);
}
