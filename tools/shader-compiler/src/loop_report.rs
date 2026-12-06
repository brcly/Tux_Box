//! Loop round reports (`tuxbox_dxbc::loop_report`).
//!
//! A compute translation against a root with the report UAV at `u1,
//! space32766` notes how far each guarded loop runs: when a loop's round
//! count reaches a power of two, `tb_loop_note` adds one to that power's
//! counter in the table entry of the loop's key. A structured loop reports its
//! `tb_gN` count, a skip-flag loop a count of its own reset on entry, and the
//! block dispatcher the passes in a row that restart at the same block.
use std::cell::Cell;
use std::fmt::Write as _;
use tuxbox_dxbc::loop_report::{BUCKETS, ENTRIES, ENTRY_WORDS, LOST, REGISTER, SPACE};

thread_local! {
    static PROGRAM: Cell<u32> = const { Cell::new(0) };
}

/// Run `run` with `program` (`tuxbox_dxbc::loop_report::program_id`) naming
/// the loops its translations report.
pub fn with_program<T>(program: u32, run: impl FnOnce() -> T) -> T {
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROGRAM.set(self.0);
        }
    }
    let _restore = Restore(PROGRAM.replace(program));
    run()
}

/// The key of this thread's program with site 0; a site's key adds the site.
pub(crate) fn base() -> u32 {
    tuxbox_dxbc::loop_report::key(PROGRAM.get(), 0)
}

/// The report UAV and `tb_loop_note(key, rounds)`.
pub(crate) fn header() -> String {
    let entry_bytes = ENTRY_WORDS * 4;
    let top = BUCKETS - 1;
    let shift = 32 - ENTRIES.trailing_zeros();
    let mask = ENTRIES - 1;
    let mut h = String::new();
    let _ = writeln!(
        h,
        "RWByteAddressBuffer tb_loop_report : register(u{REGISTER}, space{SPACE});\n\
         void tb_loop_note(uint key, uint rounds) {{\n\
         \x20   if (rounds == 0u || (rounds & (rounds - 1u)) != 0u) return;\n\
         \x20   key = max(key, 1u);\n\
         \x20   uint at = 4u + min(firstbithigh(rounds), {top}u) * 4u;\n\
         \x20   uint slot = (key * 2654435761u) >> {shift}u;\n\
         \x20   [loop] for (uint probe = 0u; probe < 16u; ++probe) {{\n\
         \x20       uint entry = ((slot + probe) & {mask}u) * {entry_bytes}u;\n\
         \x20       uint seen;\n\
         \x20       tb_loop_report.InterlockedCompareExchange(entry, 0u, key, seen);\n\
         \x20       if (seen == 0u || seen == key) {{ tb_loop_report.InterlockedAdd(entry + at, 1u); return; }}\n\
         \x20   }}\n\
         \x20   tb_loop_report.InterlockedAdd({LOST}u, 1u);\n\
         }}\n\
         void tb_loop_tick(uint key, inout uint rounds) {{ rounds += 1u; tb_loop_note(key, rounds); }}"
    );
    h
}

/// The key of `site` in this thread's program.
pub(crate) fn key(base: u32, site: usize) -> u32 {
    base | u32::try_from(site & 0xfff).expect("twelve bits")
}
