use super::*;
use windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx;

fn status() -> MEMORYSTATUSEX {
    // Wine keeps an answer for a second; wait one out so this call asks again.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a local record with its length set.
    assert_ne!(unsafe { GlobalMemoryStatusEx(&mut status) }, 0);
    status
}

#[test]
#[cfg_attr(miri, ignore = "patches kernelbase's import table, which Miri cannot emulate")]
fn the_title_is_told_its_partition_and_tuxbox_the_pc() {
    let host_before = host_status().expect("the unwrapped call answers");
    let pc = status();
    assert_eq!(pc.ullTotalPhys, host_before.ullTotalPhys, "before the switch, the PC");
    // SAFETY: the test sets its own switch before installing; no other test reads it.
    unsafe { std::env::set_var("TUXBOX_CONSOLE_MEMORY_STATUS", "1") };
    install();
    let console = status();
    let limit = crate::title_memory::snapshot().limit;
    assert_eq!(console.ullTotalPhys, limit);
    assert_eq!(console.ullTotalPageFile, limit, "no page file");
    assert!(console.ullAvailPhys <= limit && console.ullAvailPageFile <= limit);
    let host = host_status().unwrap();
    assert_eq!(host.ullTotalPhys, host_before.ullTotalPhys, "TuxBox still sees the PC");
}
