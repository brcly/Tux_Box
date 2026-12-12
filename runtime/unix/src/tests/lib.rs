use super::*;

const PAGE: usize = 64 << 10;

fn reserve(bytes: usize) -> *mut u8 {
    // SAFETY: a fresh private mapping the kernel places.
    let at = unsafe { mmap(core::ptr::null_mut(), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
    assert_ne!(at, MAP_FAILED);
    at.cast()
}

fn call(entry: UnixCall, args: &mut impl Sized) -> u32 {
    // SAFETY: each test passes the block its entry expects.
    unsafe { entry((args as *mut _ as *mut c_void).cast()) }
}

#[test]
fn a_page_moves_with_its_bytes_and_the_old_address_stays_held() {
    let from = reserve(PAGE);
    let to = reserve(2 * PAGE);
    // SAFETY: both mappings are this test's.
    unsafe {
        from.write_bytes(0x5a, PAGE);
        to.write_bytes(0x11, 2 * PAGE);
    }
    let mut args = Move { from: from as u64, to: to.wrapping_add(PAGE) as u64, bytes: PAGE as u64 };
    assert_eq!(call(__wine_unix_call_funcs[CALL_MOVE as usize], &mut args), 0);
    // SAFETY: `to` still maps both pages: its own, then the moved one.
    let (first, second) = unsafe { (to.read(), to.add(PAGE).read()) };
    assert_eq!((first, second), (0x11, 0x5a));
    // No other mapping can take the old address, which a later move replaces.
    // SAFETY: asks for a mapping only where nothing is mapped.
    let taken = unsafe { mmap(from.cast(), PAGE, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) };
    assert_eq!(taken, MAP_FAILED, "the old address is held");
    let mut races = 0u64;
    assert_eq!(call(__wine_unix_call_funcs[CALL_RACES as usize], &mut races), 0);
    assert_eq!(races, 0);
}

#[test]
fn a_fill_replaces_a_page_with_zeroes() {
    let at = reserve(PAGE);
    // SAFETY: the mapping is this test's.
    unsafe { at.write_bytes(0x77, PAGE) };
    let mut args = Fill { at: at as u64, bytes: PAGE as u64 };
    assert_eq!(call(__wine_unix_call_funcs[CALL_FILL as usize], &mut args), 0);
    // SAFETY: the fill mapped the page again.
    assert!(unsafe { core::slice::from_raw_parts(at, PAGE) }.iter().all(|&b| b == 0));
}

#[test]
fn the_version_entry_reports_the_interface() {
    let mut version = 0u32;
    assert_eq!(call(__wine_unix_call_funcs[CALL_VERSION as usize], &mut version), 0);
    assert_eq!(version, VERSION);
}

#[test]
fn an_address_out_of_range_is_an_error_not_a_crash() {
    let mut args = Move { from: u64::MAX, to: 0, bytes: PAGE as u64 };
    assert_ne!(call(__wine_unix_call_funcs[CALL_MOVE as usize], &mut args), 0);
}

#[test]
fn an_inaccessible_page_opens_for_reading_and_writing() {
    unsafe extern "C" {
        fn mprotect(at: *mut c_void, bytes: usize, protection: c_int) -> c_int;
    }
    let at = reserve(PAGE);
    // SAFETY: the mapping is this test's.
    assert_eq!(unsafe { mprotect(at.cast(), PAGE, 0) }, 0);
    let mut args = Fill { at: at as u64, bytes: PAGE as u64 };
    assert_eq!(call(__wine_unix_call_funcs[CALL_OPEN as usize], &mut args), 0);
    // SAFETY: the page is readable and writable again.
    unsafe { at.write(9) };
    assert_eq!(unsafe { at.read() }, 9);
}
