//! XUser (class 01acd177): the one signed-in local user.
//!
//! These slot handlers follow the slot contract in the `services` module
//! docs, which "the slot contract (module docs)" below refers to.
use super::*;

/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_duplicate(_: &Object, user: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(user_handle()) };
    OK
}
pub(crate) extern "system" fn user_close(_: &Object, _user: *mut c_void) {}
pub(crate) extern "system" fn user_compare(_: &Object, a: *mut c_void, b: *mut c_void) -> i32 {
    (a as isize).cmp(&(b as isize)) as i32
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_max_users(_: &Object, out: *mut u32) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(1) };
    OK
}
/// XUserAddAsync: every add request signs in the same local user.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_add_async(_: &Object, options: u32, block: *mut c_void) -> i32 {
    crate::report(format_args!("XUserAddAsync options {options:#x}: signing in the local user"));
    // SAFETY: `block` is the title's XAsyncBlock, alive until it completes (the slot contract), as `complete`
    // requires.
    unsafe { complete(block, OK, 0, Payload::User) }
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_add_result(_: &Object, block: *mut c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    match take(block) {
        Ok(Payload::User) => {
            // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
            unsafe { out.write(user_handle()) };
            OK
        }
        Ok(_) => INVALID,
        Err(status) => status,
    }
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_local_id(_: &Object, user: *mut c_void, out: *mut u64) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(LOCAL_ID) };
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_find_by_local_id(_: &Object, id: u64, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if id != LOCAL_ID {
        return NOT_FOUND;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(user_handle()) };
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_id(_: &Object, user: *mut c_void, out: *mut u64) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(USER_ID) };
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_find_by_id(_: &Object, id: u64, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if id != USER_ID {
        return NOT_FOUND;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(user_handle()) };
    OK
}
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_is_guest(_: &Object, user: *mut c_void, out: *mut bool) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(false) };
    OK
}
/// XUserState::SignedIn is 0.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_state(_: &Object, user: *mut c_void, out: *mut u32) -> i32 {
    if out.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `out` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { out.write(0) };
    OK
}
/// XUserCheckPrivilege: every privilege is granted offline.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_check_privilege(
    _: &Object,
    user: *mut c_void,
    _options: u32,
    _privilege: u32,
    has: *mut bool,
    reason: *mut u32,
) -> i32 {
    if has.is_null() {
        return POINTER;
    }
    if !is_user(user) {
        return INVALID;
    }
    // SAFETY: `has` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { has.write(true) };
    if !reason.is_null() {
        // SAFETY: `reason` is non-null here and writable (the slot contract).
        unsafe { reason.write(0) }
    };
    OK
}
/// XUserRegisterForChangeEvent: the single user never changes.
///
/// # Safety
///
/// The slot contract (module docs).
pub(crate) unsafe extern "system" fn user_register_change(
    _: &Object,
    _queue: usize,
    _context: *mut c_void,
    _callback: *mut c_void,
    token: *mut u64,
) -> i32 {
    if token.is_null() {
        return POINTER;
    }
    // SAFETY: `token` was checked non-null and is the caller's writable output (the slot contract).
    unsafe { token.write(next_token()) };
    OK
}
pub(crate) extern "system" fn user_unregister_change(_: &Object, _token: u64, _wait: bool) -> bool {
    true
}
