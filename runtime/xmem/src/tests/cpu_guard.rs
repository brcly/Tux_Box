use super::super::reservations::Aperture;
use super::super::{PAGE, Pool};
use super::{Guards, guard, lift, touched};
use windows_sys::Win32::System::Memory::PAGE_READWRITE;

#[test]
fn every_cpu_view_of_a_stale_page_is_guarded_until_one_is_touched() {
    // A GPU-only address and two CPU views show the same physical page; a
    // second token is only held.
    let (gpu, cpu) = (16 * PAGE, 64 * PAGE);
    let mut pool = Pool::default();
    let aperture =
        |end, cpu_access| Aperture { end, is_cpu: false, clustered: false, read_only: false, cpu_access, gpu_id: 0 };
    pool.aperture_kinds.insert(gpu, aperture(gpu + 8 * PAGE, false));
    pool.aperture_kinds.insert(cpu, aperture(cpu + 8 * PAGE, true));
    pool.set_mapping(gpu, 1);
    pool.set_mapping(cpu + 2 * PAGE, 1);
    pool.set_mapping(200 * PAGE, 1);
    pool.set_mapping(gpu + PAGE, 2);
    pool.set_mapping(cpu + 5 * PAGE, 2);
    pool.view_holds.insert(cpu + 5 * PAGE, 1);
    let mut guards = Guards::default();
    let mut protected = Vec::new();
    guard(&pool, &mut guards, gpu + 64, gpu + 2 * PAGE, |view| {
        protected.push(view);
        Some(4)
    });
    protected.sort_unstable();
    assert_eq!(protected, [cpu + 2 * PAGE, 200 * PAGE], "the GPU-only and the held views stay open");
    assert_eq!(touched(&guards, gpu), None);
    assert_eq!(touched(&guards, 200 * PAGE + 12), Some(1));
    let mut restored = Vec::new();
    lift(&mut guards, 1, |view, old| restored.push((view, old)));
    restored.sort_unstable();
    assert_eq!(restored, [(cpu + 2 * PAGE, 4), (200 * PAGE, 4)]);
    assert_eq!(touched(&guards, cpu + 2 * PAGE), None);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_fault_on_a_view_another_thread_already_opened_runs_again() {
    use core::ptr;
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
    // A read-write page stands for a view whose guard another thread lifted
    // between this thread's fault and its handler.
    // SAFETY: a fresh private allocation, freed below.
    let view = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.addr();
    assert_ne!(view, 0);
    {
        let mut guards = super::GUARDS.lock().unwrap_or_else(|e| e.into_inner());
        let guards = guards.get_or_insert_with(Default::default);
        let pool = Pool::default();
        let mut pool = pool;
        pool.aperture_kinds.insert(
            view,
            Aperture {
                end: view + PAGE,
                is_cpu: true,
                clustered: false,
                read_only: false,
                cpu_access: true,
                gpu_id: 0,
            },
        );
        pool.set_mapping(view, 7);
        guard(&pool, guards, view, view + PAGE, |_| Some(PAGE_READWRITE));
        lift(guards, 7, |_, _| {});
    }
    let fault = |address: usize, kind: usize| {
        // SAFETY: plain records the handler only reads.
        let mut record: EXCEPTION_RECORD = unsafe { core::mem::zeroed() };
        record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        record.NumberParameters = 2;
        record.ExceptionInformation[0] = kind;
        record.ExceptionInformation[1] = address;
        // SAFETY: as above.
        let mut context: CONTEXT = unsafe { core::mem::zeroed() };
        let mut pointers = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: &mut context };
        // SAFETY: the pointers are valid for the call.
        unsafe { super::fault(&mut pointers) }
    };
    assert_eq!(fault(view + 0x770, 1), -1, "a write to the opened view runs again");
    assert_eq!(fault(view + 0x10, 0), -1, "so does a read");
    // SAFETY: the page is this test's own allocation.
    let never = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.addr();
    assert_eq!(fault(never, 1), 0, "a page the guard never protected is left to other handlers");
    // SAFETY: both pages are this test's own allocations.
    unsafe {
        VirtualFree(view as _, 0, MEM_RELEASE);
        VirtualFree(never as _, 0, MEM_RELEASE);
    }
}
