use super::merge_page_tokens;
use crate::{
    DStorageGetFactory, E_NOINTERFACE, IFactory, IFactory1, IFactory2, IFile, IQueue, IQueue1, IQueue2, IStatus,
    QueueDesc, QueueDesc1, QueueInfo1, Request, StorageStats,
};
use core::ffi::c_void;
use miniz_oxide::deflate::compress_to_vec_zlib;
use std::os::windows::ffi::OsStrExt;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows_core::{IUnknown, Interface};

#[test]
fn merge_prefers_live_fill_over_zero_snapshot() {
    let mut live = [0x81270];
    merge_page_tokens(&[0], &mut live);
    assert_eq!(live, [0x81270]);
}

#[test]
fn merge_replaces_stale_nonzero_token() {
    let mut live = [0x73c50];
    merge_page_tokens(&[0x72b00], &mut live);
    assert_eq!(live, [0x73c50]);
}

#[test]
fn merge_falls_back_to_snapshot_when_live_cleared() {
    let mut live = [0];
    merge_page_tokens(&[0x72b00], &mut live);
    assert_eq!(live, [0x72b00]);
}

#[test]
fn merge_handles_mixed_multi_page_array() {
    let mut live = [0x73c50, 0x73c60, 0, 0x72b20];
    merge_page_tokens(&[0x72b00, 0, 0x72b10, 0x72b20], &mut live);
    assert_eq!(live, [0x73c50, 0x73c60, 0x72b10, 0x72b20]);
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_destination_that_is_only_partly_committed_is_not_writable() {
    use super::unwritable;
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    const PAGE: usize = 0x1_0000;
    unsafe {
        let base = VirtualAlloc(None, 3 * PAGE, MEM_RESERVE, PAGE_READWRITE);
        assert!(!base.is_null());
        // Only the first 64 KiB is committed, as where a read once faulted.
        assert!(!VirtualAlloc(Some(base), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        let address = base as usize;
        assert_eq!(unwritable(address, PAGE), None);
        let (committed, gap) = unwritable(address, 3 * PAGE).expect("the reserved tail is not writable");
        assert!(!committed && gap.contains("from offset 0x10000"), "{gap}");
        // Committed pages the title has closed are told apart: a store may open them.
        let mut old = Default::default();
        assert!(!VirtualAlloc(Some(base), 3 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        VirtualProtect(base, PAGE, PAGE_READONLY, &mut old).unwrap();
        assert!(matches!(unwritable(address, 3 * PAGE), Some((true, _))));
        VirtualFree(base, 0, MEM_RELEASE).unwrap();
    }
}

/// A zlib stream of `bytes` zeros, in stored blocks.
fn stored_zeros(bytes: usize) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut left = bytes;
    loop {
        let block = left.min(0xffff);
        left -= block;
        out.push(u8::from(left == 0));
        out.extend_from_slice(&(block as u16).to_le_bytes());
        out.extend_from_slice(&(!(block as u16)).to_le_bytes());
        out.resize(out.len() + block, 0);
        if left == 0 {
            break;
        }
    }
    // Adler-32 of zeros: the low sum stays 1, the high sum counts the bytes.
    out.extend_from_slice(&((((bytes % 65521) as u32) << 16) | 1).to_be_bytes());
    out
}

#[test]
#[cfg_attr(miri, ignore = "calls VirtualAlloc, which Miri cannot emulate")]
fn a_read_into_a_partly_committed_destination_fails_instead_of_faulting() {
    use super::{Read, Source};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use windows::Win32::Foundation::ERROR_NOACCESS;
    use windows::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows::core::HRESULT;
    const PAGE: usize = 0x1_0000;
    let stream = stored_zeros(3 * PAGE);
    unsafe {
        let base = VirtualAlloc(None, 3 * PAGE, MEM_RESERVE, PAGE_READWRITE);
        assert!(!base.is_null());
        assert!(!VirtualAlloc(Some(base), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        let read = Read {
            source: Source::Memory(stream.as_ptr() as usize),
            pages: None,
            dest: base as usize,
            capacity: 3 * PAGE,
            size: stream.len(),
            intermediate: 0,
            options: 1,
            tag: 0,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        assert_eq!(read.execute(None), Err(HRESULT::from_win32(ERROR_NOACCESS.0)));
        // Once the title has committed the whole range, the same read lands.
        assert!(!VirtualAlloc(Some(base), 3 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        assert_eq!(read.execute(None), Ok(()));
        VirtualFree(base, 0, MEM_RELEASE).unwrap();
    }
}

#[test]
#[cfg_attr(miri, ignore = "windows-core 0.61 #[implement] breaks Miri aliasing rules in its QueryInterface")]
fn request_abi_and_interface_chains_are_consistent() {
    assert_eq!(size_of::<Request>(), 72);
    assert_eq!(core::mem::offset_of!(Request, name), 64);

    let mut raw: *mut c_void = core::ptr::null_mut();
    assert!(unsafe { DStorageGetFactory(&IFactory::IID, &mut raw) }.is_ok());
    let factory: IFactory = unsafe { IFactory::from_raw(raw) };
    let f1: IFactory1 = factory.cast().expect("IFactory -> IFactory1");
    let f2: IFactory2 = f1.cast().expect("IFactory1 -> IFactory2");
    let mut stats = StorageStats::default();
    unsafe { (f1.vtable().GetStats)(f1.as_raw(), &mut stats) };

    let desc = QueueDesc { source_type: 0, capacity: 0x80, priority: 0, name: c"chain-test".as_ptr() };
    for iid in [IQueue::IID, IQueue1::IID, IQueue2::IID, IUnknown::IID] {
        let mut qraw: *mut c_void = core::ptr::null_mut();
        assert!(unsafe { (factory.vtable().CreateQueue)(factory.as_raw(), &desc, &iid, &mut qraw) }.is_ok());
        assert!(!qraw.is_null());
        let u: IUnknown = unsafe { IUnknown::from_raw(qraw) };
        let q: IQueue = u.cast().expect("to IQueue");
        let q1: IQueue1 = q.cast().expect("IQueue -> IQueue1");
        let q2: IQueue2 = q1.cast().expect("IQueue1 -> IQueue2");
        let mut info = unsafe { core::mem::zeroed::<QueueInfo1>() };
        unsafe { (q2.vtable().Query1)(q2.as_raw(), &mut info) };
        assert_eq!(info.desc.options, 0);
        unsafe { (q.vtable().Close)(q.as_raw()) };
    }

    let mut bad: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        unsafe { (factory.vtable().CreateQueue)(factory.as_raw(), &desc, &IFactory::IID, &mut bad) },
        E_NOINTERFACE
    );
    assert!(bad.is_null());

    let desc1 = QueueDesc1 { desc, options: 1 };
    let mut q1_raw: *mut c_void = core::ptr::null_mut();
    assert!(unsafe { (f2.vtable().CreateQueue1)(f2.as_raw(), &desc1, &IQueue1::IID, &mut q1_raw) }.is_ok());
    let q1: IQueue1 = unsafe { IQueue1::from_raw(q1_raw) };
    let q2: IQueue2 = q1.cast().expect("CreateQueue1 IQueue1 -> IQueue2");
    let mut info1 = unsafe { core::mem::zeroed::<QueueInfo1>() };
    unsafe { (q2.vtable().Query1)(q2.as_raw(), &mut info1) };
    assert_eq!(info1.desc.options, 1);
    unsafe { (q2.vtable().base__.base__.Close)(q2.as_raw()) };
}

#[test]
#[cfg_attr(miri, ignore = "windows-core 0.61 #[implement] breaks Miri aliasing rules in its QueryInterface")]
fn overlapped_file_reads_and_zlib_continuation_complete_in_pool() {
    let mut raw: *mut c_void = core::ptr::null_mut();
    assert!(unsafe { DStorageGetFactory(&IFactory::IID, &mut raw) }.is_ok());
    let factory: IFactory = unsafe { IFactory::from_raw(raw) };
    let f2: IFactory2 = factory.cast().unwrap();

    let payload: Vec<u8> = (0..8192usize).map(|i| (i * 19 + 7) as u8).collect();
    let compressed = compress_to_vec_zlib(&payload, 6);
    let raw_block: Vec<u8> = (0..256usize).map(|i| (i ^ 0x3c) as u8).collect();
    let mut disk_bytes = vec![0u8; 0x400];
    disk_bytes[0x100..0x200].copy_from_slice(&raw_block);
    disk_bytes.extend_from_slice(&compressed);

    let temp_path = std::env::temp_dir().join(format!("tuxbox-xcrdapi-test-{}.bin", std::process::id()));
    std::fs::write(&temp_path, &disk_bytes).expect("write temp file");
    let wide: Vec<u16> = temp_path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();

    let mut fraw: *mut c_void = core::ptr::null_mut();
    assert!(unsafe { (factory.vtable().OpenFile)(factory.as_raw(), wide.as_ptr(), &IFile::IID, &mut fraw) }.is_ok());
    let file: IFile = unsafe { IFile::from_raw(fraw) };

    let desc1 = QueueDesc1 {
        desc: QueueDesc { source_type: 0, capacity: 0x80, priority: 0, name: core::ptr::null() },
        options: 1,
    };
    let mut qraw: *mut c_void = core::ptr::null_mut();
    assert!(unsafe { (f2.vtable().CreateQueue1)(f2.as_raw(), &desc1, &IQueue2::IID, &mut qraw) }.is_ok());
    let queue: IQueue2 = unsafe { IQueue2::from_raw(qraw) };

    let mut sraw: *mut c_void = core::ptr::null_mut();
    assert!(
        unsafe {
            (factory.vtable().CreateStatusArray)(factory.as_raw(), 3, core::ptr::null(), &IStatus::IID, &mut sraw)
        }
        .is_ok()
    );
    let status: IStatus = unsafe { IStatus::from_raw(sraw) };

    let mut slice0 = vec![0u8; 4096];
    let mut slice1 = vec![0u8; 4096];
    let mut raw_a = vec![0u8; 128];
    let mut raw_b = vec![0u8; 128];
    let req0 = Request {
        options: 1,
        destination: slice0.as_mut_ptr(),
        page_offset: 0,
        reserved: [0; 6],
        destination_size: 4096,
        source: file.as_raw(),
        offset: 0x400,
        size: compressed.len() as u32,
        intermediate_size: 0,
        tag: 1,
        name: c"slice0".as_ptr(),
    };
    let req1 = Request {
        options: 1,
        destination: slice1.as_mut_ptr(),
        page_offset: 0,
        reserved: [0; 6],
        destination_size: 4096,
        source: file.as_raw(),
        offset: 0x400 + 4096,
        size: compressed.len() as u32,
        intermediate_size: 0,
        tag: 2,
        name: c"slice1".as_ptr(),
    };
    let req_raw_a = Request {
        options: 0,
        destination: raw_a.as_mut_ptr(),
        page_offset: 0,
        reserved: [0; 6],
        destination_size: 128,
        source: file.as_raw(),
        offset: 0x100,
        size: 128,
        intermediate_size: 0,
        tag: 3,
        name: c"raw-a".as_ptr(),
    };
    let req_raw_b = Request {
        options: 0,
        destination: raw_b.as_mut_ptr(),
        page_offset: 0,
        reserved: [0; 6],
        destination_size: 128,
        source: file.as_raw(),
        offset: 0x180,
        size: 128,
        intermediate_size: 0,
        tag: 4,
        name: c"raw-b".as_ptr(),
    };
    let event = unsafe { CreateEventW(None, true, false, None) }.unwrap();
    let q_vt = queue.vtable();
    unsafe {
        (q_vt.base__.base__.EnqueueRequest)(queue.as_raw(), &req0);
        (q_vt.base__.base__.EnqueueStatus)(queue.as_raw(), status.as_raw(), 0);
        (q_vt.base__.base__.EnqueueRequest)(queue.as_raw(), &req1);
        (q_vt.base__.base__.EnqueueStatus)(queue.as_raw(), status.as_raw(), 1);
        // Parallel batch of two overlapped reads executed together by ReadPool.
        (q_vt.base__.base__.EnqueueRequest)(queue.as_raw(), &req_raw_a);
        (q_vt.base__.base__.EnqueueRequest)(queue.as_raw(), &req_raw_b);
        (q_vt.base__.base__.EnqueueStatus)(queue.as_raw(), status.as_raw(), 2);
        (q_vt.base__.EnqueueSetEvent)(queue.as_raw(), event.0);
        (q_vt.base__.base__.Submit)(queue.as_raw());
        assert_eq!(WaitForSingleObject(event, 10_000), WAIT_OBJECT_0);
        let _ = CloseHandle(event);
    }
    for i in 0..3 {
        assert!(unsafe { (status.vtable().IsComplete)(status.as_raw(), i) });
        assert!(unsafe { (status.vtable().GetHResult)(status.as_raw(), i) }.is_ok());
    }
    assert_eq!(&slice0[..], &payload[0..4096]);
    assert_eq!(&slice1[..], &payload[4096..8192]);
    assert_eq!(&raw_a[..], &raw_block[0..128]);
    assert_eq!(&raw_b[..], &raw_block[128..256]);

    unsafe {
        (q_vt.base__.base__.Close)(queue.as_raw());
        (file.vtable().Close)(file.as_raw());
    }
    let _ = std::fs::remove_file(&temp_path);
}
