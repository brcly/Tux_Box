use super::*;

#[test]
fn a_queue_copy_can_follow_a_future_signal_without_staging_on_the_cpu() {
    let behind_wait = || Err(windows::core::Error::from_hresult(E_NOTIMPL));
    assert!(check_staging(true, false, false, behind_wait).is_ok());
    assert_eq!(check_staging(false, true, false, behind_wait).unwrap_err().code(), E_NOTIMPL);
    assert_eq!(check_staging(true, true, false, behind_wait).unwrap_err().code(), E_NOTIMPL);
    // A label wait inside the batch gathers again after the wait
    // (`queue_use::Batch::execute`) instead of refusing the batch.
    assert!(check_staging(true, false, true, || Ok(())).is_ok());
}

#[test]
fn completed_work_allows_a_remap_without_waiting_for_a_new_tick() {
    assert!(reached(0, 0).is_ok());
    assert!(reached(4, 4).is_ok());
    assert!(reached(8, 4).is_ok());
}

#[test]
fn pending_work_and_device_removal_have_distinct_results() {
    assert_eq!(reached(3, 4).unwrap_err().code(), E_NOTIMPL);
    assert_eq!(reached(u64::MAX, 4).unwrap_err().code(), DXGI_ERROR_DEVICE_REMOVED);
}

#[test]
fn buffer_writes_at_other_virtual_addresses_must_finish_before_staging() {
    gpu_writes::reset();
    assert!(gpu_writes::completed());
    gpu_writes::submitted_for_test(&[0x2_0000..0x3_0000], false);
    assert!(!gpu_writes::completed());
    gpu_writes::finish();
    assert!(gpu_writes::completed());
}

fn placed_desc() -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT(0x100),
        ..Default::default()
    }
}

/// Guest memory for one placed texture, released when dropped.
struct Guest(*mut core::ffi::c_void);

impl Guest {
    fn new() -> Self {
        use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh private allocation.
        let base = unsafe { VirtualAlloc(None, 1 << 17, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        Self(base)
    }

    fn address(&self) -> u64 {
        (self.0 as u64).next_multiple_of(1 << 16)
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        use windows::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: `new` made this allocation, and no texture over it outlives the test.
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE).unwrap() };
    }
}

fn made(prepared: Prepared) -> Arc<Texture> {
    match prepared {
        Prepared::New(texture) => texture,
        Prepared::Found(_) => panic!("found a texture where none was placed"),
        Prepared::Shared(_) => panic!("shared a texture where none was placed"),
    }
}

#[test]
#[cfg_attr(miri, ignore = "creates a D3D12 device, which Miri cannot emulate")]
fn a_new_placed_texture_is_made_while_another_thread_holds_the_submissions_lock() {
    let Some(device) = super::super::tests::hardware_device() else { return };
    let placements = Placements::default();
    let guest = Guest::new();
    let desc = placed_desc();
    let address = guest.address();
    let guard = placements.lock_texture_remaps();
    let prepared = std::thread::scope(|scope| {
        let making =
            scope.spawn(|| placements.prepare_texture(&device, address, &desc, D3D12_RESOURCE_STATE_COMMON, None));
        let start = std::time::Instant::now();
        while !making.is_finished() && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(making.is_finished(), "making a texture waited for the submissions lock");
        making.join().unwrap()
    });
    drop(guard);
    let texture = made(prepared.unwrap());
    let placed = placements.place(&device, Arc::clone(&texture), false);
    assert!(Arc::ptr_eq(&placed, &texture));
    // Once placed, a second view of the same description finds it.
    match placements.prepare_texture(&device, address, &desc, D3D12_RESOURCE_STATE_COMMON, None).unwrap() {
        Prepared::Found(found) => assert!(Arc::ptr_eq(&found, &texture)),
        Prepared::New(_) | Prepared::Shared(_) => panic!("a placed texture was made again"),
    }
}

/// A batch holds the submissions lock through its whole placement and host
/// submit. The title's thread finishing a CPU write to a placed texture
/// (`Unmap`) waited for it up to 1.3 s a call in ProjectScarlett's world
/// (run 331). The write is noted instead, and the texture counts as just
/// placed, so the next batch that gathers it refreshes it.
#[test]
#[cfg_attr(miri, ignore = "creates a D3D12 device, which Miri cannot emulate")]
fn a_cpu_write_finished_while_a_batch_holds_the_submissions_lock_is_left_to_the_next_batch() {
    let Some(device) = super::super::tests::hardware_device() else { return };
    let placements = Placements::default();
    let guest = Guest::new();
    let desc = placed_desc();
    let state = D3D12_RESOURCE_STATE_COMMON;
    let texture = made(placements.prepare_texture(&device, guest.address(), &desc, state, None).unwrap());
    let texture = placements.place(&device, texture, false);
    // Never read, and not counted as placed: a gather leaves it out.
    texture.read.set_placed_for_test(0);
    assert!(!read_residency::Gather::default().keep(&texture));
    std::thread::scope(|scope| {
        // Taken inside the scope, so a failed check unlocks before the scope
        // joins the writer.
        let guard = placements.lock_texture_remaps();
        let writing = scope.spawn(|| placements.finish_cpu_write(&texture));
        let start = std::time::Instant::now();
        while !writing.is_finished() && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(writing.is_finished(), "finishing a CPU write waited for the submissions lock");
        drop(guard);
        writing.join().unwrap().unwrap();
    });
    assert!(texture.noted.load(Ordering::Acquire), "the write is noted for the next refresh");
    assert!(read_residency::Gather::default().keep(&texture), "the next gather keeps the texture");
}

#[test]
#[cfg_attr(miri, ignore = "creates a D3D12 device, which Miri cannot emulate")]
fn a_texture_placed_first_by_another_thread_wins_over_one_prepared_alongside_it() {
    let Some(device) = super::super::tests::hardware_device() else { return };
    let placements = Placements::default();
    let guest = Guest::new();
    let desc = placed_desc();
    let state = D3D12_RESOURCE_STATE_COMMON;
    let late = made(placements.prepare_texture(&device, guest.address(), &desc, state, None).unwrap());
    let early = made(placements.prepare_texture(&device, guest.address(), &desc, state, None).unwrap());
    assert!(!Arc::ptr_eq(&late, &early));
    let first = placements.place(&device, Arc::clone(&early), false);
    // The loser is dropped inside `place`, after the image map is unlocked:
    // dropping a texture takes that lock.
    let second = placements.place(&device, late, false);
    assert!(Arc::ptr_eq(&first, &early));
    assert!(Arc::ptr_eq(&second, &early));
}
