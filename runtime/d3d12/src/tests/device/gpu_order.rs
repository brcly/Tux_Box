use super::graph::{BINDS, Graph};

const NONE: fn(usize) -> u64 = |_| 0;

#[test]
fn a_gate_holds_the_work_behind_it() {
    let mut graph = Graph::default();
    graph.wait(1, 10, 1, 3);
    graph.settle(NONE);
    assert_eq!(graph.gate(1).map(|gate| gate.before), Some(3));
}

#[test]
fn a_gate_opens_once_its_fence_has_the_value() {
    let mut graph = Graph::default();
    graph.wait(1, 10, 2, 3);
    graph.settle(|_| 1);
    assert!(graph.gate(1).is_some());
    graph.settle(|_| 2);
    assert!(graph.gate(1).is_none());
}

#[test]
fn a_queued_signal_opens_a_gate() {
    let mut graph = Graph::default();
    graph.wait(1, 10, 1, 3);
    graph.signal(2, 10, 1);
    graph.settle(NONE);
    assert!(graph.gate(1).is_none());
}

#[test]
fn a_signal_for_a_lower_value_does_not() {
    let mut graph = Graph::default();
    graph.signal(2, 10, 1);
    graph.wait(1, 10, 2, 3);
    graph.settle(NONE);
    assert!(graph.gate(1).is_some());
}

#[test]
fn a_signal_behind_a_closed_gate_opens_nothing_until_that_gate_opens() {
    let mut graph = Graph::default();
    graph.wait(2, 20, 1, 5);
    graph.signal(2, 10, 1);
    graph.wait(1, 10, 1, 3);
    graph.settle(NONE);
    assert!(graph.gate(1).is_some());
    assert!(graph.gate(2).is_some());
    graph.signal(3, 20, 1);
    graph.settle(NONE);
    assert!(graph.gate(2).is_none());
    assert!(graph.gate(1).is_none());
}

#[test]
fn a_signal_queued_before_its_queues_gate_is_not_behind_it() {
    let mut graph = Graph::default();
    graph.signal(2, 10, 1);
    graph.wait(2, 20, 1, 5);
    graph.wait(1, 10, 1, 3);
    graph.settle(NONE);
    assert!(graph.gate(1).is_none());
    assert!(graph.gate(2).is_some());
}

#[test]
fn bindings_signal_without_a_gate() {
    let mut graph = Graph::default();
    graph.wait(BINDS, 20, 1, 0);
    graph.signal(BINDS, 10, 4);
    graph.wait(1, 10, 4, 3);
    graph.settle(NONE);
    assert!(graph.gate(1).is_none());
}

#[test]
fn a_queue_passes_its_gates_in_order() {
    let mut graph = Graph::default();
    graph.wait(1, 10, 1, 3);
    graph.wait(1, 20, 1, 4);
    graph.settle(|fence| u64::from(fence == 20));
    assert_eq!(graph.gate(1).map(|gate| gate.before), Some(3));
    graph.settle(|_| 1);
    assert!(graph.gate(1).is_none());
}

#[test]
fn passed_signals_are_forgotten() {
    let mut graph = Graph::default();
    graph.signal(2, 10, 1);
    assert!(graph.names(10));
    graph.settle(|_| 1);
    assert!(!graph.names(10));
}

mod gpu {
    use super::super::{bind, bind_after, execute, finish, queue_signal, queue_wait, report};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    struct Shared<T>(T);
    // SAFETY: D3D12 devices, queues, heaps and resources are free-threaded.
    unsafe impl<T> Send for Shared<T> {}
    // SAFETY: as for Send.
    unsafe impl<T> Sync for Shared<T> {}

    const TILE: u64 = 65536;

    fn hardware_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
        let mut index = 0;
        while let Ok(adapter) = unsafe { factory.EnumAdapters1(index) } {
            index += 1;
            if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & 2 != 0) {
                continue;
            }
            let mut device = None;
            if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_ok() {
                return device;
            }
        }
        None
    }

    fn reserved(device: &ID3D12Device, tiles: u32) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(tiles) * TILE,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource) }.unwrap();
        resource.unwrap()
    }

    fn committed(device: &ID3D12Device, bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .unwrap();
        resource.unwrap()
    }

    fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        unsafe { device.CreateCommandQueue(&desc) }.unwrap()
    }

    fn map(queue: &ID3D12CommandQueue, resource: &ID3D12Resource, tile: u32, heap: Option<(&ID3D12Heap, u32)>) {
        let one = 1_u32;
        let (flag, start) = heap.map_or((D3D12_TILE_RANGE_FLAG_NULL, 0), |(_, at)| (D3D12_TILE_RANGE_FLAG_NONE, at));
        unsafe {
            queue.UpdateTileMappings(
                resource,
                1,
                Some(&D3D12_TILED_RESOURCE_COORDINATE { X: tile, ..Default::default() }),
                Some(&D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() }),
                heap.map(|(heap, _)| heap),
                1,
                Some(&flag),
                Some(&start),
                Some(&one),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }

    fn copies(
        device: &ID3D12Device,
        from: &[ID3D12Resource],
        to: &ID3D12Resource,
        bytes: u64,
    ) -> (ID3D12CommandAllocator, ID3D12CommandList) {
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }.unwrap();
        for source in from {
            unsafe { list.CopyBufferRegion(to, 0, source, 0, bytes) };
        }
        unsafe { list.Close() }.unwrap();
        (allocator, list.into())
    }

    fn compile(hlsl: &str) -> Vec<u8> {
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::{HRESULT, PCSTR, s, w};
        type Compile = unsafe extern "system" fn(
            *const core::ffi::c_void,
            usize,
            PCSTR,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            PCSTR,
            PCSTR,
            u32,
            u32,
            *mut Option<ID3DBlob>,
            *mut Option<ID3DBlob>,
        ) -> HRESULT;
        let module = unsafe { LoadLibraryW(w!("d3dcompiler_47.dll")) }.unwrap();
        let compile: Compile = unsafe { core::mem::transmute(GetProcAddress(module, s!("D3DCompile")).unwrap()) };
        let (mut code, mut errors) = (None, None);
        let hr = unsafe {
            compile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                PCSTR::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut code,
                &mut errors,
            )
        };
        assert!(hr.is_ok(), "D3DCompile: {hr:?}");
        let code = code.unwrap();
        unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }.to_vec()
    }

    /// A list whose compute shader reads every word of each of `from`.
    fn reads(
        device: &ID3D12Device,
        from: &[ID3D12Resource],
        to: &ID3D12Resource,
        bytes: u64,
    ) -> (ID3D12CommandAllocator, ID3D12CommandList, ID3D12PipelineState) {
        use std::mem::ManuallyDrop;
        let parameters =
            [D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV].map(|kind| D3D12_ROOT_PARAMETER {
                ParameterType: kind,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        let desc =
            D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: parameters.as_ptr(), ..Default::default() };
        let mut blob = None;
        unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = unsafe {
            device.CreateRootSignature(
                0,
                std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()),
            )
        }
        .unwrap();
        let code = compile(
            "ByteAddressBuffer source : register(t0);\n\
             RWByteAddressBuffer target : register(u0);\n\
             [numthreads(64, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { target.Store(id.x * 4, source.Load(id.x * 4)); }\n",
        );
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipeline) }.unwrap();
        unsafe {
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(1, to.GetGPUVirtualAddress());
            for source in from {
                list.SetComputeRootShaderResourceView(0, source.GetGPUVirtualAddress());
                list.Dispatch(u32::try_from(bytes / 256).unwrap(), 1, 1);
            }
            list.Close().unwrap();
        }
        (allocator, list.into(), pipeline)
    }

    /// Bindings from several threads while another queue keeps reading the
    /// same buffers in a compute shader. Unordered, on several queues as
    /// before the order, NVIDIA 620.85 lost the device within seconds (Xid
    /// 13); ordered, it never did. Other tests in the process share its
    /// device and queue work outside the order, which these bindings fault:
    /// run it alone.
    #[test]
    #[ignore = "faults other tests' unordered GPU work; run alone with --ignored"]
    fn bindings_beside_work_on_other_queues_leave_it_running() {
        let Some(device) = hardware_device() else { return };
        let (count, tiles) = (16_usize, 6_u32);
        let buffers: Vec<_> = (0..count).map(|_| reserved(&device, tiles)).collect();
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 4096 * TILE,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let setup = bind(&device, |queue| {
            for (i, buffer) in buffers.iter().enumerate() {
                for tile in 0..tiles {
                    map(queue, buffer, tile, Some((&heap, i as u32 * tiles + tile)));
                }
            }
            Ok(())
        })
        .unwrap();
        finish(&setup.0, setup.1).unwrap();
        let target = committed(&device, u64::from(tiles) * TILE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let (_allocator, list, _pipeline) = reads(&device, &buffers, &target, u64::from(tiles) * TILE);
        let reader = queue(&device);
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let stop = AtomicBool::new(false);
        let binds = AtomicU64::new(0);
        let shared = Shared((&device, &buffers, &heap));
        let shared = &shared;
        let mut value = 0;
        std::thread::scope(|s| {
            for thread in 0..4_u64 {
                let (stop, binds) = (&stop, &binds);
                s.spawn(move || {
                    let (device, buffers, heap) = shared.0;
                    let mut rng = 0x9e37_79b9_7f4a_7c15_u64 ^ (thread + 1);
                    while !stop.load(Ordering::Relaxed) {
                        let run = |queue: &ID3D12CommandQueue| {
                            for _ in 0..16 {
                                rng ^= rng << 13;
                                rng ^= rng >> 7;
                                rng ^= rng << 17;
                                let buffer = &buffers[(rng % buffers.len() as u64) as usize];
                                let tile = ((rng >> 8) % u64::from(tiles)) as u32;
                                let at = ((rng >> 16) & 1 == 0).then_some(((rng >> 20) % 4000) as u32);
                                map(queue, buffer, tile, at.map(|at| (heap, at)));
                            }
                            Ok(())
                        };
                        let bound = bind(device, run).unwrap();
                        binds.fetch_add(16, Ordering::Relaxed);
                        finish(&bound.0, bound.1.saturating_sub(8)).unwrap();
                    }
                });
            }
            let started = std::time::Instant::now();
            while binds.load(Ordering::Relaxed) < 160_000 && started.elapsed() < std::time::Duration::from_secs(30) {
                execute(&reader, || unsafe { reader.ExecuteCommandLists(&[Some(list.clone())]) }).unwrap();
                value += 1;
                queue_signal(&reader, &fence, value).unwrap();
                finish(&fence, value.saturating_sub(8)).unwrap();
                if unsafe { device.GetDeviceRemovedReason() }.is_err() {
                    break;
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
        finish(&fence, value).unwrap();
        // The heap and buffers outlive every binding that names them.
        let last = bind(&device, |_| Ok(())).unwrap();
        finish(&last.0, last.1).unwrap();
        let removed = unsafe { device.GetDeviceRemovedReason() };
        assert!(
            removed.is_ok(),
            "{} bindings beside the copies lost the device: {removed:?}",
            binds.load(Ordering::Relaxed)
        );
    }

    /// A queue waits for a signal another queue only queues after a
    /// binding. Waiting for all of the first queue's work would hold the
    /// binding, and with it the signal, forever.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn a_binding_leaves_work_behind_an_unqueued_signal_alone() {
        let Some(device) = hardware_device() else { return };
        let (held, signaller) = (queue(&device), queue(&device));
        let title: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let buffer = reserved(&device, 1);
        let none = D3D12_RESOURCE_FLAG_NONE;
        let source = committed(&device, TILE, none);
        let (_allocator, list) = copies(&device, std::slice::from_ref(&source), &committed(&device, TILE, none), TILE);
        execute(&held, || unsafe { held.ExecuteCommandLists(&[Some(list.clone())]) }).unwrap();
        queue_wait(&held, &title, 1).unwrap();
        execute(&held, || unsafe { held.ExecuteCommandLists(&[Some(list.clone())]) }).unwrap();
        queue_signal(&held, &done, 1).unwrap();
        assert!(bind_after(&device, &held, |_| Ok(())).unwrap().is_none(), "a binding after a held queue");
        let bound = bind(&device, |queue| {
            map(queue, &buffer, 0, None);
            Ok(())
        })
        .unwrap();
        execute(&signaller, || unsafe { signaller.ExecuteCommandLists(&[Some(list.clone())]) }).unwrap();
        queue_signal(&signaller, &title, 1).unwrap();
        let reached = |fence: &ID3D12Fence, value| {
            let started = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < value {
                if started.elapsed() > std::time::Duration::from_secs(10) {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            true
        };
        assert!(reached(&bound.0, bound.1), "the binding waited behind the held queue");
        assert!(reached(&done, 1), "the held queue never ran");
        assert!(bind_after(&device, &held, |_| Ok(())).unwrap().is_some(), "the queue is past its wait");
    }

    /// A stall dump names each binding not yet done and the queue work it
    /// waits for, and forgets it once it is done.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn the_report_names_a_binding_still_waiting_and_what_it_waits_for() {
        use windows::core::Interface;
        let Some(device) = hardware_device() else { return };
        let held = queue(&device);
        let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        // Outside the order, so no gate keeps the binding from waiting for what follows.
        unsafe { held.Wait(&gate, 1) }.unwrap();
        execute(&held, || ()).unwrap();
        let bound = bind(&device, |_| Ok(())).unwrap();
        let queue_key = format!("queue {:#x}", held.as_raw().addr());
        let lines = report();
        let line = lines.iter().find(|line| line.contains(&format!("binding {} ", bound.1)));
        assert!(line.is_some_and(|line| line.contains(&queue_key) && line.contains("(now 0)")), "{lines:?}");
        unsafe { gate.Signal(1) }.unwrap();
        finish(&bound.0, bound.1).unwrap();
        let lines = report();
        assert!(!lines.iter().any(|line| line.contains(&format!("binding {} ", bound.1))), "{lines:?}");
    }

    /// While a thread holds the order's lock, the report says which one and for how long.
    #[test]
    #[cfg_attr(miri, ignore = "calls CreateDXGIFactory1, which Miri cannot emulate")]
    fn the_report_names_the_thread_holding_the_order() {
        let Some(device) = hardware_device() else { return };
        let busy = Shared(queue(&device));
        let busy = &busy;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || {
                let id = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
                execute(&busy.0, || {
                    tx.send(id).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(300));
                })
                .unwrap();
            });
            let id = rx.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(100));
            let lines = report();
            let held = lines.iter().find(|line| line.contains(&format!("held by tid {id:04x}")));
            let ms = held
                .and_then(|line| line.split(" for ").nth(1))
                .and_then(|rest| rest.split(' ').next()?.parse::<u64>().ok());
            assert!(ms.is_some_and(|ms| (90..1000).contains(&ms)), "{lines:?}");
        });
    }
}
