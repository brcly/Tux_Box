//! Digest a published mip on the GPU, a 4 KiB chunk at a time
//! (`placement::digest`), so that only the chunks' lanes come back.
//!
//! The baseline used to copy each mip it published into a readback buffer
//! for the worker to digest: about 310 a second in ProjectScarlett's world,
//! 430 MiB/s from the GPU into system memory, held in about 700 MiB of
//! readback buffers. The lanes are 32 bytes in 4 KiB.
use crate::device::placement::digest::CHUNK;
use core::mem::ManuallyDrop;
use std::sync::Mutex;
use windows::Win32::Foundation::E_NOTIMPL;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result, s};

/// Bytes of one chunk's lanes.
pub(super) const LANES: u64 = 32;
/// Threads in a group: four lanes for each of 16 chunks.
const GROUP: u64 = 64;
/// Thread groups one dispatch can run.
const MOST_GROUPS: u64 = 65_535;

#[derive(Clone)]
pub(super) struct Kernel {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

/// Bytes of lanes the chunks of a mip of `bytes` bytes take.
pub(super) fn lanes_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(CHUNK as u64) * LANES
}

/// Whether the kernel can digest the `bytes` bytes at `offset` of a buffer:
/// its loads are of 32-bit words at 32-bit offsets.
pub(super) fn fits(offset: u64, bytes: u64) -> bool {
    offset.is_multiple_of(4)
        && offset.checked_add(bytes).is_some_and(|end| end <= u64::from(u32::MAX))
        && groups(bytes) <= MOST_GROUPS
}

fn groups(bytes: u64) -> u64 {
    (bytes.div_ceil(CHUNK as u64) * 4).div_ceil(GROUP)
}

/// The device's kernel, made once. `None` when it cannot be made, and the
/// baseline copies the mips back as before.
pub(super) fn kernel(device: &ID3D12Device) -> Option<Kernel> {
    static KERNELS: Mutex<Vec<(ID3D12Device, Option<Kernel>)>> = Mutex::new(Vec::new());
    let mut kernels = super::lock(&KERNELS);
    if let Some((_, kernel)) = kernels.iter().find(|(owner, _)| owner.as_raw() == device.as_raw()) {
        return kernel.clone();
    }
    let kernel = Kernel::new(device);
    if let Err(error) = &kernel {
        crate::diagnostics::log(&format!("publication digest kernel unavailable: {error}"));
    }
    kernels.push((device.clone(), kernel.ok()));
    kernels.last().and_then(|(_, kernel)| kernel.clone())
}

impl Kernel {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        let descriptor = |kind| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR::default() },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let args = [
            descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 3 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: u32::try_from(args.len()).expect("three root parameters"),
            pParameters: args.as_ptr(),
            ..Default::default()
        };
        let mut blob = None;
        // SAFETY: `desc` points at `args`, alive here, and `blob` is a local the call fills.
        unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)? };
        let blob = blob.ok_or(E_NOTIMPL)?;
        // SAFETY: the blob is alive and read within its size.
        let root: ID3D12RootSignature = unsafe {
            device.CreateRootSignature(
                0,
                core::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()),
            )?
        };
        let source = core::str::from_utf8(include_bytes!("digest.hlsl")).map_err(|_| E_NOTIMPL)?;
        let shader = crate::device::fallback::compile(source, s!("cs_5_0")).ok_or(E_NOTIMPL)?;
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        };
        // SAFETY: `desc` is a local whose shader bytes and root signature outlive the call.
        let pipeline = unsafe { device.CreateComputePipelineState(&desc) };
        // SAFETY: the description's clone of the root signature is dropped once, after creation.
        unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
        Ok(Self { root, pipeline: pipeline? })
    }

    /// Record on `list` the chunks' lanes of the `bytes` bytes at `offset` in
    /// `source` into `output` at `at`. `fits(offset, bytes)` holds, `source`
    /// is in a shader-readable state and `output` a UAV, and both outlive the
    /// recording's run.
    pub(super) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        source: &ID3D12Resource,
        offset: u64,
        bytes: u64,
        output: &ID3D12Resource,
        at: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let narrow = |value: u64| u32::try_from(value).expect("`fits` and the lanes' size bound it");
        let constants = [narrow(offset), narrow(bytes), narrow(at)];
        // SAFETY: `list` is open, and the buffers are live and outlive the recording (the caller's contract).
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRootShaderResourceView(0, source.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.SetComputeRoot32BitConstants(2, 3, constants.as_ptr().cast(), 0);
            list.Dispatch(narrow(groups(bytes)), 1, 1);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/device/placement/into_title_digest.rs"]
mod tests;
