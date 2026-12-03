//! Slot 13 record layouts from the packaged Scarlett driver, xgs12_10 RVA 0x512f0.
use super::Device;
use core::ffi::c_void;
use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL, S_OK};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_B4G4R4A4_UNORM};
use windows::core::{HRESULT, Interface};

fn host_query<T>(device: &Device, feature: D3D12_FEATURE, mut record: T) -> Result<T, HRESULT> {
    let host = &device.native;
    // Each caller uses the desktop record for this feature, including its exact size.
    // SAFETY: `record` is a local `T` of the size passed, and each caller passes the desktop record for
    // `feature`, which holds no pointers.
    let hr = unsafe {
        (host.vtable().CheckFeatureSupport)(
            host.as_raw(),
            feature,
            (&raw mut record).cast(),
            u32::try_from(size_of::<T>()).expect("a small record"),
        )
    };
    hr.ok().map(|()| record).map_err(|e| e.code())
}

fn options(device: &Device) -> Result<[u32; 16], HRESULT> {
    let host = host_query(device, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS::default())?;
    // The Xbox driver writes the address width at +36 and heap tier at +60.
    // Flags between those two stay off. The tiled-resource tier is the field
    // at +12, and this device now creates reserved resources. ROVs stay off.
    Ok([
        u32::from(host.DoublePrecisionFloatShaderOps.as_bool()),
        u32::from(host.OutputMergerLogicOp.as_bool()),
        0,
        host.TiledResourcesTier.0.clamp(0, 4).cast_unsigned(),
        host.ResourceBindingTier.0.clamp(0, 3).cast_unsigned(),
        u32::from(host.PSSpecifiedStencilRefSupported.as_bool()),
        u32::from(host.TypedUAVLoadAdditionalFormats.as_bool()),
        0,
        host.ConservativeRasterizationTier.0.clamp(0, 2).cast_unsigned(),
        host.MaxGPUVirtualAddressBitsPerResource.min(40),
        0,
        0,
        0,
        0,
        0,
        host.ResourceHeapTier.0.clamp(0, 2).cast_unsigned(),
    ])
}

// These DXGI format numbers have the same meaning on desktop and Xbox.
fn shared_format(format: DXGI_FORMAT) -> bool {
    (1..=DXGI_FORMAT_B4G4R4A4_UNORM.0).contains(&format.0)
}

/// # Safety
///
/// The proxy contract (`proxy` module docs).
pub(super) unsafe extern "system" fn query(
    device: &Device,
    feature: D3D12_FEATURE,
    data: *mut c_void,
    size: u32,
) -> HRESULT {
    let minimum = match feature {
        D3D12_FEATURE_D3D12_OPTIONS => 64,
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS => 16,
        D3D12_FEATURE_FORMAT_SUPPORT | D3D12_FEATURE_D3D12_OPTIONS5 => 12,
        D3D12_FEATURE_FORMAT_INFO | D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT | D3D12_FEATURE_D3D12_OPTIONS7 => 8,
        D3D12_FEATURE_ROOT_SIGNATURE => 4,
        _ => return E_NOTIMPL,
    };
    if data.is_null() || size < minimum {
        return E_INVALIDARG;
    }
    // The guest owns at least the known prefix. Read only the inputs and
    // commit only successful outputs, leaving padding and extensions intact.
    // SAFETY: `data` is non-null and the title's record holds at least `minimum` bytes for this feature
    // (checked above, the proxy contract), as `translate` requires.
    unsafe { translate(device, feature, data.cast()) }.map_or_else(|error| error, |()| S_OK)
}

/// # Safety
///
/// `words` must be readable and writable for the feature's known record size, which `query` checks.
unsafe fn translate(device: &Device, feature: D3D12_FEATURE, words: *mut u32) -> Result<(), HRESULT> {
    match feature {
        // SAFETY: a D3D12_OPTIONS record holds at least 64 bytes (`# Safety`, checked by `query`); the access
        // is unaligned.
        D3D12_FEATURE_D3D12_OPTIONS => unsafe { words.cast::<[u32; 16]>().write_unaligned(options(device)?) },
        D3D12_FEATURE_D3D12_OPTIONS5 => {
            // No shader-resource-only tiled tier, render pass, or DXR tier is advertised.
            // SAFETY: a D3D12_OPTIONS5 record holds at least 12 bytes (`# Safety`, checked by `query`); the
            // access is unaligned.
            unsafe { words.cast::<[u32; 3]>().write_unaligned([0; 3]) };
        }
        D3D12_FEATURE_D3D12_OPTIONS7 => {
            // At RVA 0x51844 the Scarlett UMD writes mesh tier then sampler
            // feedback tier. Feedback maps require additional device methods.
            // Mesh support is the host profile's, which signatures also follow.
            let mesh = if super::host_profile::mesh_shaders(device) {
                D3D12_MESH_SHADER_TIER_1
            } else {
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
            };
            // SAFETY: a D3D12_OPTIONS7 record holds at least 8 bytes (`# Safety`, checked by `query`); the
            // access is unaligned.
            unsafe { words.cast::<[u32; 2]>().write_unaligned([mesh.0.cast_unsigned(), 0]) };
        }
        D3D12_FEATURE_ROOT_SIGNATURE => {
            // The packaged driver always reports 1.0, including for a 1.1 request.
            let record = D3D12_FEATURE_DATA_ROOT_SIGNATURE { HighestVersion: D3D_ROOT_SIGNATURE_VERSION_1_0 };
            let result = host_query(device, feature, record)?;
            // SAFETY: a ROOT_SIGNATURE record holds at least 4 bytes (`# Safety`, checked by `query`); the
            // access is unaligned.
            unsafe { words.write_unaligned(result.HighestVersion.0.cast_unsigned()) };
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => {
            let result = host_query(device, feature, D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default())?;
            let bits =
                [result.MaxGPUVirtualAddressBitsPerResource.min(40), result.MaxGPUVirtualAddressBitsPerProcess.min(40)];
            // SAFETY: a GPU_VIRTUAL_ADDRESS_SUPPORT record holds at least 8 bytes (`# Safety`, checked by
            // `query`); the access is unaligned.
            unsafe { words.cast::<[u32; 2]>().write_unaligned(bits) };
        }
        D3D12_FEATURE_FORMAT_SUPPORT => {
            // SAFETY: a FORMAT_SUPPORT record holds at least 12 bytes (`# Safety`, checked by `query`); the
            // access is unaligned.
            let format = unsafe { words.cast::<DXGI_FORMAT>().read_unaligned() };
            // Console-only format numbers have no native mapping here. Zero
            // support lets a title keep enumerating the remaining formats.
            let flags = if shared_format(format) {
                let record = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
                let result = host_query(device, feature, record)?;
                // Sampler-feedback views are not created here. Tiled resources are.
                let unavailable = D3D12_FORMAT_SUPPORT2_SAMPLER_FEEDBACK;
                [result.Support1.0.cast_unsigned(), (result.Support2.0 & !unavailable.0).cast_unsigned()]
            } else if (0..=191).contains(&format.0) {
                [0; 2]
            } else {
                return Err(E_INVALIDARG);
            };
            // SAFETY: bytes 4..12 of a FORMAT_SUPPORT record, which holds at least 12 (`# Safety`); the write
            // is unaligned.
            unsafe { words.add(1).cast::<[u32; 2]>().write_unaligned(flags) };
        }
        D3D12_FEATURE_FORMAT_INFO => {
            // SAFETY: a FORMAT_INFO record holds at least 8 bytes (`# Safety`, checked by `query`); the
            // access is unaligned.
            let format = unsafe { words.cast::<DXGI_FORMAT>().read_unaligned() };
            if !shared_format(format) {
                return Err(E_INVALIDARG);
            }
            let record = D3D12_FEATURE_DATA_FORMAT_INFO { Format: format, ..Default::default() };
            let result = host_query(device, feature, record)?;
            // SAFETY: byte 4 of a FORMAT_INFO record, which holds at least 8 (`# Safety`).
            unsafe { words.add(1).cast::<u8>().write(result.PlaneCount) };
        }
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS => {
            // SAFETY: a MULTISAMPLE_QUALITY_LEVELS record holds at least 16 bytes (`# Safety`, checked by
            // `query`); the access is unaligned.
            let [format, count, flags] = unsafe { words.cast::<[u32; 3]>().read_unaligned() };
            let format = DXGI_FORMAT(format.cast_signed());
            if !shared_format(format) {
                return Err(E_INVALIDARG);
            }
            let record = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
                Format: format,
                SampleCount: count,
                Flags: D3D12_MULTISAMPLE_QUALITY_LEVEL_FLAGS(flags.cast_signed()),
                NumQualityLevels: 0,
            };
            let result = host_query(device, feature, record)?;
            // The packaged driver offers one quality level for supported counts
            // through 8x. The tiled-resource flag is the only extra bit accepted.
            let tiled = D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_TILED_RESOURCE.0 as u32;
            let levels = u32::from(
                matches!(count, 1 | 2 | 4 | 8) && (flags == 0 || flags == tiled) && result.NumQualityLevels != 0,
            );
            // SAFETY: bytes 12..16 of a MULTISAMPLE_QUALITY_LEVELS record, which holds at least 16 (`#
            // Safety`); the write is unaligned.
            unsafe { words.add(3).write_unaligned(levels) };
        }
        _ => return Err(E_NOTIMPL),
    }
    Ok(())
}
