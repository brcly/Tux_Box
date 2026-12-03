use super::*;

#[test]
fn normalize_prebuild_geometry_converts_xbox_formats_only() {
    let mut xbox = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(53),
                IndexCount: 300,
                VertexFormat: DXGI_FORMAT_R32G32_FLOAT,
                VertexCount: 100_000,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: 0x1000, StrideInBytes: 0x8008 },
                ..Default::default()
            },
        },
    };
    assert!(normalize_prebuild_geometry(&mut xbox));
    let tri = unsafe { xbox.Anonymous.Triangles };
    assert_eq!(tri.IndexFormat, DXGI_FORMAT_R32_UINT);
    assert_eq!(tri.VertexCount, 1 << 16);
    assert_eq!(tri.VertexFormat, DXGI_FORMAT_R32G32B32_FLOAT);
    assert_eq!(tri.VertexBuffer.StrideInBytes, 12);

    let mut standard = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: DXGI_FORMAT_R32_UINT,
                IndexCount: 300,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                VertexCount: 120,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: 0x2000, StrideInBytes: 16 },
                ..Default::default()
            },
        },
    };
    assert!(!normalize_prebuild_geometry(&mut standard));
    let std_tri = unsafe { standard.Anonymous.Triangles };
    assert_eq!(std_tri.VertexFormat, DXGI_FORMAT_R32G32B32_FLOAT);
    assert_eq!(std_tri.VertexBuffer.StrideInBytes, 16);
}
