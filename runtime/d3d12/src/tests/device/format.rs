use super::*;

#[test]
fn integer_targets_lose_blending_and_others_keep_it() {
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].BlendEnable = true.into();
    assert!(host_blend(&blend, &[DXGI_FORMAT_R8G8B8A8_UNORM]).is_none());
    let host = host_blend(&blend, &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UINT]).unwrap();
    assert!(host.IndependentBlendEnable.as_bool());
    assert!(host.RenderTarget[0].BlendEnable.as_bool());
    assert!(!host.RenderTarget[1].BlendEnable.as_bool());
}
