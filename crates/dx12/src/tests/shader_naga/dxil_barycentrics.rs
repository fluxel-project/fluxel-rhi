//! Adapter admission for retained barycentrics in native DXIL.

use super::validate_barycentric_dxil;
use fluxel_rhi_core::api::Error;

#[test]
fn native_barycentrics_require_capability_and_shader_model() {
    let pixel = include_bytes!("../../../tests/assets/barycentrics_ps.dxil");
    assert_eq!(
        validate_barycentric_dxil(pixel, 69, false),
        Err(Error::Unsupported("DX12 native fragment barycentrics"))
    );
    assert_eq!(
        validate_barycentric_dxil(pixel, 60, true),
        Err(Error::Unsupported("DX12 barycentric DXIL shader model"))
    );
    validate_barycentric_dxil(pixel, 61, true).unwrap();
    let mesh = include_bytes!("../../../tests/assets/barycentrics_ms.dxil");
    validate_barycentric_dxil(mesh, 65, false).unwrap();
}
