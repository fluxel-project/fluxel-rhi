//! Adapter admission for retained barycentrics in native DXIL.

use super::{dxil_container::parts, validate_barycentric_dxil};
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

#[test]
fn barycentric_dxil_rejects_truncated_feature_info_and_non_pixel_programs() {
    let mut artifact = include_bytes!("../../../tests/assets/barycentrics_ps.dxil").to_vec();
    let (program, flags) = parts(&artifact, *b"SFI0").unwrap();
    let base = artifact.as_ptr().addr();
    let program_start = program.as_ptr().addr() - base;
    let size_field = flags.unwrap().as_ptr().addr() - base - 4;
    let mut truncated = artifact.clone();
    truncated[size_field..size_field + 4].copy_from_slice(&4u32.to_le_bytes());
    assert!(matches!(
        validate_barycentric_dxil(&truncated, 61, true),
        Err(Error::Shader(_))
    ));

    // Preserve the feature and model but label the program as a vertex entry.
    artifact[program_start + 2..program_start + 4].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        validate_barycentric_dxil(&artifact, 61, true),
        Err(Error::Unsupported(
            "DX12 barycentric DXIL requires a pixel program"
        )),
    );
}
