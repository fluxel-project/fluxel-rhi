//! Native descriptor fields written for inaccessible texture slots.

use super::*;
use api::{TextureFormat as F, TextureSampleType as S, TextureViewDimension as D};
use windows::Win32::Graphics::Dxgi::Common::*;

#[test]
fn null_texture_srv_matches_sample_type_and_view_dimension() {
    let shapes = [
        (D::D1, false, D3D12_SRV_DIMENSION_TEXTURE1D),
        (D::D2, false, D3D12_SRV_DIMENSION_TEXTURE2D),
        (D::D2Array, false, D3D12_SRV_DIMENSION_TEXTURE2DARRAY),
        (D::D3, false, D3D12_SRV_DIMENSION_TEXTURE3D),
        (D::Cube, false, D3D12_SRV_DIMENSION_TEXTURECUBE),
        (D::CubeArray, false, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY),
        (D::D2, true, D3D12_SRV_DIMENSION_TEXTURE2DMS),
        (D::D2Array, true, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY),
    ];
    for (sample, format) in [
        (S::Float, DXGI_FORMAT_R8G8B8A8_UNORM),
        (S::UnfilterableFloat, DXGI_FORMAT_R32_FLOAT),
        (S::Depth, DXGI_FORMAT_R32_FLOAT),
        (S::Sint, DXGI_FORMAT_R32_SINT),
        (S::Uint, DXGI_FORMAT_R32_UINT),
    ] {
        for (dimension, msaa, native) in shapes {
            let desc = null_sampled_desc(sample, dimension, msaa);
            assert_eq!(desc.Format, format, "{sample:?} {dimension:?} {msaa}");
            assert_eq!(
                desc.ViewDimension, native,
                "{sample:?} {dimension:?} {msaa}"
            );
            assert_eq!(
                desc.Shader4ComponentMapping,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
            );
            // SAFETY: the tested ViewDimension selects the matching initialized union member.
            unsafe {
                match (dimension, msaa) {
                    (D::D2Array, false) => {
                        assert_eq!(desc.Anonymous.Texture2DArray.ArraySize, 1);
                    }
                    (D::D2Array, true) => {
                        assert_eq!(desc.Anonymous.Texture2DMSArray.ArraySize, 1);
                    }
                    (D::CubeArray, false) => {
                        assert_eq!(desc.Anonymous.TextureCubeArray.NumCubes, 1);
                    }
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn null_texture_uav_keeps_the_exact_typed_format_and_dimension() {
    for (format, dxgi) in [
        (F::Rgba8Unorm, DXGI_FORMAT_R8G8B8A8_UNORM),
        (F::Rgba16Float, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (F::R32Uint, DXGI_FORMAT_R32_UINT),
        (F::R32Sint, DXGI_FORMAT_R32_SINT),
        (F::R32Float, DXGI_FORMAT_R32_FLOAT),
        (F::R64Uint, DXGI_FORMAT_R32G32_UINT),
    ] {
        for (dimension, native) in [
            (D::D1, D3D12_UAV_DIMENSION_TEXTURE1D),
            (D::D2, D3D12_UAV_DIMENSION_TEXTURE2D),
            (D::D2Array, D3D12_UAV_DIMENSION_TEXTURE2DARRAY),
            (D::D3, D3D12_UAV_DIMENSION_TEXTURE3D),
        ] {
            // The R64 atomic ABI admits only the single-slice 2D storage view.
            if format == F::R64Uint && dimension != D::D2 {
                continue;
            }
            let desc = null_storage_desc(format, dimension);
            assert_eq!(desc.Format, dxgi, "{format:?} {dimension:?}");
            assert_eq!(desc.ViewDimension, native, "{format:?} {dimension:?}");
            // SAFETY: the tested ViewDimension selects the matching initialized union member.
            unsafe {
                if dimension == D::D2Array {
                    assert_eq!(desc.Anonymous.Texture2DArray.ArraySize, 1);
                } else if dimension == D::D3 {
                    assert_eq!(desc.Anonymous.Texture3D.WSize, 1);
                }
            }
        }
    }
}
