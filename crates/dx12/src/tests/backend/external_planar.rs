//! The external texture descriptor gate rejects explicit native planar layouts.

use super::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC,
};

#[test]
fn planar_import_admits_unknown_layout_only() {
    for (format, native_format) in [
        (api::TextureFormat::Nv12, DXGI_FORMAT_NV12),
        (api::TextureFormat::P010, DXGI_FORMAT_P010),
    ] {
        let desc = api::TextureDesc {
            label: None,
            dimension: api::TextureDimension::D2,
            extent: [16, 8, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: api::TextureUsage::TEXTURE_BINDING | api::TextureUsage::COPY_SRC,
            view_formats: vec![],
        };
        let expected = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 8,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: native_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        assert_eq!(
            validate_imported_texture_desc(&desc, &expected, &expected),
            Ok(())
        );
        let row_major = D3D12_RESOURCE_DESC {
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..expected
        };
        assert_eq!(
            validate_imported_texture_desc(&desc, &expected, &row_major),
            Err(Error::Unsupported("DX12 external planar texture layout"))
        );
        let denied_sampling = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            ..expected
        };
        assert_eq!(
            validate_imported_texture_desc(&desc, &expected, &denied_sampling),
            Err(Error::InvalidState)
        );
    }
}
