//! Ray-tracing geometry GPU-address, stride, and range validation.

use super::{triangle_vertex_layout, validate_address};
use fluxel_rhi_core::api::{AccelerationVertexLayout, Error, VertexFormat};
use windows::Win32::Graphics::Dxgi::Common::*;
#[test]
fn rejects_misaligned_gpu_addresses_strides_and_ranges() {
    assert_eq!(
        validate_address(0x1000, 128, 4, 3, 12, 12, 4).unwrap(),
        0x1004
    );
    assert!(validate_address(0x1001, 128, 4, 3, 12, 12, 4).is_err());
    assert!(validate_address(0x1000, 128, 0, 2, 25, 24, 8).is_err());
    assert!(validate_address(0x1000, u64::MAX, 0, 2, u64::from(u32::MAX) + 1, 4, 4).is_err());
    assert!(validate_address(0x1000, 32, 0, 3, 12, 12, 4).is_err());
    assert!(validate_address(0x1000, 128, 1, 3, 2, 2, 2).is_err());
}

#[test]
fn dxr_triangle_vertex_layouts_preserve_tier_and_packed_stride() {
    use VertexFormat::*;
    let rejected = Err(Error::Unsupported("DX12 ray triangle vertex format"));
    for (format, native, bytes, alignment, tier_one_one) in [
        (Float32(2), DXGI_FORMAT_R32G32_FLOAT, 8, 4, false),
        (Float32(3), DXGI_FORMAT_R32G32B32_FLOAT, 12, 4, false),
        (Float16(2), DXGI_FORMAT_R16G16_FLOAT, 4, 2, false),
        (Float16(3), DXGI_FORMAT_R16G16B16A16_FLOAT, 6, 2, false),
        (Float16(4), DXGI_FORMAT_R16G16B16A16_FLOAT, 6, 2, false),
        (Snorm16(2), DXGI_FORMAT_R16G16_SNORM, 4, 2, false),
        (Snorm16(3), DXGI_FORMAT_R16G16B16A16_SNORM, 6, 2, false),
        (Snorm16(4), DXGI_FORMAT_R16G16B16A16_SNORM, 6, 2, false),
        (Unorm16(2), DXGI_FORMAT_R16G16_UNORM, 4, 2, true),
        (Unorm16(3), DXGI_FORMAT_R16G16B16A16_UNORM, 6, 2, true),
        (Unorm16(4), DXGI_FORMAT_R16G16B16A16_UNORM, 6, 2, true),
        (Snorm8(2), DXGI_FORMAT_R8G8_SNORM, 2, 1, true),
        (Snorm8(3), DXGI_FORMAT_R8G8B8A8_SNORM, 3, 1, true),
        (Snorm8(4), DXGI_FORMAT_R8G8B8A8_SNORM, 3, 1, true),
        (Unorm8(2), DXGI_FORMAT_R8G8_UNORM, 2, 1, true),
        (Unorm8(3), DXGI_FORMAT_R8G8B8A8_UNORM, 3, 1, true),
        (Unorm8(4), DXGI_FORMAT_R8G8B8A8_UNORM, 3, 1, true),
        (Rgb10a2Unorm, DXGI_FORMAT_R10G10B10A2_UNORM, 4, 4, true),
    ] {
        let expected = Ok((
            native,
            AccelerationVertexLayout {
                position_bytes: bytes,
                offset_alignment: alignment,
                stride_alignment: alignment,
                required_stride: (format == Rgb10a2Unorm).then_some(4),
            },
        ));
        assert_eq!(triangle_vertex_layout(format, true), expected, "{format:?}");
        assert_eq!(
            triangle_vertex_layout(format, false),
            if tier_one_one {
                rejected.clone()
            } else {
                expected
            },
            "{format:?}"
        );
    }
    assert_eq!(triangle_vertex_layout(Float32(4), true), rejected);
}
