//! Packed vertex format mapping and input-assembler support.

use super::*;

#[test]
fn packed_formats_require_input_assembler_support() {
    for (format, expected) in [
        (
            api::VertexFormat::Rgb10a2Unorm,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        (api::VertexFormat::Bgra8Unorm, DXGI_FORMAT_B8G8R8A8_UNORM),
    ] {
        let mapped = vertex_format(format).unwrap();
        assert_eq!(mapped, expected);
        assert_eq!(
            admit_input_assembler_format(mapped, D3D12_FORMAT_SUPPORT1_TEXTURE2D),
            Err(Error::Unsupported("DX12 input assembler vertex format"))
        );
        assert_eq!(
            admit_input_assembler_format(mapped, D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER),
            Ok(expected)
        );
    }
}
