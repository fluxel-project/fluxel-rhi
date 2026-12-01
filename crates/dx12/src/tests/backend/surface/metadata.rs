//! HDR10 metadata serialization is a fixed DXGI ABI, independent of display state.

use super::native_payload;
use fluxel_rhi_core::api::Hdr10Metadata;
use windows::Win32::Graphics::Dxgi::DXGI_HDR_METADATA_HDR10;

#[test]
fn hdr10_payload_preserves_all_fields_and_fixed_little_endian_layout() {
    let metadata = Hdr10Metadata {
        primaries: [[31_001, 14_002], [13_003, 29_004], [7_005, 2_006]],
        white_point: [15_007, 16_008],
        max_mastering_nits: 1_009,
        min_mastering_nits_x10000: 1_010,
        max_content_nits: 1_011,
        max_frame_average_nits: 612,
    };

    let payload = native_payload(&metadata);
    assert_eq!(std::mem::size_of::<DXGI_HDR_METADATA_HDR10>(), 28);
    assert_eq!(payload.RedPrimary, metadata.primaries[0]);
    assert_eq!(payload.GreenPrimary, metadata.primaries[1]);
    assert_eq!(payload.BluePrimary, metadata.primaries[2]);
    assert_eq!(payload.WhitePoint, metadata.white_point);
    assert_eq!(payload.MaxMasteringLuminance, metadata.max_mastering_nits);
    assert_eq!(
        payload.MinMasteringLuminance,
        metadata.min_mastering_nits_x10000
    );
    assert_eq!(payload.MaxContentLightLevel, metadata.max_content_nits);
    assert_eq!(
        payload.MaxFrameAverageLightLevel,
        metadata.max_frame_average_nits
    );

    // SAFETY: the initialized native fields fill the 28-byte record without padding.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&payload).cast::<u8>(),
            std::mem::size_of_val(&payload),
        )
    };
    let expected: Vec<u8> = [
        metadata.primaries[0][0].to_le_bytes().as_slice(),
        metadata.primaries[0][1].to_le_bytes().as_slice(),
        metadata.primaries[1][0].to_le_bytes().as_slice(),
        metadata.primaries[1][1].to_le_bytes().as_slice(),
        metadata.primaries[2][0].to_le_bytes().as_slice(),
        metadata.primaries[2][1].to_le_bytes().as_slice(),
        metadata.white_point[0].to_le_bytes().as_slice(),
        metadata.white_point[1].to_le_bytes().as_slice(),
        metadata.max_mastering_nits.to_le_bytes().as_slice(),
        metadata.min_mastering_nits_x10000.to_le_bytes().as_slice(),
        metadata.max_content_nits.to_le_bytes().as_slice(),
        metadata.max_frame_average_nits.to_le_bytes().as_slice(),
    ]
    .into_iter()
    .flatten()
    .copied()
    .collect();
    assert_eq!(bytes, expected);
}
