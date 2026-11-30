//! DX12 vertex-view byte-range validation before native lowering.

use super::*;

#[test]
fn vertex_view_range_accepts_unaligned_offsets_and_rejects_native_size_overflow() {
    assert_eq!(checked_size(12, 4, 8), Ok(8));
    assert_eq!(checked_size(12, 8, 8), Err(Error::InvalidRange));
    assert_eq!(
        checked_size(u64::MAX, u64::MAX, 1),
        Err(Error::InvalidRange),
        "the public range calculation must not wrap before D3D12 lowering"
    );
    assert_eq!(
        checked_size(u64::MAX, 0, u64::from(u32::MAX) + 1),
        Err(Error::InvalidRange),
        "D3D12 SizeInBytes is a u32 even when the backing allocation is larger"
    );
}
