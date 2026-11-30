//! Scalar DX12 index-view ABI boundaries without native allocations.

use super::*;

#[test]
fn index_view_accepts_maximum_aligned_u32_sizes_and_rejects_four_gib() {
    let capacity = u64::MAX;
    let max_u32 = u64::from(u32::MAX);

    assert_eq!(
        checked_view(capacity, 0, max_u32 - 1, api::IndexFormat::Uint16).map(|(size, _)| size),
        Ok(u32::MAX - 1),
        "the largest Uint16-aligned D3D12 SizeInBytes is representable"
    );
    assert_eq!(
        checked_view(capacity, 0, max_u32 - 3, api::IndexFormat::Uint32).map(|(size, _)| size),
        Ok(u32::MAX - 3),
        "the largest Uint32-aligned D3D12 SizeInBytes is representable"
    );
    assert_eq!(
        checked_view(capacity, 0, max_u32 + 1, api::IndexFormat::Uint32),
        Err(Error::InvalidRange),
        "a four-GiB Uint32 view cannot fit D3D12's u32 SizeInBytes"
    );
}
