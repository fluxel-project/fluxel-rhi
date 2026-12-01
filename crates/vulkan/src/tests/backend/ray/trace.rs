//! Dispatch admission covers axis and invocation bounds independently.

use super::valid_dimensions;

#[test]
fn dispatch_requires_each_axis_and_the_total_to_fit() {
    let count = [8, 7, 6];
    let size = [4, 3, 2];
    for dims in [[32, 1, 1], [1, 21, 1], [1, 1, 12], [16, 16, 1], [0, 1, 1]] {
        assert!(valid_dimensions(dims, count, size, 256));
    }
    for dims in [[33, 1, 1], [1, 22, 1], [1, 1, 13], [16, 16, 2], [33, 0, 1]] {
        assert!(!valid_dimensions(dims, count, size, 256));
    }
}

#[test]
fn dispatch_arithmetic_preserves_native_ranges_without_overflow() {
    let count = [u32::MAX; 3];
    let size = [u32::MAX; 3];
    assert!(valid_dimensions([u32::MAX, 1, 1], count, size, u32::MAX));
    assert!(!valid_dimensions([u32::MAX; 3], count, size, u32::MAX));
}
