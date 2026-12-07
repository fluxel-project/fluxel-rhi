//! Unit tests for Vulkan acceleration-structure build-limit admission.

use super::{acceleration::within_native_limits, probe::RaySupport};

fn support() -> RaySupport {
    RaySupport {
        max_geometry_count: 2,
        max_primitive_count: 4,
        max_instance_count: 3,
        ..Default::default()
    }
}

#[test]
fn blas_primitive_budget_is_aggregated_across_geometries() {
    let limits = support();
    assert!(within_native_limits(false, 2, &[2, 2], limits));
    assert!(!within_native_limits(false, 2, &[3, 2], limits));
}

#[test]
fn blas_geometry_budget_is_independent_of_primitive_budget() {
    assert!(!within_native_limits(false, 3, &[1, 1, 1], support()));
}

#[test]
fn tlas_uses_its_instance_budget() {
    let limits = support();
    assert!(within_native_limits(true, 1, &[3], limits));
    assert!(!within_native_limits(true, 1, &[4], limits));
}
