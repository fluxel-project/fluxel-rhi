//! Direct, indirect, and task mesh dispatch entry cases.

use super::scenario::{Dispatch, exercise};
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::Vulkan;

pub(super) fn reject_over_limit_dispatches(
    device: &Device<Vulkan>,
    lane: LaneId,
    pass_desc: &RasterPassDesc<'_, Vulkan>,
    pipeline: &MeshPipeline<Vulkan>,
    limits: MeshWorkgroupLimitsPerStage,
) {
    let mesh = device.mesh().unwrap();
    let reject = |groups| {
        // Rejected backend commands invalidate a recording. Use separate
        // encoders so the successful draw/readback still reaches the GPU.
        let mut encoder = device.encoder(lane).unwrap();
        let mut pass = encoder.begin_raster(pass_desc).unwrap();
        mesh.bind_pipeline(&mut pass, pipeline).unwrap();
        assert_eq!(mesh.dispatch(&mut pass, groups), Err(Error::InvalidRange));
    };
    for (axis, count) in limits.dispatch_count.into_iter().enumerate() {
        if let Some(over) = count.checked_add(1) {
            let mut groups = [1; 3];
            groups[axis] = over;
            reject(groups);
        }
    }
    let total = limits
        .dispatch_count
        .into_iter()
        .fold(1u64, |product, count| {
            product.saturating_mul(u64::from(count))
        });
    if total > u64::from(limits.dispatch_total) {
        reject(limits.dispatch_count);
    }
}

#[test]
fn mesh_direct_depth_readback() {
    exercise(Dispatch::Direct, false);
}

#[test]
fn mesh_indirect_depth_readback() {
    exercise(Dispatch::Indirect, false);
}

#[test]
fn task_mesh_depth_readback() {
    exercise(Dispatch::Direct, true);
}
